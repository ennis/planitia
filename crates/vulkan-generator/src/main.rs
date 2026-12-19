// Implementation notes:
// * We unwrap liberally, error handling isn't worth it.
// * Parsing vk.xml is complicated, because a lot of information for generating FFI bindings is
//   not defined in XML nodes and attributes, but rather in bits of C source code that we have to parse.
//   (e.g. constant values can be defined as `(~0U)`, which is C syntax). There's no specification on
//   what subset of C is allowed in vk.xml, and the expectation seems to be that those bits will be
//   fed to a C compiler anyway. Some relevant issues:
//   - https://github.com/KhronosGroup/Vulkan-Docs/issues/2596
//   - https://github.com/KhronosGroup/Vulkan-Docs/issues/931
//   - https://github.com/KhronosGroup/Vulkan-Docs/issues/210
//   It seems vk.xml wasn't designed with FFI bindings in mind, which raises the question of
//   why it was created at all, if it's only to generate the C headers. At this point it might be
//   easier to parse the C headers directly instead of decoding whatever crap is in vk.xml.
// * There is absolutely no guarantee that this program will run correctly on new versions of vk.xml
//   without changes.
//
// TODO:
// - remove return type transforms
// - remove per-extension dispatch tables
// - bitfields

use clap::Parser;
use regex::Regex;
use roxmltree::Node;
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io;
use std::io::{BufWriter, LineWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

static VK_XML: &str = include_str!("vk.xml");

#[derive(Parser)]
struct Cli {
    /// Output directory (crate root).
    output_dir: PathBuf,
}

fn main() {
    let args = Cli::parse();
    let xml = roxmltree::Document::parse(VK_XML).unwrap();
    generate(&args.output_dir, &xml).unwrap();
}

fn generate(out_dir: &Path, document: &roxmltree::Document) -> io::Result<()> {
    let root = document.root();
    let registry = child_tagged(root, "registry").unwrap();
    // src/generated.rs
    {
        let out_file = File::create(out_dir.join("src/generated.rs"))?;
        let mut buf_writer = BufWriter::new(out_file);
        let mut line_writer = LineWriter::new(IndentedWriter::new(&mut buf_writer));
        // PAIN: <type> definitions don't say if they belong to the vulkan API (as opposed to, say,
        //       being VulkanSC only). However, this information is present in the <extension> blocks,
        //       which only *reference* the types.
        //       So we have to generate the types as we parse the features and extensions,
        //       resolving the type references into the <types> element.
        //       However, hilariously, <type> nodes have three different ways of defining their names
        //       (either through a "name" attribute, or in different child elements for structs and
        //       function pointers), so we build this "type map" beforehand to accelerate the lookup.
        //       I don't see why the api information couldn't be specified in the <type> element.
        let mut tymap = parse_types(registry);
        let mut cmdmap = parse_commands(registry);
        // map enum_name -> enum type
        // necessary for <enum> entries in vk.xml which have only an alias, with no way to deduce the
        // type
        let mut enum_types = EnumTypeMap::new();
        gen_preamble(&mut line_writer)?;
        gen_header_version(&mut line_writer, registry)?;
        gen_enums(&mut line_writer, registry, &mut enum_types)?;
        gen_features(&mut line_writer, registry, &mut enum_types, &mut tymap, &mut cmdmap)?;
        gen_extensions(&mut line_writer, registry, &mut enum_types, &mut tymap, &mut cmdmap)?;
        //gen_core_dispatch_tables(&mut line_writer, registry, &cmdmap, &tymap)?;
        //gen_ext_dispatch_tables(&mut line_writer, registry, &cmdmap, &tymap)?;
        gen_combined_dispatch_tables(&mut line_writer, registry, &cmdmap, &tymap)?;
    }
    // src/vk_format_info.rs
    {
        let out_file = File::create(out_dir.join("src/vk_format_info.rs"))?;
        let mut buf_writer = BufWriter::new(out_file);
        let mut line_writer = LineWriter::new(IndentedWriter::new(&mut buf_writer));
        gen_format_infos(&mut line_writer, registry)?;
    }
    Ok(())
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum DispatchType {
    Entry,
    Instance,
    Device,
}
type EnumTypeMap = HashMap<String, String>;
#[derive(Copy, Clone, Eq, PartialEq)]
enum HandleType {
    Dispatchable,
    NonDispatchable,
}
#[derive(Clone)]
enum Category {
    Enum,
    Bitmask(String),
    Handle(HandleType),
    FuncPointer(FuncInfo),
    Struct { base_in_struct: bool, base_out_struct: bool },
    Union,
    Trash,
}
#[derive(Clone)]
struct TypeInfo<'a, 'input> {
    node: Node<'a, 'input>,
    name: String,
    alias: Option<String>,
    category: Category,
    generated: Cell<bool>,
}
type TypeMap<'a, 'input> = HashMap<String, TypeInfo<'a, 'input>>;

#[derive(Clone, Default)]
struct FuncInfo {
    proto: CDecl,
    params: Vec<CDecl>,
}

struct CommandInfo<'a, 'input> {
    node: Node<'a, 'input>,
    name: String,
    alias: Option<String>,
    func: FuncInfo,
    dispatch: DispatchType,
    vulkan_supported: Cell<bool>,
    generated: Cell<bool>,
}
type CommandMap<'a, 'input> = BTreeMap<String, CommandInfo<'a, 'input>>;

static PREAMBLE: &str = r#"// Generated by vulkan-generator; do not edit
use crate::macros::*;
use crate::vk_video::*;
use crate::types::*;
use std::ffi::*;
use std::ptr;
use crate::vk_util::zero;
use crate::vk_util::VkTaggedStructure;
use crate::vk_make_api_version;

"#;

fn gen_preamble(out: &mut Writer) -> io::Result<()> {
    writeln!(out, "{PREAMBLE}")?;
    Ok(())
}

fn gen_header_version(out: &mut Writer, registry: Node) -> io::Result<()> {
    for types in children_tagged(registry, "types") {
        for node in children_tagged(types, "type") {
            if !is_vulkan_api(node) {
                continue;
            }
            if node.attribute("category") == Some("define") {
                let Some(name) = child_tagged(node, "name") else { continue };
                let name = name.text().unwrap();
                match name {
                    "VK_HEADER_VERSION" => {
                        let text = node_text(&node);
                        let (_, value) = parse_define(&text);
                        writeln!(out, "pub const VK_HEADER_VERSION: u32 = {value};")?;
                    }
                    "VK_HEADER_VERSION_COMPLETE" => {
                        let text = node_text(&node);
                        let (_, value) = parse_define(&text);
                        let value = value.replace("VK_MAKE_API_VERSION", "vk_make_api_version");
                        writeln!(out, "pub const VK_HEADER_VERSION_COMPLETE: u32 = {value};")?;
                    }
                    &_ => {}
                }
            }
        }
    }
    Ok(())
}

fn parse_define(text: &str) -> (&str, &str) {
    // PAIN: define blocks may contain C comments (hahahahaha)
    let nocomments = text.lines().filter(|line| !line.trim_start().starts_with("//")).next().unwrap();
    let kv = nocomments.strip_prefix("#define").unwrap();
    let kv = kv.trim();
    let (k, v) = kv.split_once(char::is_whitespace).unwrap();
    (k, v)
}

fn parse_types<'a, 'input>(registry: Node<'a, 'input>) -> TypeMap<'a, 'input> {
    let mut type_map = TypeMap::new();
    for types in children_tagged(registry, "types") {
        for node in children_tagged(types, "type") {
            if !is_vulkan_api(node) {
                continue;
            }
            if let Some(tyinfo) = parse_type(node, &type_map) {
                type_map.insert(tyinfo.name.clone(), tyinfo);
            }
        }
    }
    type_map
}

fn parse_type<'a, 'input>(node: Node<'a, 'input>, tymap: &TypeMap<'a, 'input>) -> Option<TypeInfo<'a, 'input>> {
    let Some(category) = node.attribute("category") else {
        return None;
    };
    let alias = node.attribute("alias").map(sanitize_ident).map(|s| s.to_string());
    let name;
    let cat;
    match category {
        "funcpointer" => {
            let func_info = parse_command_or_funcptr(node).unwrap();
            name = func_info.proto.name.clone();
            cat = Category::FuncPointer(func_info);
        }
        "enum" => {
            // PAIN: Enum <type> records don't actually specify their type, so we can't generate them here.
            name = node.attribute("name").unwrap().to_string();
            cat = Category::Enum;
        }
        "bitmask" => {
            name = node
                .attribute("name")
                .or_else(|| child_tagged(node, "name").map(|n| n.text().unwrap()))
                .unwrap()
                .to_string();
            let ty = child_tagged(node, "type").map(|n| n.text().unwrap()).or_else(|| alias.as_deref()).unwrap();
            let rust_ty = c_type_to_rust(ty, TypeContext::Field).to_string();
            cat = Category::Bitmask(rust_ty);
        }
        "handle" => {
            // For handles
            name = child_tagged(node, "name")
                .map(|n| n.text().unwrap())
                .or_else(|| node.attribute("name"))
                .unwrap()
                .to_string();
            let ty = child_tagged(node, "type").map(|n| n.text().unwrap()).or_else(|| alias.as_deref()).unwrap();
            let handle_type = match ty {
                "VK_DEFINE_HANDLE" => {
                    HandleType::Dispatchable
                    //write!(out, "handle!({name}, {name}_T);\n")?;
                }
                "VK_DEFINE_NON_DISPATCHABLE_HANDLE" => {
                    HandleType::NonDispatchable
                    //write!(out, "non_dispatchable_handle!({name});\n")?;
                }
                _ => {
                    let alias = tymap.get(ty).unwrap();
                    match alias.category {
                        Category::Handle(handle_type) => handle_type,
                        _ => panic!("unexpected handle type"),
                    }
                }
            };
            cat = Category::Handle(handle_type);
        }
        "struct" => {
            name = node.attribute("name").unwrap().to_string();
            // detect pNext
            let mut base_in_struct = false;
            let mut base_out_struct = false;
            for member in children_tagged(node, "member") {
                if !is_vulkan_api(member) {
                    continue;
                }
                let text = node_text(&member);
                let decl = parse_c_declarator(&text).unwrap();
                if decl.name == "pNext" {
                    if decl.is_const_ptr() {
                        base_in_struct = true;
                    } else if decl.is_ptr() {
                        base_out_struct = true;
                    }
                }
            }
            cat = Category::Struct { base_in_struct, base_out_struct };
        }
        "union" => {
            name = node.attribute("name").unwrap().to_string();
            cat = Category::Union;
        }
        _ => {
            // Trash that we don't want to parse, like basetypes, etc.
            //
            // PAIN: "basetype" entries (e.g. `VkBool32`, `VkFlags`, etc.) are not generated there because
            //       generating them from vk.xml is intractable in general (some of them contain preprocessor directives...)
            // PAIN:
            // For bitmasks, the name is in a child tag
            //      unless it's an alias.
            // For enums, the name is in the "name" attribute.
            // For handles, it's usually in a child tag.
            // For <funcpointer>, it's within a <name> tag inside <proto>
            name = node
                .attribute("name")
                .or_else(|| child_tagged(node, "name").map(|n| n.text().unwrap()))
                .or_else(|| {
                    child_tagged(node, "proto").and_then(|p| child_tagged(p, "name")).map(|n| n.text().unwrap())
                })
                .unwrap()
                .to_string();
            cat = Category::Trash;
        }
    }
    Some(TypeInfo { node, name, alias, category: cat, generated: Cell::new(false) })
}

fn gen_type(out: &mut Writer, tyinfo: &TypeInfo, tymap: &TypeMap) -> io::Result<()> {
    if let Some(ref alias) = tyinfo.alias {
        writeln!(out, "pub type {} = {};", tyinfo.name, alias)?;
        return Ok(());
    }
    match &tyinfo.category {
        Category::Enum => {
            // PAIN: Enum <type> records don't actually specify their type, so we can't generate them here.
        }
        Category::Bitmask(rust_ty) => {
            writeln!(out, "pub type {} = {};", tyinfo.name, rust_ty)?;
        }
        Category::Handle(handle_type) => {
            let name = &tyinfo.name;
            match handle_type {
                HandleType::Dispatchable => writeln!(out, "handle!({name}, {name}_T);")?,
                HandleType::NonDispatchable => writeln!(out, "non_dispatchable_handle!({name});")?,
            }
        }
        Category::FuncPointer(func_info) => {
            write!(out, "pub type {} = Option<unsafe extern \"system\" fn", tyinfo.name)?;
            gen_func_sig(out, func_info)?;
            writeln!(out, ">;")?;
        }
        Category::Struct { .. } | Category::Union => {
            let name = &tyinfo.name;
            writeln!(out, "/// <https://docs.vulkan.org/refpages/latest/refpages/source/{name}.html>")?;
            writeln!(out, "#[repr(C)]")?;
            writeln!(out, "#[cfg_attr(feature = \"debug\", derive(Debug))]")?;
            writeln!(out, "#[derive(Copy, Clone)]")?;
            let is_union = matches!(tyinfo.category, Category::Union);
            let kind = match tyinfo.category {
                Category::Struct { .. } => "struct",
                Category::Union => "union",
                _ => unreachable!(),
            };
            write!(out, "pub {kind} {name} {{\n")?;
            indent(out);
            let mut s_type = None;
            for member in children_tagged(tyinfo.node, "member") {
                if !is_vulkan_api(member) {
                    continue;
                }
                // PAIN: The text of <member> is actually C syntax for a struct member.
                //       There is markup for the <name> and <type> but the cv-qualifiers, pointer & array declarators
                //       are not marked up, so they are basically useless and we ignore them.
                //       Parse the C syntax directly instead.
                let values = member.attribute("values");
                let optional = member.attribute("optional").unwrap_or("false").split(',').collect::<Vec<_>>();
                //let last_opt = optional.last().map(|&s| s == "true").unwrap_or(false);
                //let len = member.attribute("len");
                write!(out, "pub ")?;
                let text = node_text(&member);
                let decl = parse_c_declarator(&text).unwrap();
                let name = sanitize_ident(decl.name.as_str());
                let ty = decl.rust_type(TypeContext::Field);
                write!(out, "{name}: {ty}")?;
                // Write default field values.
                // All vulkan structs have all-zeros as a valid bit pattern, so in theory we could
                // use `mem::zeroed()` as initializers on every field. However, this has a big impact on compile times
                // (the initializers show up a lot in rustc self-profile because they trigger CTFE).
                // So we try to use "simpler" default field values where we can infer them
                // (preferably const values that don't trigger complex CTFE, see
                // see https://doc.rust-lang.org/nightly/nightly-rustc/rustc_mir_transform/trivial_const/fn.trivial_const.html)
                if !is_union {
                    match decl.name.as_str() {
                        // sType field
                        "sType" if values.is_some() => {
                            s_type = Some(values.unwrap().to_string());
                            write!(out, " = {}", s_type.as_ref().unwrap())?
                        }
                        //// pNext is always defaultable to null
                        "pNext" => {
                            write!(out, " = {}", if decl.is_const_ptr() { "ptr::null()" } else { "ptr::null_mut()" })?
                        }
                        _ => {
                            // pointers are defaultable to null
                            if decl.is_ptr() {
                                write!(
                                    out,
                                    " = {}",
                                    if decl.is_const_ptr() { "ptr::null()" } else { "ptr::null_mut()" }
                                )?
                            } else if decl.is_array() {
                                write!(out, " = unsafe {{ zero() }}")?;
                            } else {
                                match decl.inner_ty.as_str() {
                                    // known integer types
                                    "uint64_t" | "uint32_t" | "uint16_t" | "uint8_t" | "int64_t" | "int32_t"
                                    | "int16_t" | "int8_t" | "VkBool32" | "VkFlags" | "VkFlags64" | "VkDeviceSize"
                                    | "VkDeviceAddress" => {
                                        write!(out, " = 0")?;
                                    }
                                    "float" | "double" => {
                                        write!(out, " = 0.0")?;
                                    }
                                    _ => {
                                        if let Some(info) = tymap.get(&decl.inner_ty) {
                                            match info.category {
                                                Category::Bitmask(_) | Category::Enum => {
                                                    // bitmasks & enums are defaultable to 0
                                                    write!(out, " = 0")?;
                                                }
                                                Category::Handle(_) => {
                                                    // handles are defaultable to null
                                                    write!(out, " = {}::null()", info.name)?;
                                                }
                                                Category::FuncPointer(_) => {
                                                    // function pointers are defaultable to None
                                                    write!(out, " = None")?;
                                                }
                                                Category::Struct { .. } => {
                                                    write!(out, " = {} {{ .. }}", info.name)?;
                                                }
                                                Category::Union => {
                                                    write!(out, " = unsafe {{ zero() }}")?;
                                                }
                                                _ => {}
                                            }
                                        } else {
                                            // unknown type, or struct, default to zero bit pattern
                                            write!(out, " = unsafe {{ zero() }}")?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                writeln!(out, ",")?;
            }
            dedent(out);
            writeln!(out, "}}")?;
            // Structs may contain raw pointers and thus not automatically Send/Sync.
            // Rust questionably makes all pointers !Send+!Sync by default to avoid "footguns"
            // but the real unsafety is in the use (via derefs) of the pointers.
            //
            // For convenience, mark all Vulkan structs as Send+Sync.
            // This doesn't make the crate any less sound, it just moves the thread-safety
            // contract to each command's "unsafe" contract.
            writeln!(out, "unsafe impl Send for {name} {{}}")?;
            writeln!(out, "unsafe impl Sync for {name} {{}}")?;
            match &tyinfo.category {
                Category::Struct { base_in_struct, base_out_struct } => {
                    if (*base_in_struct || *base_out_struct)
                        && name != "VkBaseInStructure"
                        && name != "VkBaseOutStructure"
                    {
                        let s_type = s_type.unwrap();
                        writeln!(
                            out,
                            "impl VkTaggedStructure for {name} {{ const S_TYPE : VkStructureType = {s_type}; }}"
                        )?;
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
    Ok(())
}

fn gen_enums(out: &mut Writer, registry: Node, enum_types: &mut EnumTypeMap) -> io::Result<()> {
    for enums in children_tagged(registry, "enums") {
        gen_enums_block(out, enums, enum_types)?;
    }
    Ok(())
}

fn gen_enum_value(
    out: &mut Writer,
    en: Node,
    ty: String,
    extnumber: Option<i64>,
    enum_types: &mut EnumTypeMap,
) -> io::Result<()> {
    let name = sanitize_ident(en.attribute("name").unwrap());
    let bitpos = int_attr(en, "bitpos");
    let offset = int_attr(en, "offset");
    let value = en.attribute("value").map(c_constant_to_rust);
    let alias = en.attribute("alias");
    maybe_write_deprecated_attr(out, en.attribute("deprecated"), alias)?;
    write!(out, "pub const {name}: {ty} = ")?;
    if let Some(bitpos) = bitpos {
        write!(out, "{:#x}", 1u64 << bitpos)?;
    } else if let Some(offset) = offset {
        let extnumber = int_attr(en, "extnumber").or(extnumber).unwrap();
        let mut val = ext_enum_value(extnumber, offset);
        if en.attribute("dir").is_some() {
            val = -val;
        }
        write!(out, "{val}")?;
    } else if let Some(value) = value {
        write!(out, "{value}")?;
    } else if let Some(alias) = alias {
        write!(out, "{alias}")?;
    };
    writeln!(out, ";")?;
    enum_types.insert(name.to_string(), ty);
    Ok(())
}

fn gen_enums_block(out: &mut Writer, node: Node, enum_types: &mut EnumTypeMap) -> io::Result<()> {
    match node.attribute("type").unwrap() {
        "bitmask" => {
            let name = node.attribute("name").map(sanitize_ident).unwrap();
            let bitwidth = int_attr(node, "bitwidth").unwrap_or(32);
            let ty = match bitwidth {
                64 => "VkFlags64",
                32 => "VkFlags",
                _ => panic!("unexpected bitwidth {bitwidth}"),
            };
            write!(out, "pub type {name} = {ty};\n")?;
            for en in children_tagged(node, "enum") {
                gen_enum_value(out, en, ty.to_string(), None, enum_types)?;
            }
        }
        "enum" => {
            let name = node.attribute("name").map(sanitize_ident).unwrap();
            let bitwidth = int_attr(node, "bitwidth").unwrap_or(32);
            let ty = match bitwidth {
                32 => "i32",
                64 => "i64",
                _ => panic!("unexpected bitwidth {bitwidth}"),
            };
            write!(out, "pub type {name} = {ty};\n")?;
            for en in children_tagged(node, "enum") {
                gen_enum_value(out, en, ty.to_string(), None, enum_types)?;
            }
        }
        "constants" => {
            for en in children_tagged(node, "enum") {
                let ty = c_type_to_rust(en.attribute("type").unwrap(), TypeContext::Field);
                gen_enum_value(out, en, ty.to_string(), None, enum_types)?;
            }
        }
        _ => panic!("unexpected enum kind"),
    };
    Ok(())
}

fn parse_command_or_funcptr<'a, 'input>(node: Node<'a, 'input>) -> Option<FuncInfo> {
    let proto = child_tagged(node, "proto").unwrap();
    let proto = node_text(&proto);
    let proto = parse_c_declarator(&proto).unwrap();
    let mut params = vec![];
    for param in children_tagged(node, "param") {
        if !is_vulkan_api(param) {
            continue;
        }
        let text = node_text(&param);
        let mut decl = parse_c_declarator(&text).unwrap();
        decl.len_annotation = param.attribute("len").map(|s| s.to_string());
        params.push(decl);
    }
    Some(FuncInfo { proto, params })
}

fn parse_command<'a, 'input>(
    node: Node<'a, 'input>,
    command_infos: &CommandMap<'a, 'input>,
) -> Option<CommandInfo<'a, 'input>> {
    if let Some(alias) = node.attribute("alias") {
        let name = node.attribute("name").unwrap();
        let alias_info = command_infos.get(alias).unwrap();
        Some(CommandInfo {
            node,
            name: name.to_string(),
            alias: Some(alias.to_string()),
            func: alias_info.func.clone(),
            dispatch: alias_info.dispatch,
            vulkan_supported: Cell::new(false),
            generated: Cell::new(false),
        })
    } else {
        let func_info = parse_command_or_funcptr(node).unwrap();
        let dispatch =
            infer_command_dispatch_type(&func_info.proto.name, func_info.params.first().map(|p| p.inner_ty.as_str()));
        Some(CommandInfo {
            node,
            name: func_info.proto.name.clone(),
            alias: None,
            func: func_info,
            dispatch,
            vulkan_supported: Cell::new(false),
            generated: Cell::new(false),
        })
    }
}

fn parse_commands<'a, 'input>(registry: Node<'a, 'input>) -> CommandMap<'a, 'input> {
    let mut command_map = CommandMap::new();
    let commands = child_tagged(registry, "commands").unwrap();
    for cmd in children_tagged(commands, "command") {
        if !is_vulkan_api(cmd) {
            continue;
        }
        if let Some(info) = parse_command(cmd, &command_map) {
            command_map.insert(info.name.clone(), info);
        }
    }
    eprintln!("Parsed {} commands", command_map.len());
    command_map
}

fn gen_func_sig(out: &mut Writer, func_info: &FuncInfo) -> io::Result<()> {
    write!(out, "(")?;
    for (i, param) in func_info.params.iter().enumerate() {
        if i > 0 {
            write!(out, ", ")?;
        }
        write!(out, "{}: {}", sanitize_ident(&param.name), param.rust_type(TypeContext::Param))?;
    }
    write!(out, ") -> {}", func_info.proto.rust_type(TypeContext::Return))?;
    Ok(())
}

fn gen_command_pfn(out: &mut Writer, cmd: &CommandInfo) -> io::Result<()> {
    let name = &cmd.name;
    if let Some(ref alias) = cmd.alias {
        write!(out, "pub type PFN_{name} = PFN_{alias};\n")?;
        return Ok(());
    }
    write!(out, "pub type PFN_{name} = unsafe extern \"system\" fn")?;
    gen_func_sig(out, &cmd.func)?;
    writeln!(out, ";")?;
    Ok(())
}

/*
fn gen_funcpointer_ty(out: &mut Writer, func_info: &FuncInfo) -> io::Result<()> {
    write!(out, "Option<unsafe extern \"system\" fn")?;
    gen_func_sig(out, func_info)?;
    write!(out, ">")?;
    Ok(())
}*/

fn gen_features(
    out: &mut Writer,
    registry: Node,
    enum_types: &mut EnumTypeMap,
    tymap: &mut TypeMap,
    cmdmap: &mut CommandMap,
) -> io::Result<()> {
    for feature in children_tagged(registry, "feature") {
        if !is_vulkan_api(feature) {
            continue;
        }
        let name = feature.attribute("name").unwrap();
        //let number = int_attr(feature, "number").unwrap();
        writeln!(out, "// Feature: {name}")?;
        for require in children_tagged(feature, "require") {
            gen_require(out, require, None, enum_types, tymap, cmdmap)?;
        }
    }
    Ok(())
}

fn gen_extensions(
    out: &mut Writer,
    registry: Node,
    enum_types: &mut EnumTypeMap,
    tymap: &mut TypeMap,
    cmdmap: &mut CommandMap,
) -> io::Result<()> {
    let extensions = child_tagged(registry, "extensions").unwrap();
    for ext in children_tagged(extensions, "extension") {
        if !is_vulkan_supported_extension(ext) {
            continue;
        }
        let name = ext.attribute("name").unwrap();
        let number = int_attr(ext, "number").unwrap();
        writeln!(out, "// Extension: {name} ({number})")?;
        for require in children_tagged(ext, "require") {
            gen_require(out, require, Some(number), enum_types, tymap, cmdmap)?;
        }
    }
    Ok(())
}

fn gen_require(
    out: &mut Writer,
    require: Node,
    extnumber: Option<i64>,
    enum_types: &mut EnumTypeMap,
    tymap: &mut TypeMap,
    cmdmap: &mut CommandMap,
) -> io::Result<()> {
    for en in children_tagged(require, "enum") {
        let name = en.attribute("name").unwrap();
        // PAIN: Some extensions redefine the same constant.
        //       Look it up and skip if we've already emitted it.
        if enum_types.contains_key(name) {
            continue;
        }
        let alias = en.attribute("alias");
        let value = en.attribute("value").map(c_constant_to_rust);
        let ty = match en.attribute("extends") {
            Some(extends) => extends.to_string(),
            None => {
                // PAIN: vk.xml has <enum> elements without <extends> (usually VK_*_SPEC_VERSION and VK_*_EXTENSION_NAME),
                //       and thus no known type.
                //       If we could emit `#defines` this wouldn't be a problem, but, again, we're not emitting C bindings
                //       (and we can't have rust infer the type either, as this is not possible in consts).
                //       So we infer the type from the value. For now, assume that it is either a 32-bit integer or a string.
                // PAIN²: there is also stuff like `<enum name="VK_ANDROID_NATIVE_BUFFER_NAME" alias="VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME" />`
                //        for which it's impossible to infer the type without somehow resolving the alias.
                //        That's why we have `enum_types`.
                match value {
                    Some(ref value) if value.starts_with('"') => "&'static str".to_string(),
                    Some(_) => "u32".to_string(),
                    None => {
                        match alias {
                            Some(alias) => {
                                // Look up the alias. Hopefully we've seen it before and know its type.
                                // If not, bail out; someone should fix vk.xml already.
                                enum_types.get(alias).unwrap().to_string()
                            }
                            None => {
                                // PAIN^3: sometimes there's no value or alias, e.g.:
                                //         <enum name="VK_LUID_SIZE_KHR" />
                                //         What are we supposed to do with this?
                                //         Assume that this is a duplicate.
                                continue;
                            }
                        }
                    }
                }
            }
        };
        gen_enum_value(out, en, ty, extnumber, enum_types)?;
    }
    for ty in children_tagged(require, "type") {
        let name = ty.attribute("name").unwrap();
        //eprintln!("generating  {name}");
        let info = tymap.get(name).expect("type not found");
        if info.generated.get() {
            // PAIN: types,commands,etc. can be defined by multiple extensions.
            continue;
        }
        // PAIN: vk.xml contains video extensions which reference types in another header
        //       not described by vk.xml (video.xml).
        //       For now, vk_video/*.h are bindgen-ed separately, I've had enough with vk.xml already.
        gen_type(out, &info, tymap)?;
        info.generated.set(true)
    }
    for cmd in children_tagged(require, "command") {
        let name = cmd.attribute("name").unwrap();
        let info = cmdmap.get(name).expect("command not found");
        if info.generated.get() {
            continue;
        }
        gen_command_pfn(out, info)?;
        info.generated.set(true);
    }
    Ok(())
}

fn gen_vk_dispatch_table(
    out: &mut Writer,
    name: &str,
    inherits: Option<&str>,
    funcs: Vec<&CommandInfo>,
    tymap: &TypeMap,
) -> io::Result<()> {
    if !funcs.is_empty() {
        writeln!(out, "dispatch_table! {{ {name};")?;
        indent(out);
        if let Some(inherits) = inherits {
            writeln!(out, "[inherit: {inherits}]")?;
        }
        for cmd in funcs.iter() {
            let vk_cmd_name = &cmd.name;
            let cmd_name = vk_cmd_name.strip_prefix("vk").unwrap();
            write!(out, "{cmd_name}")?;
            gen_func_sig(out, &cmd.func)?;
            writeln!(out, ",PFN_{vk_cmd_name},c\"{vk_cmd_name}\";")?;
        }
        dedent(out);
        writeln!(out, "}}")?;
        // write function wrappers
        writeln!(out, "impl {name} {{")?;
        indent(out);
        for cmd in funcs.iter() {
            gen_command_wrapper(out, cmd, tymap)?;
        }
        dedent(out);
        writeln!(out, "}}")?;
    }
    Ok(())
}

fn is_pnext_out_struct(tymap: &TypeMap, rty: &str) -> bool {
    tymap
        .get(rty)
        .map(|tyinfo| match tyinfo.category {
            Category::Struct { base_out_struct: true, .. } => true,
            _ => false,
        })
        .unwrap_or(false)
}

/*
/// Some objects are passed as non-const pointers, which make them look like outparams if passed
/// as the last parameter, but they aren't.
fn looks_like_outparam_but_isnt(rty: &str) -> bool {
    match rty {
        "wl_display" => true,   // vkGetPhysicalDeviceWaylandPresentationSupportKHR
        "ubm_device" => true,
        "IDirectFB" => true,

        _ => false,
    }
}*/

/*
fn is_outparam_blacklisted(cmd: &str) -> bool {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^vkGetPhysicalDevice(\w*)PresentationSupport([A-Z0-9]*)$").unwrap());
    RE.is_match(cmd)
}*/

fn gen_command_wrapper(out: &mut Writer, cmd: &CommandInfo, _tymap: &TypeMap) -> io::Result<()> {
    let nparams = cmd.func.params.len();
    let vk_cmd_name = &cmd.name;
    let cmd_name = vk_cmd_name.strip_prefix("vk").unwrap();
    let return_type = cmd.func.proto.rust_type(TypeContext::Return);
    writeln!(out, "#[inline(always)]")?;

    // check for outparams
    let mut noutp = 0;

    //if !is_outparam_blacklisted(&cmd.name) {
    //    for i in (0..cmd.func.params.len()).rev() {
    //        let param = &cmd.func.params[i];
    //        let ty = param.rust_type(false);
    //        // must be a pointer
    //        if ty != "*mut c_void"
    //            //&& return_type == "VkResult"
    //            && param.len_annotation.is_none()
    //            && let Some(rty) = ty.strip_prefix("*mut ")
    //            && !is_pnext_out_struct(tymap, rty)
    //        // && !looks_like_outparam_but_isnt(rty)
    //        {
    //            // valid outparam
    //            noutp += 1;
    //            continue;
    //        }
    //        break;
    //    }
    //}

    if noutp > 0 {
        write!(out, "pub unsafe fn {cmd_name}(&self")?;
        for param in cmd.func.params.iter().take(nparams - noutp) {
            write!(out, ", {}: {}", sanitize_ident(&param.name), param.rust_type(TypeContext::Param))?;
        }
        write!(out, ")")?;

        let outparams = &cmd.func.params[nparams - noutp..];
        //let outparam_name = &last_param.name;
        let outparam_type = if noutp > 1 {
            format!(
                "({})",
                outparams
                    .iter()
                    .map(|p| p.rust_type(TypeContext::Param).strip_prefix("*mut ").unwrap().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else {
            outparams[0].rust_type(TypeContext::Param).strip_prefix("*mut ").unwrap().to_string()
        };

        if return_type == "VkResult" {
            // wrap in Result<T, VkResult>
            writeln!(out, " -> Result<{outparam_type}, VkResult> {{")?;
            indent(out);
            writeln!(out, "let mut __result = MaybeUninit::uninit();")?;
            write!(out, "unsafe {{ (self.{cmd_name})(")?;
            for param in cmd.func.params.iter().take(nparams - noutp) {
                write!(out, "{},", sanitize_ident(&param.name))?;
            }
            if noutp > 1 {
                for i in 0..noutp {
                    write!(out, "&raw mut __result.as_mut_ptr().{i},")?;
                }
            } else {
                write!(out, "__result.as_mut_ptr()")?;
            }
            writeln!(out, ").assume_init_on_success(__result) }}")?;
            dedent(out);
            writeln!(out, "}}")?;
        } else {
            // direct return
            assert!(
                return_type == "()",
                "expected `void` or `VkResult` return type for command with outparams, got `{}` for outparams `{}`",
                return_type,
                outparam_type
            );
            writeln!(out, " -> {outparam_type} {{")?;
            indent(out);
            writeln!(out, "let mut __result = MaybeUninit::uninit();")?;
            write!(out, "unsafe {{ (self.{cmd_name})(")?;
            for param in cmd.func.params.iter().take(nparams - noutp) {
                write!(out, "{},", sanitize_ident(&param.name))?;
            }
            if noutp > 1 {
                for i in 0..noutp {
                    write!(out, "&raw mut __result.as_mut_ptr().{i},")?;
                }
            } else {
                write!(out, "__result.as_mut_ptr()")?;
            }
            write!(out, ");")?;
            writeln!(out, "__result.assume_init() }}")?;
            dedent(out);
            writeln!(out, "}}")?;
        }
    } else {
        write!(out, "pub unsafe fn {cmd_name}(&self")?;
        for param in cmd.func.params.iter() {
            write!(out, ", {}: {}", sanitize_ident(&param.name), param.rust_type(TypeContext::Param))?;
        }
        writeln!(out, ") -> {return_type} {{",)?;
        indent(out);
        write!(out, "unsafe {{ (self.{cmd_name})(")?;
        for (i, param) in cmd.func.params.iter().enumerate() {
            if i > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{}", sanitize_ident(&param.name))?;
        }
        writeln!(out, ") }}")?;
        dedent(out);
        writeln!(out, "}}")?;
    }
    Ok(())
}

// TODO: consider bundling (device|instance) + the dispatch tables together, like ash.
//       This would remove one parameter to every function call.
fn gen_core_dispatch_tables(out: &mut Writer, registry: Node, cmds: &CommandMap, tymap: &TypeMap) -> io::Result<()> {
    // PAIN: Within vk.xml, Vulkan API versions are divided in smaller features (VK_{BASE,GRAPHICS,COMPUTE}_VERSION_*_*),
    //       and form a dependency tree via the "depends" attribute. However, this is useless for
    //       grouping commands by API version, so rely on "number" instead.
    let mut api_version_features = BTreeMap::new();
    for feature in children_tagged(registry, "feature") {
        let number = feature.attribute("number").unwrap().replace('.', "_");
        api_version_features.entry(number).or_insert_with(Vec::new).push(feature);
    }
    for (api_version, features) in api_version_features {
        // split instance/device commands
        let mut entry_fns = vec![];
        let mut instance_fns = vec![];
        let mut device_fns = vec![];
        for feature in features.iter() {
            for req in children_tagged(*feature, "require") {
                for cmd in children_tagged(req, "command") {
                    let info = &cmds[cmd.attribute("name").unwrap()];
                    if !info.generated.get() {
                        continue;
                    }
                    match &info.dispatch {
                        DispatchType::Entry => entry_fns.push(info),
                        DispatchType::Instance => instance_fns.push(info),
                        DispatchType::Device => device_fns.push(info),
                    }
                }
            }
        }
        // shamelessly hardcode previous version dependencies
        let entry_previous_version = match &*api_version {
            "1_1" => Some("1_0"),
            _ => None,
        };
        let instance_previous_version = match &*api_version {
            "1_3" => Some("1_1"),
            "1_1" => Some("1_0"),
            _ => None,
        };
        let device_previous_version = match &*api_version {
            //"1_5" => Some("1_4"), // not there yet!
            "1_4" => Some("1_3"),
            "1_3" => Some("1_2"),
            "1_2" => Some("1_1"),
            "1_1" => Some("1_0"),
            _ => None,
        };
        writeln!(out, "// Vulkan {api_version}")?;

        gen_vk_dispatch_table(
            out,
            &format!("Vulkan_{api_version}_EntryDispatch"),
            entry_previous_version.map(|v| format!("Vulkan_{v}_EntryDispatch")).as_deref(),
            entry_fns,
            tymap,
        )?;
        gen_vk_dispatch_table(
            out,
            &format!("Vulkan_{api_version}_InstanceDispatch"),
            instance_previous_version.map(|v| format!("Vulkan_{v}_InstanceDispatch")).as_deref(),
            instance_fns,
            tymap,
        )?;
        gen_vk_dispatch_table(
            out,
            &format!("Vulkan_{api_version}_DeviceDispatch"),
            device_previous_version.map(|v| format!("Vulkan_{v}_DeviceDispatch")).as_deref(),
            device_fns,
            tymap,
        )?;
    }
    Ok(())
}

fn gen_ext_dispatch_tables(out: &mut Writer, registry: Node, cmds: &CommandMap, tymap: &TypeMap) -> io::Result<()> {
    let extensions = child_tagged(registry, "extensions").unwrap();
    for ext in children_tagged(extensions, "extension") {
        if !is_vulkan_supported_extension(ext) {
            continue;
        }
        let name = ext.attribute("name").unwrap();
        let number = int_attr(ext, "number").unwrap();
        // split instance/device commands
        let mut entry_fns = vec![];
        let mut instance_fns = vec![];
        let mut device_fns = vec![];
        for req in children_tagged(ext, "require") {
            let depends = req.attribute("depends");
            if let Some(_depends) = depends {
                // PAIN: Some extensions depend on other extensions, which may not be enabled.
                continue;
            }

            for cmd in children_tagged(req, "command") {
                let info = &cmds[cmd.attribute("name").unwrap()];
                if !info.generated.get() {
                    continue;
                }
                match &info.dispatch {
                    DispatchType::Entry => entry_fns.push(info),
                    DispatchType::Instance => instance_fns.push(info),
                    DispatchType::Device => device_fns.push(info),
                }
            }
        }
        if entry_fns.is_empty() && instance_fns.is_empty() && device_fns.is_empty() {
            continue;
        }
        writeln!(out, "// Extension: {name} ({number})")?;
        let ext_name = name.strip_prefix("VK_").unwrap().to_ascii_lowercase();
        writeln!(out, "pub mod {ext_name} {{")?;
        indent(out);
        writeln!(out, "use super::*;")?;
        if !entry_fns.is_empty() {
            gen_vk_dispatch_table(out, "EntryDispatch", None, entry_fns, tymap)?;
        }
        if !instance_fns.is_empty() {
            gen_vk_dispatch_table(out, "InstanceDispatch", None, instance_fns, tymap)?;
        }
        if !device_fns.is_empty() {
            gen_vk_dispatch_table(out, "DeviceDispatch", None, device_fns, tymap)?;
        }
        dedent(out);
        writeln!(out, "}}")?;
    }
    Ok(())
}

fn gen_combined_dispatch_tables(
    out: &mut Writer,
    registry: Node,
    cmds: &CommandMap,
    tymap: &TypeMap,
) -> io::Result<()> {
    // scan feature & extension tables for commands
    // PAIN: we can't directly iterate over commands because the <commands> table doesn't specify
    //       supported APIs (those are in individual <feature>/<extension> records).
    for feature in children_tagged(registry, "feature") {
        if !is_vulkan_api(feature) {
            continue;
        }
        for req in children_tagged(feature, "require") {
            for cmd in children_tagged(req, "command") {
                let name = cmd.attribute("name").unwrap();
                cmds[name].vulkan_supported.set(true);
            }
        }
    }
    let extensions = child_tagged(registry, "extensions").unwrap();
    for ext in children_tagged(extensions, "extension") {
        if !is_vulkan_supported_extension(ext) {
            continue;
        }
        for req in children_tagged(ext, "require") {
            for cmd in children_tagged(req, "command") {
                let name = cmd.attribute("name").unwrap();
                cmds[name].vulkan_supported.set(true);
            }
        }
    }
    let mut entry_fns = vec![];
    let mut device_fns = vec![];
    let mut instance_fns = vec![];
    for cmd in cmds.values() {
        if !cmd.vulkan_supported.get() {
            continue;
        }
        match &cmd.dispatch {
            DispatchType::Entry => entry_fns.push(cmd),
            DispatchType::Instance => instance_fns.push(cmd),
            DispatchType::Device => device_fns.push(cmd),
        }
    }
    if !entry_fns.is_empty() {
        gen_vk_dispatch_table(out, "EntryDispatchCombined", None, entry_fns, tymap)?;
    }
    if !instance_fns.is_empty() {
        gen_vk_dispatch_table(out, "InstanceDispatchCombined", None, instance_fns, tymap)?;
    }
    if !device_fns.is_empty() {
        gen_vk_dispatch_table(out, "DeviceDispatchCombined", None, device_fns, tymap)?;
    }
    Ok(())
}

static FORMAT_INFO_PREAMBLE: &str = r#"// Generated by vulkan-generator; do not edit
use crate::generated::*;

/// Numeric format of a component.
/// See <https://docs.vulkan.org/spec/latest/chapters/formats.html#formats-identification>.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NumericFormat {
    UNORM,
    SNORM,
    USCALED,
    SSCALED,
    UINT,
    SINT,
    SFLOAT,
    UFLOAT,
    SRGB,
    BOOL,
    SFIXED5,
}

#[derive(Copy, Clone, Debug)]
pub struct ComponentInfo {
    pub name: &'static str,
    pub bits: u8,
    pub numeric_format: NumericFormat,
    pub plane_index: Option<u8>,
}

#[derive(Copy, Clone, Debug)]
pub struct PlaneInfo {
    pub index: u8,
    pub width_divisor: u32,
    pub height_divisor: u32,
    pub compatible: VkFormat,
}

#[derive(Copy, Clone, Debug)]
pub struct FormatInfo {
    pub name: &'static str,
    /// Size in bytes of one texel block.
    pub block_size: u32,
    /// Number of texels per texel block.
    pub texels_per_block: u32,
    /// Width/height/depth extent of one texel block. `[1, 1, 1]` for uncompressed formats.
    pub block_extent: [u32; 3],
    /// Bit width of the packed representation, if applicable.
    pub packed: Option<u32>,
    /// Chroma subsampling for YCbCr formats ("420", "422", or "444").
    pub chroma: Option<&'static str>,
    /// Compression scheme name for block-compressed formats (e.g. "BC", "ETC2").
    pub compressed: Option<&'static str>,
    /// Image aspects applicable to this format.
    pub aspects: VkImageAspectFlags,
    /// Component descriptions.
    pub components: &'static [ComponentInfo],
    /// Plane descriptions for multi-planar YCbCr formats.
    pub planes: &'static [PlaneInfo],
    /// SPIR-V image format name, if any.
    pub spirv_image_format: &'static [&'static str],
    /// Format class (e.g. "32-bit", "BC1_RGB", "D16S8").
    pub class: &'static str,
}

"#;

fn gen_format_infos(out: &mut Writer, registry: Node) -> io::Result<()> {
    writeln!(out, "{FORMAT_INFO_PREAMBLE}")?;
    let formats = child_tagged(registry, "formats").unwrap();
    for format in children_tagged(formats, "format") {
        let name = format.attribute("name").unwrap();
        let class = format.attribute("class").unwrap();
        let block_size = format.attribute("blockSize").unwrap();
        let texels_per_block = format.attribute("texelsPerBlock").unwrap();
        let block_extent = format.attribute("blockExtent").unwrap_or("1,1,1");
        let packed = match format.attribute("packed") {
            Some(packed) => format!("Some({packed})"),
            None => format!("None"),
        };
        let compressed = match format.attribute("compressed") {
            Some(compressed) => format!("Some(\"{compressed}\")"),
            None => format!("None"),
        };
        let chroma = match format.attribute("chroma") {
            Some(chroma) => format!("Some(\"{chroma}\")"),
            None => format!("None"),
        };
        struct Component<'a> {
            name: &'a str,
            bits: &'a str,
            numeric_format: &'a str,
            plane_index: Option<&'a str>,
        }
        let mut color_aspect = false;
        let mut depth_aspect = false;
        let mut stencil_aspect = false;
        let mut components = String::new();
        for component in children_tagged(format, "component") {
            let comp_name = component.attribute("name").unwrap();
            let bits = component.attribute("bits").unwrap();
            let numeric_format = component.attribute("numericFormat").unwrap();
            let plane_index = component.attribute("planeIndex");
            /*classes.entry(class.to_string()).or_insert_with(Vec::new).push(Component {
                name: comp_name,
                bits,
                numeric_format,
                plane_index,
            });*/
            match comp_name {
                "R" | "G" | "B" | "A" => {
                    color_aspect = true;
                }
                "D" => {
                    depth_aspect = true;
                }
                "S" => {
                    stencil_aspect = true;
                }
                _ => {
                    panic!("Unexpected component name: {}", comp_name);
                }
            }
            write!(
                components,
                "ComponentInfo {{ name: \"{}\", bits: {}, numeric_format: NumericFormat::{}, plane_index: {} }},",
                comp_name,
                if bits == "compressed" { "0" } else { bits },
                numeric_format,
                match plane_index {
                    Some(idx) => format!("Some({})", idx),
                    None => "None".to_string(),
                }
            )
            .unwrap();
        }
        let mut planes = String::new();
        for plane in children_tagged(format, "plane") {
            let plane_index = plane.attribute("index").unwrap();
            let width_divisor = plane.attribute("widthDivisor").unwrap();
            let height_divisor = plane.attribute("heightDivisor").unwrap();
            let compatible = plane.attribute("compatible").unwrap();
            write!(
                planes,
                "PlaneInfo {{ index: {}, width_divisor: {}, height_divisor: {}, compatible: {} }},",
                plane_index, width_divisor, height_divisor, compatible
            )
            .unwrap();
        }
        let mut spirv_image_formats = String::new();
        for fmt in children_tagged(format, "spirvimageformat") {
            let spirv_image_format = fmt.attribute("name").unwrap();
            write!(spirv_image_formats, "\"{}\", ", spirv_image_format).unwrap();
        }
        let aspects = match (color_aspect, depth_aspect, stencil_aspect) {
            (true, false, false) => "VK_IMAGE_ASPECT_COLOR_BIT",
            (false, true, false) => "VK_IMAGE_ASPECT_DEPTH_BIT",
            (false, false, true) => "VK_IMAGE_ASPECT_STENCIL_BIT",
            (false, true, true) => "VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT",
            _ => {
                panic!("invalid combination of aspects");
            }
        };

        write!(
            out,
            r#"static FORMAT_INFO_{name}: FormatInfo = FormatInfo {{
    name: "{name}",
    block_size: {block_size},
    texels_per_block: {texels_per_block},
    block_extent: [{block_extent}],
    packed: {packed},
    chroma: {chroma},
    compressed: {compressed},
    aspects: {aspects},
    components: const {{ &[{components}] }},
    planes: const {{ &[{planes}] }},
    spirv_image_format: const {{ &[{spirv_image_formats}] }},
    class: "{class}",
}};

"#
        )?;
    }

    writeln!(out, "pub fn get_format_info(format: VkFormat) -> &'static FormatInfo {{")?;
    writeln!(out, "    match format {{")?;
    for format in children_tagged(formats, "format") {
        let name = format.attribute("name").unwrap();
        writeln!(out, "        {name} => &FORMAT_INFO_{name},")?;
    }
    writeln!(out, "        _ => panic!(\"unknown format: {{:?}}\", format),")?;
    writeln!(out, "    }}")?;
    writeln!(out, "}}")?;
    Ok(())
}

//--------------------------------------------------------------------------------------------------
// Helpers
//--------------------------------------------------------------------------------------------------

/// Checks if a node has an `api` attribute that contains `vulkan`, or no `api` at all.
///
/// Returns false if the `api` doesn't contain `vulkan`.
fn is_vulkan_api(node: Node) -> bool {
    node.attribute("api").map(|s| s.split(',').any(|s| s == "vulkan")).unwrap_or(true)
}

fn is_vulkan_supported_extension(extnode: Node) -> bool {
    extnode.attribute("supported").map(|s| s.split(',').any(|s| s == "vulkan")).unwrap_or(false)
}

/// Returns the command type based on its first parameter.
fn infer_command_dispatch_type(proc: &str, first_param_type: Option<&str>) -> DispatchType {
    // The overhead of the internal dispatch for VkDevice objects can be avoided by obtaining
    // device-specific function pointers for any commands that use a device or device-child object as their dispatchable object
    match proc {
        "vkGetDeviceProcAddr" => return DispatchType::Instance,
        "vkGetInstanceProcAddr" => return DispatchType::Entry,
        _ => {}
    };
    match first_param_type {
        Some("VkInstance") | Some("VkPhysicalDevice") => DispatchType::Instance,
        Some("VkDevice") | Some("VkQueue") | Some("VkCommandBuffer") => DispatchType::Device,
        _ => DispatchType::Entry,
    }
}

/// Writes a `deprecated` attribute.
fn maybe_write_deprecated_attr(out: &mut Writer, deprecated: Option<&str>, alias: Option<&str>) -> io::Result<()> {
    match deprecated {
        Some("true") => write!(out, "#[deprecated]\n")?,
        Some("aliased") => write!(out, "#[deprecated(note = \"use {} instead\")]\n", alias.unwrap())?,
        Some(reason) => write!(out, "#[deprecated(note = \"{reason}\")]\n")?,
        None => {}
    }
    Ok(())
}

/// Context in which a type is used, which affects how it is translated to Rust.
#[derive(Copy, Clone, Eq, PartialEq, Default)]
enum TypeContext {
    #[default]
    Field,
    Return,
    Param,
}

/// Info about a C declarator.
#[derive(Clone, Default)]
struct CDecl {
    /// Name (e.g. `name` in `const char* name[10]`)
    name: String,
    inner_ty: String,
    inner_const: bool,
    outer_const: bool,
    array_len_inner: Option<String>,
    array_len_outer: Option<String>,
    inner_ptr: bool,
    outer_ptr: bool,
    len_annotation: Option<String>,
    bitfield: Option<String>,
}

impl CDecl {
    fn rust_type(&self, ctx: TypeContext) -> String {
        let mut ty = c_type_to_rust(&self.inner_ty, ctx).to_string();
        if self.inner_ptr {
            if self.inner_const {
                ty = format!("*const {ty}");
            } else {
                ty = format!("*mut {ty}");
            }
        }
        if self.outer_ptr {
            if self.outer_const {
                ty = format!("*const {ty}");
            } else {
                ty = format!("*mut {ty}");
            }
        }
        if let Some(ref array_len) = self.array_len_inner {
            if ctx == TypeContext::Param {
                // in C, arrays are always passed by pointer, even those with known sizes
                if self.inner_const {
                    ty = format!("*const {ty}");
                } else {
                    ty = format!("*mut {ty}");
                }
            } else {
                ty = format!("[{ty}; {} as usize]", array_len);
            }
        }
        if let Some(ref array_len) = self.array_len_outer {
            if ctx == TypeContext::Param {
                if self.outer_const {
                    ty = format!("*const {ty}");
                } else {
                    ty = format!("*mut {ty}");
                }
            } else {
                ty = format!("[{ty}; {} as usize]", array_len);
            }
        }
        ty
    }

    fn is_const_ptr(&self) -> bool {
        (self.outer_ptr && self.outer_const) || (!self.outer_const && self.inner_ptr && self.inner_const)
    }

    fn is_ptr(&self) -> bool {
        self.outer_ptr || self.inner_ptr
    }

    fn is_array(&self) -> bool {
        self.array_len_inner.is_some() || self.array_len_outer.is_some()
    }
}

/// Converts a C declarator to its Rust equivalent and writes it to `out`.
///
/// Returns parsed information about the declarator.
///
/// # Example
/// `const char* name[10]` -> `name: [*const c_char; 10]`, returns (`name`, false)
/// `struct VkBaseInStructure* pNext` -> `pNext: *mut VkBaseInStructure`, returns (`pNext`, false)
fn parse_c_declarator<'a>(member: &'a str) -> io::Result<CDecl> {
    // [const] [struct] <type> [*|const *] <name> [ [<array_len>] ] [: bitfield]
    // https://regex101.com/?regex=%5E%5Cs*%28const%5Cs%2B%29%3F%28struct%5Cs%2B%29%3F%28%5Cw%2B%29%5Cs*%28%5C*%29%3F%5Cs*%28const%29%3F%5Cs*%28%5C*%29%3F%5Cs*%28%5Cw%2B%29%5Cs*%28%3F%3A%5C%5B%5Cs*%28%5Cw%2B%29%5Cs*%5C%5D%29%3F%24&testString=const++char32*+const*+ppEnabledExtensionNames+%5B4%5D%0Aconst+++struct+++VkBaseInStructure*+pNext%0AVkStructureType+sType%0Auint8_t+pipelineCacheUUID%5BVK_UUID_SIZE%5D%0Avoid**+ppData%0A&flags=gmu&flavor=rust&delimiter=%22
    static DECL_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\s*(const\s+)?(struct\s+)?(\w+)\s*(\*)?\s*(const)?\s*(\*)?\s*(\w+)\s*(?:\[\s*(\w+)\s*])?\s*(?:\[\s*(\w+)\s*])?\s*(?::\s*(\d+))?\s*$")
            .unwrap()
    });
    // 1 inner const
    // 2 struct
    // 3 inner type
    // 4 inner ptr
    // 5 outer const
    // 6 outer ptr
    // 7 name
    // 8 array len
    // 9 bitfield
    let caps = DECL_RE.captures(member).unwrap();
    let inner_const = caps.get(1).map(|m| m.as_str()).is_some();
    //let struct_ = caps.get(2).map(|m| m.as_str());
    let inner_ty = caps.get(3).map(|m| m.as_str().to_string()).unwrap();
    let inner_ptr = caps.get(4).map(|m| m.as_str()).is_some();
    let outer_const = caps.get(5).map(|m| m.as_str()).is_some();
    let outer_ptr = caps.get(6).map(|m| m.as_str()).is_some();
    let name = caps.get(7).map(|m| m.as_str().to_string()).unwrap();
    let array_len_outer = caps.get(8).map(|m| m.as_str().to_string());
    let array_len_inner = caps.get(9).map(|m| m.as_str().to_string());
    let bitfield = caps.get(10).map(|m| m.as_str().to_string());

    Ok(CDecl {
        name,
        inner_ty,
        inner_const,
        outer_const,
        array_len_inner,
        array_len_outer,
        inner_ptr,
        outer_ptr,
        bitfield,
        len_annotation: None,
    })
}

/// Crude parser for C-style constants in vk.xml.
fn c_constant_to_rust(value: &str) -> String {
    match value {
        "(~0U)" => "u32::MAX".to_string(),
        "(~1U)" => "u32::MAX - 1".to_string(), // VK_QUEUE_FAMILY_EXTERNAL
        "(~2U)" => "u32::MAX - 2".to_string(), // VK_QUEUE_FAMILY_FOREIGN_EXT
        "(~0ULL)" => "u64::MAX".to_string(),
        other => {
            let hex = value.starts_with("0x") || value.starts_with("-0x");
            if let Some(value) = value.strip_suffix("f")
                && !hex
            {
                format!("{}f32", value)
            } else if let Some(value) = value.strip_suffix("F")
                && !hex
            {
                format!("{}f32", value)
            } else if let Some(value) = value.strip_suffix("U") {
                format!("{}u32", value)
            } else if let Some(value) = value.strip_suffix("UL") {
                format!("{}u32", value)
            } else if let Some(value) = value.strip_suffix("ULL") {
                format!("{}u64", value)
            } else {
                value.to_string()
            }
        }
    }
}

/// Converts a C platform type to its rust equivalent
fn c_type_to_rust(ty: &str, ctx: TypeContext) -> &str {
    match ty {
        "uint8_t" => "u8",
        "uint16_t" => "u16",
        "uint32_t" => "u32",
        "uint64_t" => "u64",
        "int8_t" => "i8",
        "int16_t" => "i16",
        "int32_t" => "i32",
        "int64_t" => "i64",
        "float" => "f32",
        "double" => "f64",
        "size_t" => "usize",
        "intptr_t" => "isize",
        "uintptr_t" => "usize",
        "void" if ctx == TypeContext::Return => "()",
        "void" if ctx != TypeContext::Return => "c_void",
        "char" => "c_char",
        "int" => "c_int",
        other => other,
    }
}

fn sanitize_ident(ident: &str) -> Cow<'_, str> {
    match ident {
        "type" | "mod" | "ref" | "self" | "super" | "crate" => Cow::Owned(format!("r#{}", ident)),
        _ => Cow::Borrowed(ident),
    }
}

/// Returns an enumerant value given its extension number and offset.
///
/// See https://registry.khronos.org/vulkan/specs/latest/styleguide.html#extensions-assigning-token-values
fn ext_enum_value(extnum: i64, offset: i64) -> i64 {
    let base = 1_000_000_000;
    let range = 1_000;
    base + (extnum - 1) * range + offset
}

struct IndentedWriter<'a> {
    indent: usize,
    inner: &'a mut dyn Write,
}

impl<'a> IndentedWriter<'a> {
    fn new(inner: &'a mut dyn Write) -> Self {
        Self { indent: 0, inner }
    }
}

impl<'a> Write for IndentedWriter<'a> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        write!(self.inner, "{:indent$}", "", indent = self.indent)?;
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

type Writer<'a> = LineWriter<IndentedWriter<'a>>;

const INDENT: usize = 4;

/// Increase indentation on the specified writer.
fn indent(out: &mut Writer) {
    out.get_mut().indent += INDENT;
}

fn dedent(out: &mut Writer) {
    out.get_mut().indent -= INDENT;
}

fn child_tagged<'a, 'input>(node: Node<'a, 'input>, tag: &str) -> Option<Node<'a, 'input>> {
    node.children().find(|n| n.tag_name().name() == tag)
}

fn children_tagged<'a, 'input, 'tag>(
    node: Node<'a, 'input>,
    tag: &'tag str,
) -> impl Iterator<Item = Node<'a, 'input>> + 'tag
where
    'input: 'tag,
    'a: 'tag,
{
    node.children().filter(move |n| n.tag_name().name() == tag)
}

fn node_text(node: &Node) -> String {
    node.children()
        .filter_map(|n| {
            // filter out <comment>, which appear directly inside <member> ...
            if n.tag_name().name() != "comment" { n.text() } else { None }
        })
        .collect::<String>()
}

fn int_attr(node: Node, name: &str) -> Option<i64> {
    node.attribute(name).map(|s| s.parse::<i64>().unwrap())
}
