use crate::scene::SceneInfoUniforms;
use crate::token::Token;
use anyhow::bail;
use color::Srgba8;
use gpu::vulkan::*;
use gpu::{MemoryLocation, Size3D};
use math::{IVec2, IVec3, IVec4, Mat2, Mat3, Mat4, UVec2, UVec3, UVec4, Vec2, Vec3, Vec4};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::ops::Index;
//--------------------------------------------------------------------------------------------------
// Resource names

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct BufferName(Token<'static>);

impl BufferName {
    pub const fn new(name: &'static str) -> Self {
        Self(Token::new(name))
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct ImageName(Token<'static>);

impl ImageName {
    pub const fn new(name: &'static str) -> Self {
        Self(Token::new(name))
    }
}

#[repr(transparent)]
pub struct ValueName<T: ValueType>(Token<'static>, std::marker::PhantomData<T>);

impl<T: ValueType> ValueName<T> {
    pub const fn new(name: &'static str) -> Self {
        Self(Token::new(name), std::marker::PhantomData)
    }
}

impl<T: ValueType> Copy for ValueName<T> {}

impl<T: ValueType> Clone for ValueName<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ValueType> std::fmt::Debug for ValueName<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ValueName").field(&self.0).finish()
    }
}

impl<T: ValueType> PartialEq for ValueName<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T: ValueType> Eq for ValueName<T> {}

impl<T: ValueType> PartialOrd for ValueName<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: ValueType> Ord for ValueName<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        std::cmp::Ord::cmp(&self.0, &other.0)
    }
}

impl<T: ValueType> std::hash::Hash for ValueName<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.0, state);
    }
}

//--------------------------------------------------------------------------------------------------
// Resource storage

pub(crate) struct Buffer {
    pub(crate) buffer: gpu::BufferUntyped,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ImageSize {
    Fixed { width: u32, height: u32 },
    ScreenRelative { width_ratio: f32, height_ratio: f32 },
}

impl ImageSize {
    fn resolve(&self, screen_width: u32, screen_height: u32) -> Size3D {
        match self {
            ImageSize::Fixed { width, height } => Size3D { width: *width, height: *height, depth: 1 },
            ImageSize::ScreenRelative { width_ratio, height_ratio } => Size3D {
                width: (screen_width as f32 * width_ratio) as u32,
                height: (screen_height as f32 * height_ratio) as u32,
                depth: 1,
            },
        }
    }
}

pub(crate) struct Image {
    pub(crate) image: gpu::Image,
    format: gpu::Format,
    size: ImageSize,
}

pub(crate) struct Resource {
    pub(crate) kind: ResourceKind,
    pub(crate) overridden: bool,
}

pub(crate) enum ResourceKind {
    Buffer(Buffer),
    Image(Image),
    I32(i32),
    IVec2(IVec2),
    IVec3(IVec3),
    IVec4(IVec4),
    U32(u32),
    U64(u64),
    UVec2(UVec2),
    UVec3(UVec3),
    UVec4(UVec4),
    F32(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    Vec4(Vec4),
    Mat2(Mat2),
    Mat3(Mat3),
    Mat4(Mat4),
    Srgba8(Srgba8),
}

//--------------------------------------------------------------------------------------------------
// Conversions between Rust values and `Resource`

/// Trait implemented by types that can be put on the global board.
trait ValueTypePrivate: Copy {
    fn into_resource(self) -> ResourceKind;
    fn from_resource(item: &ResourceKind) -> Option<&Self>
    where
        Self: Sized;
}

#[allow(private_bounds)]
pub trait ValueType: ValueTypePrivate {}

impl<T: ValueTypePrivate> ValueType for T {}

macro_rules! impl_value_type {
    ($($ty:ty => $variant:ident),* $(,)?) => {
        $(
            impl ValueTypePrivate for $ty {
                fn into_resource(self) -> ResourceKind {
                    ResourceKind::$variant(self)
                }
                fn from_resource(resource: &ResourceKind) -> Option<&Self> {
                    if let ResourceKind::$variant(value) = resource { Some(value) } else { None }
                }
            }
        )*
    };
}

impl_value_type! {
    i32 => I32,
    IVec2 => IVec2,
    IVec3 => IVec3,
    IVec4 => IVec4,
    u32 => U32,
    u64 => U64,
    UVec2 => UVec2,
    UVec3 => UVec3,
    UVec4 => UVec4,
    f32 => F32,
    Vec2 => Vec2,
    Vec3 => Vec3,
    Vec4 => Vec4,
    Mat2 => Mat2,
    Mat3 => Mat3,
    Mat4 => Mat4,
    Srgba8 => Srgba8,
}

//--------------------------------------------------------------------------------------------------
// Render context

#[derive(Default)]
pub struct RenderCtx {
    screen_width: u32,
    screen_height: u32,
    scene_info: Option<SceneInfoUniforms>,
    resources: HashMap<Token<'static>, Resource>,
}

impl RenderCtx {
    /// Creates an empty set of uniform values.
    pub fn new(screen_width: u32, screen_height: u32) -> Self {
        Self { screen_width, screen_height, scene_info: None, resources: HashMap::new() }
    }

    /// Sets the current screen size.
    pub fn set_screen_size(&mut self, width: u32, height: u32) {
        self.screen_width = width;
        self.screen_height = height;
    }

    pub fn set<T: ValueType>(&mut self, name: ValueName<T>, value: T) {
        match self.resources.entry(name.0) {
            Entry::Occupied(mut entry) => {
                let resource = entry.get_mut();
                if !resource.overridden {
                    resource.kind = value.into_resource();
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(Resource { kind: value.into_resource(), overridden: false });
            }
        }
    }

    pub fn resources_mut(&mut self) -> impl Iterator<Item = (Token<'static>, &mut Resource)> {
        self.resources.iter_mut().map(|(k, v)| (*k, v))
    }

    pub fn declare_render_target(&mut self, name: ImageName, format: gpu::Format) -> anyhow::Result<()> {
        let size = ImageSize::ScreenRelative { width_ratio: 1.0, height_ratio: 1.0 };
        let new_size = size.resolve(self.screen_width, self.screen_height);
        match self.resources.get(&name.0) {
            Some(Resource { kind: ResourceKind::Image(image), .. }) => {
                if image.format == format && image.size == size && new_size == image.image.size() {
                    // no need to reallocate
                    return Ok(());
                }
            }
            None => {}
            _ => bail!("resource {:?} is not an image", name),
        }
        // create or recreate
        let aspects = gpu::aspects_for_format(format);
        let usage = gpu::ImageUsage::SAMPLED
            | gpu::ImageUsage::STORAGE
            | if (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0 {
                gpu::ImageUsage::DEPTH_STENCIL_ATTACHMENT
            } else {
                gpu::ImageUsage::COLOR_ATTACHMENT
            };
        let image = gpu::Image::new(gpu::ImageCreateInfo {
            memory_location: MemoryLocation::GpuOnly,
            type_: gpu::ImageType::Image2D,
            width: new_size.width,
            height: new_size.height,
            format,
            usage,
            ..
        });
        self.resources
            .insert(name.0, Resource { kind: ResourceKind::Image(Image { image, size, format }), overridden: false });
        Ok(())
    }

    pub fn require_image(&self, name: ImageName) -> anyhow::Result<&gpu::Image> {
        match self.resources.get(&name.0) {
            Some(Resource { kind: ResourceKind::Image(image), .. }) => Ok(&image.image),
            _ => bail!("image {:?} not found", name),
        }
    }

    pub fn require_buffer(&self, name: BufferName) -> anyhow::Result<&gpu::BufferUntyped> {
        match self.resources.get(&name.0) {
            Some(Resource { kind: ResourceKind::Buffer(buffer), .. }) => Ok(&buffer.buffer),
            _ => bail!("buffer {:?} not found", name),
        }
    }

    pub fn require_value<T: ValueType>(&self, name: ValueName<T>) -> anyhow::Result<T> {
        match self.resources.get(&name.0) {
            Some(Resource { kind, .. }) => {
                T::from_resource(kind).ok_or_else(|| anyhow::anyhow!("value {:?} has wrong type", name)).copied()
            }
            None => bail!("value {:?} not found", name),
        }
    }
}

impl Index<BufferName> for RenderCtx {
    type Output = gpu::BufferUntyped;
    fn index(&self, name: BufferName) -> &Self::Output {
        self.require_buffer(name).unwrap()
    }
}

impl Index<ImageName> for RenderCtx {
    type Output = gpu::Image;
    fn index(&self, name: ImageName) -> &Self::Output {
        self.require_image(name).unwrap()
    }
}

impl<T: ValueType> Index<ValueName<T>> for RenderCtx {
    type Output = T;
    fn index(&self, name: ValueName<T>) -> &Self::Output {
        match self.resources.get(&name.0) {
            Some(Resource { kind, .. }) => T::from_resource(kind).unwrap(),
            None => panic!("value {:?} not found", name),
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Render passes

pub trait RenderPass {
    fn render(&self, ctx: &mut RenderCtx) -> anyhow::Result<()>;
}

pub struct PassRegistration {
    pub name: &'static str,
    pub priority: i32,
    #[doc(hidden)]
    pub constructor: fn() -> Box<dyn RenderPass>,
}

inventory::collect!(PassRegistration);

#[macro_export]
macro_rules! register_pass {
    ($pass:ty $(, priority=$priority:expr)?) => {
        inventory::submit! {
            $crate::render::PassRegistration {
                name: ::std::stringify!($pass),
                priority: 0 $(+ $priority)?,
                constructor: || -> Box<dyn $crate::render::RenderPass> {
                    Box::new(<$pass>::default())
                },
            }
        }
    };
}

#[macro_export]
macro_rules! register_pass_function {
    ($pass_fn:path $(, priority=$priority:expr)?) => {
        inventory::submit! {
            $crate::render::PassRegistration {
                name: ::std::stringify!($pass_fn),
                priority: 0 $(+ $priority)?,
                constructor: || -> Box<dyn $crate::render::RenderPass> {
                    struct PassFn;
                    impl $crate::render::RenderPass for PassFn {
                        fn render(&self, ctx: &mut $crate::render::RenderCtx) -> anyhow::Result<()> {
                            $pass_fn(ctx)
                        }
                    }
                    Box::new(PassFn)
                },
            }
        }
    };
}

//--------------------------------------------------------------------------------------------------
// Helper macro for declaring resource name constants

#[macro_export]
macro_rules! resource_names {
    ($( $(#[$attr:meta])* $v:vis const $name:ident : $ty:ident);* $(;)?) => {
        $(
            $(#[$attr])*
            $v const $name: resource_names!(@token_type $ty) = <resource_names!(@token_type $ty)>::new(::std::stringify!($name));
        )*
    };
    (@token_type image) => { $crate::render::ImageName };
    (@token_type buffer) => { $crate::render::BufferName };
    (@token_type i32) => { $crate::render::ValueName<i32> };
    (@token_type ivec2) => { $crate::render::ValueName<math::IVec2> };
    (@token_type ivec3) => { $crate::render::ValueName<math::IVec3> };
    (@token_type ivec4) => { $crate::render::ValueName<math::IVec4> };
    (@token_type u32) => { $crate::render::ValueName<u32> };
    (@token_type u64) => { $crate::render::ValueName<u64> };
    (@token_type uvec2) => { $crate::render::ValueName<math::UVec2> };
    (@token_type uvec3) => { $crate::render::ValueName<math::UVec3> };
    (@token_type uvec4) => { $crate::render::ValueName<math::UVec4> };
    (@token_type f32) => { $crate::render::ValueName<f32> };
    (@token_type vec2) => { $crate::render::ValueName<math::Vec2> };
    (@token_type vec3) => { $crate::render::ValueName<math::Vec3> };
    (@token_type vec4) => { $crate::render::ValueName<math::Vec4> };
    (@token_type mat2) => { $crate::render::ValueName<math::Mat2> };
    (@token_type mat3) => { $crate::render::ValueName<math::Mat3> };
    (@token_type mat4) => { $crate::render::ValueName<math::Mat4> };
    (@token_type srgba8) => { $crate::render::ValueName<color::Srgba8> };
    (@token_type color) => { $crate::render::ValueName<color::Srgba8> };
}

#[cfg(test)]
mod tests {
    use crate::render::{RenderCtx, RenderPass};
    use gpu::vulkan::{VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM};

    resource_names! {
        pub const G_BUFFER_COLOR   : image;
        pub const G_BUFFER_DEPTH   : image;
    }

    pub struct ClearPass;

    impl RenderPass for ClearPass {
        fn render(&self, c: &mut RenderCtx) -> anyhow::Result<()> {
            c.declare_render_target(G_BUFFER_COLOR, VK_FORMAT_R8G8B8A8_UNORM)?;
            c.declare_render_target(G_BUFFER_DEPTH, VK_FORMAT_D32_SFLOAT)?;

            gpu::clear_image_float(&c[G_BUFFER_COLOR], [0.0, 0.0, 0.0, 1.0]);
            gpu::clear_depth_image(&c[G_BUFFER_DEPTH], 1.0);

            Ok(())
        }
    }
}
