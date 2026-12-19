use wasmtime::component::{Resource, ResourceTable};

use super::planitia::plugins;

use ::gpu::vulkan::*;

// FIXME: we need these conversions until WIT supports constants and flags.
fn convert_image_type(type_: plugins::gpu::ImageType) -> ::gpu::ImageType {
    match type_ {
        plugins::gpu::ImageType::Image1d => ::gpu::ImageType::Image1D,
        plugins::gpu::ImageType::Image2d => ::gpu::ImageType::Image2D,
        plugins::gpu::ImageType::Image3d => ::gpu::ImageType::Image3D,
    }
}

fn convert_image_usage(usage: plugins::gpu::ImageUsage) -> ::gpu::ImageUsage {
    let mut out = ::gpu::ImageUsage::empty();
    if usage.contains(plugins::gpu::ImageUsage::STORAGE) {
        out |= ::gpu::ImageUsage::STORAGE;
    }
    if usage.contains(plugins::gpu::ImageUsage::SAMPLED) {
        out |= ::gpu::ImageUsage::SAMPLED;
    }
    if usage.contains(plugins::gpu::ImageUsage::COLOR_ATTACHMENT) {
        out |= ::gpu::ImageUsage::COLOR_ATTACHMENT;
    }
    if usage.contains(plugins::gpu::ImageUsage::DEPTH_STENCIL_ATTACHMENT) {
        out |= ::gpu::ImageUsage::DEPTH_STENCIL_ATTACHMENT;
    }
    if usage.contains(plugins::gpu::ImageUsage::INPUT_ATTACHMENT) {
        out |= ::gpu::ImageUsage::INPUT_ATTACHMENT;
    }
    out
}

fn convert_buffer_usage(usage: plugins::gpu::BufferUsage) -> ::gpu::BufferUsage {
    let mut out = ::gpu::BufferUsage::empty();
    if usage.contains(plugins::gpu::BufferUsage::UNIFORM_TEXEL) {
        out |= ::gpu::BufferUsage::UNIFORM_TEXEL_BUFFER;
    }
    if usage.contains(plugins::gpu::BufferUsage::STORAGE_TEXEL) {
        out |= ::gpu::BufferUsage::STORAGE_TEXEL_BUFFER;
    }
    if usage.contains(plugins::gpu::BufferUsage::UNIFORM) {
        out |= ::gpu::BufferUsage::UNIFORM;
    }
    out
}

fn convert_image_aspect(aspect: plugins::gpu::ImageAspect) -> ::gpu::ImageAspect {
    match aspect {
        plugins::gpu::ImageAspect::All => ::gpu::ImageAspect::All,
        plugins::gpu::ImageAspect::Depth => ::gpu::ImageAspect::Depth,
        plugins::gpu::ImageAspect::Stencil => ::gpu::ImageAspect::Stencil,
    }
}

fn convert_barrier_flags(flags: plugins::gpu::BarrierFlags) -> ::gpu::BarrierFlags {
    let mut out = ::gpu::BarrierFlags::empty();
    if flags.contains(plugins::gpu::BarrierFlags::STORAGE) {
        out |= ::gpu::BarrierFlags::STORAGE;
    }
    if flags.contains(plugins::gpu::BarrierFlags::TEXTURE) {
        out |= ::gpu::BarrierFlags::TEXTURE;
    }
    if flags.contains(plugins::gpu::BarrierFlags::INDIRECT) {
        out |= ::gpu::BarrierFlags::INDIRECT;
    }
    if flags.contains(plugins::gpu::BarrierFlags::UNIFORM) {
        out |= ::gpu::BarrierFlags::UNIFORM;
    }
    out
}

fn convert_filter(filter: plugins::gpu::Filter) -> VkFilter {
    match filter {
        plugins::gpu::Filter::Nearest => VK_FILTER_NEAREST,
        plugins::gpu::Filter::Linear => VK_FILTER_LINEAR,
    }
}

fn convert_address_mode(mode: plugins::gpu::AddressMode) -> VkSamplerAddressMode {
    match mode {
        plugins::gpu::AddressMode::Repeat => VK_SAMPLER_ADDRESS_MODE_REPEAT,
        plugins::gpu::AddressMode::MirroredRepeat => VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        plugins::gpu::AddressMode::ClampToEdge => VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        plugins::gpu::AddressMode::ClampToBorder => VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
    }
}

fn convert_topology(topology: plugins::gpu::Topology) -> ::gpu::PrimitiveTopology {
    match topology {
        plugins::gpu::Topology::TriangleList => ::gpu::PrimitiveTopology::TriangleList,
        plugins::gpu::Topology::TriangleStrip => ::gpu::PrimitiveTopology::TriangleStrip,
        plugins::gpu::Topology::LineList => ::gpu::PrimitiveTopology::LineList,
        plugins::gpu::Topology::LineStrip => ::gpu::PrimitiveTopology::LineStrip,
        plugins::gpu::Topology::PointList => ::gpu::PrimitiveTopology::PointList,
        plugins::gpu::Topology::PatchList => ::gpu::PrimitiveTopology::PatchList,
    }
}

fn convert_cull_mode(mode: plugins::gpu::CullMode) -> VkCullModeFlags {
    match mode {
        plugins::gpu::CullMode::None => VK_CULL_MODE_NONE,
        plugins::gpu::CullMode::Front => VK_CULL_MODE_FRONT_BIT,
        plugins::gpu::CullMode::Back => VK_CULL_MODE_BACK_BIT,
        plugins::gpu::CullMode::FrontAndBack => VK_CULL_MODE_FRONT_AND_BACK,
    }
}

fn convert_front_face(face: plugins::gpu::FrontFace) -> VkFrontFace {
    match face {
        plugins::gpu::FrontFace::Clockwise => VK_FRONT_FACE_CLOCKWISE,
        plugins::gpu::FrontFace::CounterClockwise => VK_FRONT_FACE_COUNTER_CLOCKWISE,
    }
}

fn convert_compare_op(op: plugins::gpu::CompareOp) -> VkCompareOp {
    match op {
        plugins::gpu::CompareOp::Never => VK_COMPARE_OP_NEVER,
        plugins::gpu::CompareOp::Less => VK_COMPARE_OP_LESS,
        plugins::gpu::CompareOp::Equal => VK_COMPARE_OP_EQUAL,
        plugins::gpu::CompareOp::LessOrEqual => VK_COMPARE_OP_LESS_OR_EQUAL,
        plugins::gpu::CompareOp::Greater => VK_COMPARE_OP_GREATER,
        plugins::gpu::CompareOp::NotEqual => VK_COMPARE_OP_NOT_EQUAL,
        plugins::gpu::CompareOp::GreaterOrEqual => VK_COMPARE_OP_GREATER_OR_EQUAL,
        plugins::gpu::CompareOp::Always => VK_COMPARE_OP_ALWAYS,
    }
}

fn convert_blend_factor(factor: plugins::gpu::BlendFactor) -> VkBlendFactor {
    match factor {
        plugins::gpu::BlendFactor::Zero => VK_BLEND_FACTOR_ZERO,
        plugins::gpu::BlendFactor::One => VK_BLEND_FACTOR_ONE,
        plugins::gpu::BlendFactor::SrcColor => VK_BLEND_FACTOR_SRC_COLOR,
        plugins::gpu::BlendFactor::OneMinusSrcColor => VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
        plugins::gpu::BlendFactor::DstColor => VK_BLEND_FACTOR_DST_COLOR,
        plugins::gpu::BlendFactor::OneMinusDstColor => VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
        plugins::gpu::BlendFactor::SrcAlpha => VK_BLEND_FACTOR_SRC_ALPHA,
        plugins::gpu::BlendFactor::OneMinusSrcAlpha => VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        plugins::gpu::BlendFactor::DstAlpha => VK_BLEND_FACTOR_DST_ALPHA,
        plugins::gpu::BlendFactor::OneMinusDstAlpha => VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
        plugins::gpu::BlendFactor::ConstantColor => VK_BLEND_FACTOR_CONSTANT_COLOR,
        plugins::gpu::BlendFactor::OneMinusConstantColor => VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
        plugins::gpu::BlendFactor::ConstantAlpha => VK_BLEND_FACTOR_CONSTANT_ALPHA,
        plugins::gpu::BlendFactor::OneMinusConstantAlpha => VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
        plugins::gpu::BlendFactor::SrcAlphaSaturate => VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
    }
}

fn convert_blend_op(op: plugins::gpu::BlendOp) -> VkBlendOp {
    match op {
        plugins::gpu::BlendOp::Add => VK_BLEND_OP_ADD,
        plugins::gpu::BlendOp::Subtract => VK_BLEND_OP_SUBTRACT,
        plugins::gpu::BlendOp::ReverseSubtract => VK_BLEND_OP_REVERSE_SUBTRACT,
        plugins::gpu::BlendOp::Min => VK_BLEND_OP_MIN,
        plugins::gpu::BlendOp::Max => VK_BLEND_OP_MAX,
    }
}

fn convert_blend_state(state: plugins::gpu::BlendState) -> ::gpu::BlendState {
    ::gpu::BlendState {
        src_color_blend_factor: convert_blend_factor(state.src_color),
        dst_color_blend_factor: convert_blend_factor(state.dst_color),
        color_blend_op: convert_blend_op(state.color_op),
        src_alpha_blend_factor: convert_blend_factor(state.src_alpha),
        dst_alpha_blend_factor: convert_blend_factor(state.dst_alpha),
        alpha_blend_op: convert_blend_op(state.alpha_op),
    }
}

fn convert_color_target(target: &plugins::gpu::ColorTarget) -> ::gpu::ColorTargetState {
    let mut color_write_mask = 0;
    if target.write_mask.contains(plugins::gpu::ColorComponents::RED) {
        color_write_mask |= VK_COLOR_COMPONENT_R_BIT;
    }
    if target.write_mask.contains(plugins::gpu::ColorComponents::GREEN) {
        color_write_mask |= VK_COLOR_COMPONENT_G_BIT;
    }
    if target.write_mask.contains(plugins::gpu::ColorComponents::BLUE) {
        color_write_mask |= VK_COLOR_COMPONENT_B_BIT;
    }
    if target.write_mask.contains(plugins::gpu::ColorComponents::ALPHA) {
        color_write_mask |= VK_COLOR_COMPONENT_A_BIT;
    }
    ::gpu::ColorTargetState { format: target.format, blend: target.blend.map(convert_blend_state), color_write_mask }
}

fn shader_entry_point(shader: &plugins::gpu::Shader) -> ::gpu::ShaderEntryPoint<'_> {
    ::gpu::ShaderEntryPoint::new(&shader.spirv, &shader.entry_point)
}

fn validate_vertex_range(
    layout: Option<(u32, bool, bool)>,
    buffer: Option<&::gpu::BufferUntyped>,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) -> wasmtime::Result<()> {
    let (Some((stride, per_instance, requires_buffer)), Some(buffer)) = (layout, buffer) else {
        return Ok(());
    };
    if !requires_buffer {
        return Ok(());
    }
    let (first, count) = if per_instance { (first_instance, instance_count) } else { (first_vertex, vertex_count) };
    let end = (first as u64)
        .checked_add(count as u64)
        .and_then(|end| end.checked_mul(stride as u64))
        .ok_or_else(|| wasmtime::Error::msg("vertex buffer range overflow"))?;
    if end > buffer.byte_size() {
        return Err(wasmtime::Error::msg("vertex buffer range is out of bounds"));
    }
    Ok(())
}

fn create_graphics_pipeline(
    shaders: &plugins::gpu::PreRasterizationShaders,
    fragment: &plugins::gpu::Shader,
    state: &plugins::gpu::RenderStateDesc,
) -> wasmtime::Result<::gpu::GraphicsPipeline> {
    if !matches!(state.samples, 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64) {
        return Err(wasmtime::Error::msg("unsupported graphics pipeline sample count"));
    }
    let (pre_rasterization_shaders, vertex_input) = match shaders {
        plugins::gpu::PreRasterizationShaders::Vertex(shader) => (
            ::gpu::PreRasterizationShaders::PrimitiveShading { vertex: shader_entry_point(shader) },
            state.vertex_input.as_ref(),
        ),
        plugins::gpu::PreRasterizationShaders::Mesh(mesh) => {
            if state.vertex_input.is_some() {
                return Err(wasmtime::Error::msg("mesh pipelines cannot have vertex input"));
            }
            (
                ::gpu::PreRasterizationShaders::MeshShading {
                    task: mesh.task.as_ref().map(shader_entry_point),
                    mesh: shader_entry_point(&mesh.mesh),
                },
                None,
            )
        }
    };
    if vertex_input.is_some_and(|input| input.stride == 0 && !input.attributes.is_empty()) {
        return Err(wasmtime::Error::msg("vertex input with attributes must have a nonzero stride"));
    }

    let vertex_buffers = vertex_input
        .map(|input| {
            vec![::gpu::VertexBufferLayoutDescription {
                binding: 0,
                stride: input.stride,
                input_rate: if input.per_instance {
                    VK_VERTEX_INPUT_RATE_INSTANCE
                } else {
                    VK_VERTEX_INPUT_RATE_VERTEX
                },
            }]
        })
        .unwrap_or_default();
    let vertex_attributes: Vec<_> = vertex_input
        .map(|input| {
            input
                .attributes
                .iter()
                .map(|attribute| ::gpu::VertexInputAttributeDescription {
                    location: attribute.location,
                    binding: 0,
                    format: attribute.format,
                    offset: attribute.offset,
                })
                .collect()
        })
        .unwrap_or_default();
    let vertex_input = ::gpu::VertexInputState { buffers: &vertex_buffers, attributes: &vertex_attributes };
    let color_targets: Vec<_> = state.color_targets.iter().map(convert_color_target).collect();
    let blend_constants = state.blend_constants;

    Ok(::gpu::GraphicsPipeline::from_create_info(::gpu::GraphicsPipelineCreateInfo {
        push_constants_size: state.push_constants_size as usize,
        vertex_input,
        pre_rasterization_shaders,
        rasterization: ::gpu::RasterizationState {
            cull_mode: convert_cull_mode(state.cull),
            front_face: convert_front_face(state.front_face),
            depth_clamp_enable: state.depth_clamp,
            ..Default::default()
        },
        depth_stencil: ::gpu::DepthStencilState {
            format: state.depth_format.unwrap_or(VK_FORMAT_UNDEFINED),
            depth_test_enable: state.depth_test,
            depth_write_enable: state.depth_write,
            depth_compare_op: convert_compare_op(state.depth_compare),
            ..Default::default()
        },
        fragment: ::gpu::FragmentState {
            shader: shader_entry_point(fragment),
            multisample: ::gpu::MultisampleState { count: state.samples, ..Default::default() },
            color_targets: &color_targets,
            blend_constants: [blend_constants.0, blend_constants.1, blend_constants.2, blend_constants.3],
        },
    })?)
}

/// GPU plugin interface.
pub struct ComputePipelineResource {
    pipeline: Option<::gpu::ComputePipeline>,
}

pub struct GraphicsPipelineResource {
    pipeline: Option<::gpu::GraphicsPipeline>,
    color_formats: Vec<::gpu::Format>,
    depth_format: Option<::gpu::Format>,
    samples: u32,
    push_constants_size: usize,
    uses_mesh_shaders: bool,
    vertex_input: Option<(u32, bool, bool)>,
}

pub struct Gpu {
    resources: ResourceTable,
    rendering: Option<::gpu::DetachedRenderEncoder>,
    rendering_formats: Option<(Vec<::gpu::Format>, Option<::gpu::Format>, u32)>,
    render_push_constants_size: Option<usize>,
    render_pipeline_uses_mesh_shaders: Option<bool>,
    render_vertex_input: Option<(u32, bool, bool)>,
    compute_pipeline_bound: bool,
}

impl Gpu {
    pub fn new() -> Self {
        Self {
            resources: ResourceTable::new(),
            rendering: None,
            rendering_formats: None,
            render_push_constants_size: None,
            render_pipeline_uses_mesh_shaders: None,
            render_vertex_input: None,
            compute_pipeline_bound: false,
        }
    }

    fn ensure_outside_rendering(&self) -> wasmtime::Result<()> {
        if self.rendering.is_some() {
            Err(wasmtime::Error::msg("GPU commands are not allowed between begin-rendering and end-rendering"))
        } else {
            Ok(())
        }
    }

    fn active_rendering(&mut self) -> wasmtime::Result<&mut ::gpu::DetachedRenderEncoder> {
        self.rendering.as_mut().ok_or_else(|| wasmtime::Error::msg("rendering has not begun"))
    }

    fn validate_render_push_data(&self, data: &[u8], mesh_shaders: bool) -> wasmtime::Result<()> {
        if self.rendering.is_none() {
            return Err(wasmtime::Error::msg("rendering has not begun"));
        }
        if self.render_pipeline_uses_mesh_shaders != Some(mesh_shaders) {
            return Err(wasmtime::Error::msg("the bound graphics pipeline is incompatible with this draw call"));
        }
        let push_constants_size = self
            .render_push_constants_size
            .ok_or_else(|| wasmtime::Error::msg("a graphics pipeline must be bound before drawing"))?;
        if data.len() > push_constants_size {
            return Err(wasmtime::Error::msg("draw push data exceeds the pipeline's push constants size"));
        }
        Ok(())
    }

    fn validate_vertex_buffer(&self, has_vertex_buffer: bool) -> wasmtime::Result<()> {
        if self.render_vertex_input.is_some_and(|(_, _, requires_buffer)| requires_buffer && !has_vertex_buffer) {
            return Err(wasmtime::Error::msg("the bound pipeline requires a vertex buffer"));
        }
        Ok(())
    }
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

impl plugins::gpu::HostBuffer for Gpu {
    fn new(&mut self, size: u64, usage: plugins::gpu::BufferUsage) -> wasmtime::Result<Resource<::gpu::BufferUntyped>> {
        let len = usize::try_from(size).map_err(|_| wasmtime::Error::msg("buffer size does not fit in this host"))?;
        let buffer = ::gpu::Buffer::<u8>::new(::gpu::BufferCreateInfo {
            len,
            usage: convert_buffer_usage(usage),
            memory_location: ::gpu::MemoryLocation::GpuOnly,
        });
        Ok(self.resources.push(buffer)?)
    }

    fn device_address(&mut self, self_: Resource<::gpu::BufferUntyped>) -> wasmtime::Result<u64> {
        Ok(self.resources.get(&self_)?.device_address())
    }

    fn drop(&mut self, rep: Resource<::gpu::BufferUntyped>) -> wasmtime::Result<()> {
        self.resources.delete(rep)?;
        Ok(())
    }
}

impl plugins::gpu::HostImage for Gpu {
    fn new(&mut self, info: plugins::gpu::ImageInfo) -> wasmtime::Result<Resource<::gpu::Image>> {
        if info.size.width == 0
            || info.size.height == 0
            || info.size.depth == 0
            || info.mip_levels == 0
            || info.array_layers == 0
            || info.format == VK_FORMAT_UNDEFINED
        {
            return Err(wasmtime::Error::msg("image dimensions, counts, and format must be valid"));
        }
        let max_dimension = info.size.width.max(info.size.height).max(info.size.depth);
        let max_mip_levels = u32::BITS - max_dimension.leading_zeros();
        if info.mip_levels > max_mip_levels {
            return Err(wasmtime::Error::msg("image mip level count exceeds its dimensions"));
        }
        if !matches!(info.samples, 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(wasmtime::Error::msg("unsupported image sample count"));
        }
        if convert_image_usage(info.usage).is_empty() {
            return Err(wasmtime::Error::msg("images must have at least one usage"));
        }
        let image_type = convert_image_type(info.type_);
        match image_type {
            ::gpu::ImageType::Image1D if info.size.height != 1 || info.size.depth != 1 => {
                return Err(wasmtime::Error::msg("1D images must have height and depth equal to one"));
            }
            ::gpu::ImageType::Image2D if info.size.depth != 1 => {
                return Err(wasmtime::Error::msg("2D images must have depth equal to one"));
            }
            ::gpu::ImageType::Image3D if info.array_layers != 1 => {
                return Err(wasmtime::Error::msg("3D images cannot have array layers"));
            }
            _ => {}
        }
        if info.samples > 1 && (image_type != ::gpu::ImageType::Image2D || info.mip_levels != 1) {
            return Err(wasmtime::Error::msg("multisampled images must be 2D and have one mip level"));
        }
        let image = ::gpu::Image::new(::gpu::ImageCreateInfo {
            memory_location: ::gpu::MemoryLocation::GpuOnly,
            type_: image_type,
            usage: convert_image_usage(info.usage),
            format: info.format,
            width: info.size.width,
            height: info.size.height,
            depth: info.size.depth,
            mip_levels: info.mip_levels,
            array_layers: info.array_layers,
            samples: info.samples,
        });
        Ok(self.resources.push(image)?)
    }

    fn texture_handle(&mut self, self_: Resource<::gpu::Image>) -> wasmtime::Result<u32> {
        let image = self.resources.get(&self_)?;
        if !image.usage().contains(::gpu::ImageUsage::SAMPLED) {
            return Err(wasmtime::Error::msg("image was not created for sampled use"));
        }
        Ok(image.texture_handle().to_usize() as u32)
    }

    fn storage_handle(&mut self, self_: Resource<::gpu::Image>) -> wasmtime::Result<u32> {
        let image = self.resources.get(&self_)?;
        if !image.usage().contains(::gpu::ImageUsage::STORAGE) {
            return Err(wasmtime::Error::msg("image was not created for storage use"));
        }
        Ok(image.storage_handle().to_usize() as u32)
    }

    fn drop(&mut self, rep: Resource<::gpu::Image>) -> wasmtime::Result<()> {
        self.resources.delete(rep)?;
        Ok(())
    }
}

impl plugins::gpu::HostComputePipeline for Gpu {
    fn new(&mut self) -> wasmtime::Result<Resource<ComputePipelineResource>> {
        Ok(self.resources.push(ComputePipelineResource { pipeline: None })?)
    }

    fn drop(&mut self, rep: Resource<ComputePipelineResource>) -> wasmtime::Result<()> {
        self.resources.delete(rep)?;
        Ok(())
    }
}

impl plugins::gpu::HostGraphicsPipeline for Gpu {
    fn new(&mut self) -> wasmtime::Result<Resource<GraphicsPipelineResource>> {
        Ok(self.resources.push(GraphicsPipelineResource {
            pipeline: None,
            color_formats: Vec::new(),
            depth_format: None,
            samples: 1,
            push_constants_size: 0,
            uses_mesh_shaders: false,
            vertex_input: None,
        })?)
    }

    fn drop(&mut self, rep: Resource<GraphicsPipelineResource>) -> wasmtime::Result<()> {
        self.resources.delete(rep)?;
        Ok(())
    }
}

impl plugins::gpu::Host for Gpu {
    fn create_compute_pipeline(
        &mut self,
        compute_shader: plugins::gpu::Shader,
    ) -> wasmtime::Result<Resource<ComputePipelineResource>> {
        let pipeline = ::gpu::create_compute_pipeline(shader_entry_point(&compute_shader))?;
        Ok(self.resources.push(ComputePipelineResource { pipeline: Some(pipeline) })?)
    }

    fn create_graphics_pipeline(
        &mut self,
        vertex_shader: plugins::gpu::Shader,
        fragment_shader: plugins::gpu::Shader,
        state: plugins::gpu::RenderStateDesc,
    ) -> wasmtime::Result<Resource<GraphicsPipelineResource>> {
        let shaders = plugins::gpu::PreRasterizationShaders::Vertex(vertex_shader);
        let pipeline = create_graphics_pipeline(&shaders, &fragment_shader, &state)?;
        let vertex_input =
            state.vertex_input.as_ref().map(|input| (input.stride, input.per_instance, !input.attributes.is_empty()));
        Ok(self.resources.push(GraphicsPipelineResource {
            pipeline: Some(pipeline),
            color_formats: state.color_targets.iter().map(|target| target.format).collect(),
            depth_format: state.depth_format,
            samples: state.samples.max(1),
            push_constants_size: state.push_constants_size as usize,
            uses_mesh_shaders: false,
            vertex_input,
        })?)
    }

    fn create_graphics_mesh_pipeline(
        &mut self,
        task_shader: Option<plugins::gpu::Shader>,
        mesh_shader: plugins::gpu::Shader,
        fragment_shader: plugins::gpu::Shader,
        state: plugins::gpu::RenderStateDesc,
    ) -> wasmtime::Result<Resource<GraphicsPipelineResource>> {
        let shaders = plugins::gpu::PreRasterizationShaders::Mesh(plugins::gpu::MeshShaders {
            task: task_shader,
            mesh: mesh_shader,
        });
        let pipeline = create_graphics_pipeline(&shaders, &fragment_shader, &state)?;
        Ok(self.resources.push(GraphicsPipelineResource {
            pipeline: Some(pipeline),
            color_formats: state.color_targets.iter().map(|target| target.format).collect(),
            depth_format: state.depth_format,
            samples: state.samples.max(1),
            push_constants_size: state.push_constants_size as usize,
            uses_mesh_shaders: true,
            vertex_input: None,
        })?)
    }

    fn register_sampler(&mut self, info: plugins::gpu::SamplerInfo) -> wasmtime::Result<u32> {
        if !info.min_lod.is_finite() || !info.max_lod.is_finite() || info.min_lod > info.max_lod {
            return Err(wasmtime::Error::msg("sampler LOD bounds must be finite and ordered"));
        }
        let sampler = ::gpu::register_sampler(&::gpu::SamplerParams {
            mag_filter: convert_filter(info.mag_filter),
            min_filter: convert_filter(info.min_filter),
            mipmap_mode: match info.mipmap_filter {
                plugins::gpu::Filter::Nearest => VK_SAMPLER_MIPMAP_MODE_NEAREST,
                plugins::gpu::Filter::Linear => VK_SAMPLER_MIPMAP_MODE_LINEAR,
            },
            address_mode_u: convert_address_mode(info.address_u),
            address_mode_v: convert_address_mode(info.address_v),
            address_mode_w: convert_address_mode(info.address_w),
            min_lod: info.min_lod,
            max_lod: info.max_lod,
            ..Default::default()
        });
        Ok(sampler.to_usize() as u32)
    }

    fn barrier(&mut self, flags: plugins::gpu::BarrierFlags) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        ::gpu::barrier(convert_barrier_flags(flags));
        Ok(())
    }

    fn update_buffer(
        &mut self,
        buffer: Resource<::gpu::BufferUntyped>,
        offset: u64,
        data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        if data.is_empty() || data.len() > 65_536 || offset % 4 != 0 || data.len() % 4 != 0 {
            return Err(wasmtime::Error::msg(
                "buffer updates must be nonempty, 4-byte aligned, and at most 65536 bytes",
            ));
        }
        let buffer = self.resources.get(&buffer)?;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| wasmtime::Error::msg("buffer update range overflow"))?;
        if end > buffer.byte_size() {
            return Err(wasmtime::Error::msg("buffer update is out of bounds"));
        }
        let offset =
            usize::try_from(offset).map_err(|_| wasmtime::Error::msg("buffer offset does not fit in this host"))?;
        ::gpu::update_buffer(buffer, offset, &data);
        Ok(())
    }

    fn copy_buffer(
        &mut self,
        source: Resource<::gpu::BufferUntyped>,
        source_offset: u64,
        destination: Resource<::gpu::BufferUntyped>,
        destination_offset: u64,
        size: u64,
    ) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        let source = self.resources.get(&source)?;
        let destination = self.resources.get(&destination)?;
        if size == 0 || source_offset % 4 != 0 || destination_offset % 4 != 0 || size % 4 != 0 {
            return Err(wasmtime::Error::msg("buffer copy ranges must be nonempty and 4-byte aligned"));
        }
        let source_end =
            source_offset.checked_add(size).ok_or_else(|| wasmtime::Error::msg("source buffer range overflow"))?;
        let destination_end = destination_offset
            .checked_add(size)
            .ok_or_else(|| wasmtime::Error::msg("destination buffer range overflow"))?;
        if source_end > source.byte_size() || destination_end > destination.byte_size() {
            return Err(wasmtime::Error::msg("buffer copy is out of bounds"));
        }
        ::gpu::copy_buffer(source, source_offset, destination, destination_offset, size);
        Ok(())
    }

    fn upload_image(
        &mut self,
        image: Resource<::gpu::Image>,
        mip_level: u32,
        aspect: plugins::gpu::ImageAspect,
        origin: plugins::gpu::Offset3d,
        size: plugins::gpu::Size3d,
        data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        let image = self.resources.get(&image)?;
        if image.samples() > 1 {
            return Err(wasmtime::Error::msg("multisampled images cannot be uploaded from a buffer"));
        }
        if origin.x < 0 || origin.y < 0 || origin.z < 0 || size.width == 0 || size.height == 0 || size.depth == 0 {
            return Err(wasmtime::Error::msg("image upload origin and extent are invalid"));
        }
        if mip_level >= image.mip_levels() || mip_level >= 32 {
            return Err(wasmtime::Error::msg("image mip level is out of range"));
        }
        let image_size = image.size();
        let mip_size = ::gpu::Size3D {
            width: (image_size.width >> mip_level).max(1),
            height: (image_size.height >> mip_level).max(1),
            depth: (image_size.depth >> mip_level).max(1),
        };
        let end_x = (origin.x as u32).checked_add(size.width);
        let end_y = (origin.y as u32).checked_add(size.height);
        let end_z = (origin.z as u32).checked_add(size.depth);
        if end_x.is_none_or(|end| end > mip_size.width)
            || end_y.is_none_or(|end| end > mip_size.height)
            || end_z.is_none_or(|end| end > mip_size.depth)
        {
            return Err(wasmtime::Error::msg("image upload is out of bounds"));
        }
        let aspect = convert_image_aspect(aspect);
        let format_aspects = ::gpu::aspects_for_format(image.format());
        let texel_bytes = match aspect {
            ::gpu::ImageAspect::All if format_aspects == VK_IMAGE_ASPECT_COLOR_BIT => {
                ::gpu::try_format_pixel_byte_size(image.format())
            }
            ::gpu::ImageAspect::Depth if format_aspects & VK_IMAGE_ASPECT_DEPTH_BIT != 0 => match image.format() {
                VK_FORMAT_D16_UNORM_S8_UINT => Some(2),
                VK_FORMAT_D32_SFLOAT_S8_UINT => Some(4),
                _ => ::gpu::try_format_pixel_byte_size(image.format()),
            },
            ::gpu::ImageAspect::Stencil if format_aspects & VK_IMAGE_ASPECT_STENCIL_BIT != 0 => Some(1),
            _ => None,
        }
        .ok_or_else(|| wasmtime::Error::msg("image upload aspect or format is unsupported"))?;
        let expected_data_size = (size.width as u64)
            .checked_mul(size.height as u64)
            .and_then(|bytes| bytes.checked_mul(size.depth as u64))
            .and_then(|pixels| pixels.checked_mul(texel_bytes as u64))
            .ok_or_else(|| wasmtime::Error::msg("image upload data size overflow"))?;
        if data.len() as u64 != expected_data_size {
            return Err(wasmtime::Error::msg("image upload data length does not match the extent and format"));
        }
        ::gpu::upload_image_data(
            ::gpu::ImageCopyView {
                image,
                mip_level,
                origin: ::gpu::Offset3D { x: origin.x, y: origin.y, z: origin.z },
                aspect,
            },
            ::gpu::Size3D { width: size.width, height: size.height, depth: size.depth },
            &data,
        );
        Ok(())
    }

    fn dispatch(
        &mut self,
        group_size_x: u32,
        group_size_y: u32,
        group_size_z: u32,
        push_data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        if !self.compute_pipeline_bound {
            return Err(wasmtime::Error::msg("a compute pipeline must be bound before dispatch"));
        }
        ::gpu::with_cmdbuf(|command_buffer| {
            command_buffer.dispatch(
                group_size_x,
                group_size_y,
                group_size_z,
                ::gpu::PushDataSource::<u8>::Slice(&push_data),
            );
        });
        Ok(())
    }

    fn begin_rendering(
        &mut self,
        colors: Vec<plugins::gpu::ColorAttachment>,
        depth_stencil: Option<plugins::gpu::DepthStencilAttachment>,
    ) -> wasmtime::Result<()> {
        if self.rendering.is_some() {
            return Err(wasmtime::Error::msg("rendering calls cannot be nested"));
        }
        if colors.is_empty() && depth_stencil.is_none() {
            return Err(wasmtime::Error::msg("rendering requires at least one attachment"));
        }

        let color_attachments: Vec<_> = colors
            .iter()
            .map(|attachment| {
                Ok(::gpu::ColorAttachment {
                    image: self.resources.get(&attachment.image)?,
                    clear: attachment.clear.map(|clear| [clear.0, clear.1, clear.2, clear.3]),
                })
            })
            .collect::<wasmtime::Result<_>>()?;
        let depth_stencil_attachment = depth_stencil
            .as_ref()
            .map(|attachment| -> wasmtime::Result<_> {
                Ok(::gpu::DepthStencilAttachment {
                    image: self.resources.get(&attachment.image)?,
                    depth_clear: attachment.depth_clear,
                    stencil_clear: attachment.stencil_clear,
                })
            })
            .transpose()?;

        let expected_size = color_attachments
            .first()
            .map(|attachment| attachment.image.size())
            .or_else(|| depth_stencil_attachment.as_ref().map(|attachment| attachment.image.size()))
            .expect("validated that an attachment exists");
        for attachment in &color_attachments {
            if attachment.image.image_type() != ::gpu::ImageType::Image2D
                || !attachment.image.usage().contains(::gpu::ImageUsage::COLOR_ATTACHMENT)
                || attachment.image.size().width != expected_size.width
                || attachment.image.size().height != expected_size.height
                || attachment.image.size().depth != 1
            {
                return Err(wasmtime::Error::msg("rendering attachments must be 2D images with matching sizes"));
            }
        }
        if let Some(attachment) = &depth_stencil_attachment {
            if attachment.image.image_type() != ::gpu::ImageType::Image2D
                || !attachment.image.usage().contains(::gpu::ImageUsage::DEPTH_STENCIL_ATTACHMENT)
                || attachment.image.size().width != expected_size.width
                || attachment.image.size().height != expected_size.height
                || attachment.image.size().depth != 1
            {
                return Err(wasmtime::Error::msg("rendering attachments must be 2D images with matching sizes"));
            }
        }
        let expected_samples = color_attachments
            .first()
            .map(|attachment| attachment.image.samples().max(1))
            .or_else(|| depth_stencil_attachment.as_ref().map(|attachment| attachment.image.samples().max(1)))
            .expect("validated that an attachment exists");
        if color_attachments.iter().any(|attachment| attachment.image.samples().max(1) != expected_samples)
            || depth_stencil_attachment
                .as_ref()
                .is_some_and(|attachment| attachment.image.samples().max(1) != expected_samples)
        {
            return Err(wasmtime::Error::msg("rendering attachments must have the same sample count"));
        }

        let rendering_formats = (
            color_attachments.iter().map(|attachment| attachment.image.format()).collect(),
            depth_stencil_attachment.as_ref().map(|attachment| attachment.image.format()),
            expected_samples,
        );
        let encoder = ::gpu::with_cmdbuf(|command_buffer| {
            let encoder = command_buffer.begin_rendering(&color_attachments, depth_stencil_attachment);
            // SAFETY: the host must keep the default command buffer alive until end_rendering;
            // the WIT interface pairs begin_rendering and end_rendering before submission.
            unsafe { encoder.detach() }
        });
        self.rendering = Some(encoder);
        self.rendering_formats = Some(rendering_formats);
        self.render_push_constants_size = None;
        self.render_pipeline_uses_mesh_shaders = None;
        self.render_vertex_input = None;
        Ok(())
    }

    fn end_rendering(&mut self) -> wasmtime::Result<()> {
        if self.rendering.take().is_none() {
            return Err(wasmtime::Error::msg("rendering has not begun"));
        }
        self.rendering_formats = None;
        self.render_push_constants_size = None;
        self.render_pipeline_uses_mesh_shaders = None;
        self.render_vertex_input = None;
        Ok(())
    }

    fn bind_graphics_pipeline(&mut self, pipeline: Resource<GraphicsPipelineResource>) -> wasmtime::Result<()> {
        let Some((color_formats, depth_format, samples)) = self.rendering_formats.as_ref() else {
            return Err(wasmtime::Error::msg("rendering has not begun"));
        };
        let resource = self.resources.get(&pipeline)?;
        let gpu_pipeline = resource
            .pipeline
            .as_ref()
            .ok_or_else(|| wasmtime::Error::msg("graphics pipeline resource has not been initialized"))?;
        if resource.color_formats.iter().copied().ne(color_formats.iter().copied())
            || resource.depth_format != *depth_format
            || resource.samples != *samples
        {
            return Err(wasmtime::Error::msg("graphics pipeline formats or sample count do not match attachments"));
        }
        let (resources, rendering) = (&self.resources, &mut self.rendering);
        let gpu_pipeline = resources.get(&pipeline)?.pipeline.as_ref().expect("pipeline was checked above");
        rendering
            .as_mut()
            .ok_or_else(|| wasmtime::Error::msg("rendering has not begun"))?
            .bind_graphics_pipeline(gpu_pipeline);
        self.render_push_constants_size = Some(resource.push_constants_size);
        self.render_pipeline_uses_mesh_shaders = Some(resource.uses_mesh_shaders);
        self.render_vertex_input = resource.vertex_input;
        Ok(())
    }

    fn bind_compute_pipeline(&mut self, pipeline: Resource<ComputePipelineResource>) -> wasmtime::Result<()> {
        self.ensure_outside_rendering()?;
        let resource = self.resources.get(&pipeline)?;
        let gpu_pipeline = resource
            .pipeline
            .as_ref()
            .ok_or_else(|| wasmtime::Error::msg("compute pipeline resource has not been initialized"))?;
        ::gpu::with_cmdbuf(|command_buffer| command_buffer.bind_compute_pipeline(gpu_pipeline));
        self.compute_pipeline_bound = true;
        Ok(())
    }

    fn set_viewport(&mut self, viewport: plugins::gpu::Viewport) -> wasmtime::Result<()> {
        self.active_rendering()?.set_viewport(
            viewport.x,
            viewport.y,
            viewport.width,
            viewport.height,
            viewport.min_depth,
            viewport.max_depth,
        );
        Ok(())
    }

    fn set_scissor(&mut self, scissor: plugins::gpu::Rect) -> wasmtime::Result<()> {
        self.active_rendering()?.set_scissor(scissor.x, scissor.y, scissor.width, scissor.height);
        Ok(())
    }

    fn draw(
        &mut self,
        topology: plugins::gpu::Topology,
        vertex_buffer: Option<Resource<::gpu::BufferUntyped>>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        push_data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.validate_render_push_data(&push_data, false)?;
        if topology == plugins::gpu::Topology::PatchList {
            return Err(wasmtime::Error::msg("patch-list topology is unsupported without tessellation shaders"));
        }
        self.validate_vertex_buffer(vertex_buffer.is_some())?;
        let resources = &self.resources;
        let rendering = &mut self.rendering;
        let vertex_buffer = vertex_buffer.map(|buffer| resources.get(&buffer)).transpose()?;
        validate_vertex_range(
            self.render_vertex_input,
            vertex_buffer,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )?;
        rendering.as_mut().ok_or_else(|| wasmtime::Error::msg("rendering has not begun"))?.draw(
            convert_topology(topology),
            vertex_buffer,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
            &push_data,
        );
        Ok(())
    }

    fn draw_indexed(
        &mut self,
        topology: plugins::gpu::Topology,
        index_buffer: Resource<::gpu::BufferUntyped>,
        vertex_buffer: Option<Resource<::gpu::BufferUntyped>>,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
        push_data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.validate_render_push_data(&push_data, false)?;
        if topology == plugins::gpu::Topology::PatchList {
            return Err(wasmtime::Error::msg("patch-list topology is unsupported without tessellation shaders"));
        }
        self.validate_vertex_buffer(vertex_buffer.is_some())?;
        let resources = &self.resources;
        let rendering = &mut self.rendering;
        let index_buffer = resources.get(&index_buffer)?;
        if index_buffer.byte_size() % size_of::<u32>() as u64 != 0 {
            return Err(wasmtime::Error::msg("index buffers must contain u32 elements"));
        }
        let index_end = (first_index as u64)
            .checked_add(index_count as u64)
            .and_then(|end| end.checked_mul(size_of::<u32>() as u64))
            .ok_or_else(|| wasmtime::Error::msg("index buffer range overflow"))?;
        if index_end > index_buffer.byte_size() {
            return Err(wasmtime::Error::msg("index buffer range is out of bounds"));
        }
        let vertex_buffer = vertex_buffer.map(|buffer| resources.get(&buffer)).transpose()?;
        rendering.as_mut().ok_or_else(|| wasmtime::Error::msg("rendering has not begun"))?.draw_indexed(
            convert_topology(topology),
            index_buffer,
            vertex_buffer,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
            &push_data,
        );
        Ok(())
    }

    fn draw_mesh_tasks(
        &mut self,
        group_size_x: u32,
        group_size_y: u32,
        group_size_z: u32,
        push_data: Vec<u8>,
    ) -> wasmtime::Result<()> {
        self.validate_render_push_data(&push_data, true)?;
        self.active_rendering()?.draw_mesh_tasks(group_size_x, group_size_y, group_size_z, &push_data);
        Ok(())
    }
}
