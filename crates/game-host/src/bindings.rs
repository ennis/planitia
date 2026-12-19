#![allow(missing_docs)]

mod gpu;
pub use gpu::Gpu;

wasmtime::component::bindgen!({
    path: "plugins.wit",
    with: {
        "planitia:plugins/gpu.buffer": ::gpu::BufferUntyped,
        "planitia:plugins/gpu.image": ::gpu::Image,
        "planitia:plugins/gpu.compute-pipeline": gpu::ComputePipelineResource,
        "planitia:plugins/gpu.graphics-pipeline": gpu::GraphicsPipelineResource,
    },
    imports: { default: trappable },
});
