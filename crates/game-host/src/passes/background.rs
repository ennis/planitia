//! Displays a gradient background in the main color buffer.
use crate::passes::{MAIN_COLOR, TIME};
use crate::{register_pass_function, resource_names};
use crate::render::RenderCtx;
use color::Srgba8;
use gpu::PrimitiveTopology::TriangleList;
use gpu::root_params;
use gpu::vulkan::VK_FORMAT_R8G8B8A8_UNORM;

#[gpu::shader_module("shaders/background.slang#1")]
mod background_shader {}

resource_names! {
    pub const BOTTOM_COLOR: srgba8;
    pub const TOP_COLOR: srgba8;
}

fn render_background(ctx: &mut RenderCtx) -> anyhow::Result<()> {
    ctx.declare_render_target(MAIN_COLOR, VK_FORMAT_R8G8B8A8_UNORM)?;
    ctx.set(TOP_COLOR, Srgba8::new(0x64, 0x7A, 0xEE, 0xFF));
    ctx.set(BOTTOM_COLOR, Srgba8::new(0x19, 0x19, 0x70, 0xFF));

    gpu::render(&[gpu::ColorAttachment { image: &ctx[MAIN_COLOR], clear: None }], None, |encoder| {
        encoder.bind_graphics_pipeline(&*background_shader::background);
        encoder.draw(
            TriangleList,
            None,
            0..6,
            0..1,
            root_params! {
                time: f32 = ctx[TIME],
                bottom_color: Srgba8 = ctx[BOTTOM_COLOR],
                top_color: Srgba8 = ctx[TOP_COLOR]
            },
        );
    });
    Ok(())
}

register_pass_function!(render_background, priority = 0);


// Allow communication between experiments: using identifiers is nice because it decouples each experiment.
// (there's no need to retrieve and store a reference to the resource).
//
// Avoid at all costs: a "render graph" mechanism where it's necessary to plug things explicitly from one
// pass to the other. Especially if you need to pass runtime handles around (instead of constant identifiers).
// It's (marginally) interesting from an optimization point of view, but for experiments this is
// pure unnecessary plumbing: to add a render pass, it's necessary to also modify the thing that coordinates the passes, where it could be automatic.
//
// => Goal: reduce "plumbing" code to the minimum
// => Goal: when adding a feature, you shouldn't need to modify any other part of the code (e.g. add a pass and it automatically shows up in the application, ready for use)
//
// => Goal: GUI and interaction with the system, such as picking a file, loading a texture from a file, or saving parameters to a config file, should be
//          fully automatic and transparent from the experiment implementation.
//
// => Goal: if a custom interaction with the viewport or custom GUI are necessary, don't implement it in the experiment plugin; rather, implement it in another plugin
//          so that it can be reused between different experiments.
//
// => Goal: experiments should have full control over the commands sent to the GPU
//          this is their "raison d'être"
//    -> no automatic uniform binding, etc. This is opaque, inefficient, and cumbersome to implement anyway
//
// => Guideline: avoid proc-macros
//     They have poor autocompletion. For instance, there's no autocompletion for attributes introduced by a custom derive macro.
