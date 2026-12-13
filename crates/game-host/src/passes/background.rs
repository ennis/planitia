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
