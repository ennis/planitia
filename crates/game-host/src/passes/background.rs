//! Displays a gradient background in the main color buffer.
use crate::passes::{TIME, MAIN_COLOR};
use crate::register_pass;
use crate::render::{RenderCtx, RenderPass};
use color::Srgba8;
use gpu::PrimitiveTopology::TriangleList;
use gpu::root_params;
use gpu::vulkan::VK_FORMAT_R8G8B8A8_UNORM;

#[gpu::shader_module("shaders/background.slang#1")]
mod background_shader {}

#[derive(Default)]
pub struct BackgroundPass;

impl RenderPass for BackgroundPass {
    fn render(&self, ctx: &mut RenderCtx) -> anyhow::Result<()> {
        ctx.declare_render_target(MAIN_COLOR, VK_FORMAT_R8G8B8A8_UNORM)?;
        let time = ctx[TIME];

        gpu::render(&[gpu::ColorAttachment { image: &ctx[MAIN_COLOR], clear: None }], None, |encoder| {
            encoder.bind_graphics_pipeline(&*background_shader::background);
            encoder.draw(
                TriangleList,
                None,
                0..6,
                0..1,
                root_params! {
                    time: f32 = time,
                    bottom_color: Srgba8 = Srgba8::new(0x19, 0x19, 0x70, 0xFF),
                    top_color: Srgba8 = Srgba8::new(0x64, 0x7A, 0xEE, 0xFF)
                },
            );
        });

        Ok(())
    }
}

register_pass!(BackgroundPass, priority = 0);
