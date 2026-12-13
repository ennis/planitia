//! Defines the main color and depth buffers.
use gpu::vulkan::{VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM};
use crate::passes::{MAIN_COLOR, MAIN_DEPTH};
use crate::register_pass;
use crate::render::{RenderPass, RenderCtx};

#[derive(Default)]
pub struct ClearPass;

impl RenderPass for ClearPass {
    fn render(&self, ctx: &mut RenderCtx) -> anyhow::Result<()> {
        let c = ctx;
        c.declare_render_target(MAIN_COLOR, VK_FORMAT_R8G8B8A8_UNORM)?;
        c.declare_render_target(MAIN_DEPTH, VK_FORMAT_D32_SFLOAT)?;

        gpu::clear_image_float(&c[MAIN_COLOR], [0.0, 0.0, 0.0, 1.0]);
        gpu::clear_depth_image(&c[MAIN_DEPTH], 1.0);

        Ok(())
    }
}

register_pass!(ClearPass, priority=-999);