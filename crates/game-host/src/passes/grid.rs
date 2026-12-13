//! Draws a world-space grid into the main color and depth buffers.
use crate::passes::{MAIN_COLOR, MAIN_DEPTH, PROJ_MATRIX, VIEW_MATRIX};
use crate::register_pass;
use crate::render::{RenderCtx, RenderPass};
use gpu::PrimitiveTopology::TriangleList;
use gpu::root_params;
use math::{Mat4, Vec2};

#[gpu::shader_module("shaders/grid.slang#1")]
mod grid_shader {}

#[derive(Default)]
pub struct GridPass;

impl RenderPass for GridPass {
    fn render(&self, ctx: &mut RenderCtx) -> anyhow::Result<()> {
        let scene = ctx.require_scene_info()?;
        let color = ctx.require_image(MAIN_COLOR)?;
        let depth = ctx.require_image(MAIN_DEPTH)?;
        let view_matrix = ctx[VIEW_MATRIX];
        let proj_matrix = ctx[PROJ_MATRIX];

        gpu::render(
            &[gpu::ColorAttachment { image: color, clear: None }],
            Some(gpu::DepthStencilAttachment { image: depth, depth_clear: None, stencil_clear: None }),
            |encoder| {
                encoder.bind_graphics_pipeline(&*grid_shader::grid);
                encoder.draw(
                    TriangleList,
                    None,
                    0..6,
                    0..1,
                    root_params! {
                        view_matrix: Mat4 = view_matrix,
                        proj_matrix: Mat4 = proj_matrix,
                        screen_size: Vec2 = scene.screen_size,
                        grid_scale: f32 = 100.0,
                        padding: f32 = 0.0
                    },
                );
            },
        );
        Ok(())
    }
}

register_pass!(GridPass, priority=1);
