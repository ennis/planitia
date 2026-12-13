use crate::resource_names;
use gpu::vulkan::*;

pub mod clear;
mod background;
mod grid;

resource_names! {
    /// Main color target.
    pub const MAIN_COLOR: image;
    /// Main depth target.
    pub const MAIN_DEPTH: image;

    pub const VIEW_MATRIX: mat4;
    pub const PROJ_MATRIX: mat4;
    pub const VIEW_PROJ_MATRIX: mat4;
    pub const SCREEN_SIZE: vec2;
    pub const FRAME: u32;
    pub const TIME: f32;
}
