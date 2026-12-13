#![feature(default_field_values)]
pub mod reflection;

use bitflags::bitflags;
use std::marker::PhantomData;
use std::{fmt, slice};
use vulkan::*;

// Reexports
//pub use ash::{self, vk};
pub use vulkan::{self, VkFormat as Format};

/// Represents data that can be shared with the GPU and accessed in shaders.
///
/// This is a shorthand for `Copy + 'static`, and is blanket-implemented for all types
/// satisfying this requirement.
pub trait Data: Copy + 'static {}

impl<T> Data for T where T: Copy + 'static {}

/// 2D integer offset.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Offset2D {
    pub x: i32,
    pub y: i32,
}

impl Offset2D {
    pub const ZERO: Self = Self { x: 0, y: 0 };
}

/// 2D integer size.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Size2D {
    pub width: u32,
    pub height: u32,
}

impl Size2D {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// 2D integer rectangle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rect2D {
    pub offset: Offset2D,
    pub size: Size2D,
}

impl Rect2D {
    pub const fn from_offset_size(offset: Offset2D, size: Size2D) -> Self {
        Self { offset, size }
    }

    pub const fn from_xywh(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self { offset: Offset2D { x, y }, size: Size2D { width, height } }
    }
}

/// 3D integer offset.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Offset3D {
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };
}

impl Into<VkOffset3D> for Offset3D {
    fn into(self) -> VkOffset3D {
        VkOffset3D { x: self.x, y: self.y, z: self.z }
    }
}

/// 3D integer dimensions.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Size3D {
    /// Width (extent along the X axis).
    pub width: u32,
    /// Height (extent along the Y axis).
    pub height: u32,
    /// Depth (extent along the Z axis).
    /// When describing a layered 2D image, this represents the number of layers.
    pub depth: u32,
}

impl Size3D {
    /// Creates a new `Size3D` with the specified dimensions.
    pub fn new(width: u32, height: u32, depth: u32) -> Self {
        Self { width, height, depth }
    }
}

impl Into<VkExtent3D> for Size3D {
    fn into(self) -> VkExtent3D {
        VkExtent3D { width: self.width, height: self.height, depth: self.depth }
    }
}

/// 3D integer rectangle.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rect3D {
    /// Minimum corner of the rectangle (inclusive).
    pub min: Offset3D,
    /// Maximum corner of the rectangle (exclusive).
    pub max: Offset3D,
}

impl Rect3D {
    pub const fn width(&self) -> u32 {
        (self.max.x - self.min.x) as u32
    }
    pub const fn height(&self) -> u32 {
        (self.max.y - self.min.y) as u32
    }
    pub const fn depth(&self) -> u32 {
        (self.max.z - self.min.z) as u32
    }

    pub const fn size(&self) -> Size3D {
        Size3D { width: self.width(), height: self.height(), depth: self.depth() }
    }

    pub const fn from_origin_size_2d(origin: Offset2D, size: Size2D) -> Self {
        Self {
            min: Offset3D { x: origin.x, y: origin.y, z: 0 },
            max: Offset3D { x: origin.x + size.width as i32, y: origin.y + size.height as i32, z: 1 },
        }
    }

    pub const fn from_size_2d(size: Size2D) -> Self {
        Self::from_origin_size_2d(Offset2D::ZERO, size)
    }

    pub const fn from_xywh(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self { min: Offset3D { x, y, z: 0 }, max: Offset3D { x: x + width as i32, y: y + height as i32, z: 1 } }
    }
}

bitflags! {
    /// Describes the intended usages of a buffer.
    #[repr(transparent)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        const UNIFORM_TEXEL_BUFFER = 0b100;
        const STORAGE_TEXEL_BUFFER = 0b1000;
        const UNIFORM = 0b1_0000;
        // Included by default for all buffers; on most GPUs this only adds a 16-byte alignment
        // requirement to the buffer.
        //const STORAGE = 0b10_0000;
    }
}

impl BufferUsage {
    pub const fn to_vk_buffer_usage_flags(self) -> VkBufferUsageFlags {
        self.bits()
    }
}

impl Default for BufferUsage {
    fn default() -> Self {
        Self::empty()
    }
}

impl From<BufferUsage> for VkBufferUsageFlags {
    fn from(usage: BufferUsage) -> Self {
        usage.to_vk_buffer_usage_flags()
    }
}

/// Computes the number of mip levels for a 2D image of the given size.
///
/// # Examples
///
/// ```
/// use gpu_types::mip_level_count;
/// assert_eq!(mip_level_count(512, 512), 9);
/// assert_eq!(mip_level_count(512, 256), 9);
/// assert_eq!(mip_level_count(511, 256), 8);
/// ```
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    (width.max(height) as f32).log2().floor() as u32
}

/// Returns the byte size of one pixel in the specified format.
///
/// # Panics
///
/// Panics if the format is a block-compressed format.
pub const fn format_pixel_byte_size(fmt: VkFormat) -> u32 {
    match fmt {
        VK_FORMAT_R8_UNORM | VK_FORMAT_R8_SNORM | VK_FORMAT_R8_USCALED | VK_FORMAT_R8_SSCALED | VK_FORMAT_R8_UINT
        | VK_FORMAT_R8_SINT | VK_FORMAT_R8_SRGB => 1,
        VK_FORMAT_R8G8_UNORM
        | VK_FORMAT_R8G8_SNORM
        | VK_FORMAT_R8G8_USCALED
        | VK_FORMAT_R8G8_SSCALED
        | VK_FORMAT_R8G8_UINT
        | VK_FORMAT_R8G8_SINT
        | VK_FORMAT_R8G8_SRGB => 2,
        VK_FORMAT_R5G6B5_UNORM_PACK16
        | VK_FORMAT_B5G6R5_UNORM_PACK16
        | VK_FORMAT_R5G5B5A1_UNORM_PACK16
        | VK_FORMAT_B5G5R5A1_UNORM_PACK16
        | VK_FORMAT_A1R5G5B5_UNORM_PACK16
        | VK_FORMAT_R16_UNORM
        | VK_FORMAT_R16_SNORM
        | VK_FORMAT_R16_USCALED
        | VK_FORMAT_R16_SSCALED
        | VK_FORMAT_R16_UINT
        | VK_FORMAT_R16_SINT
        | VK_FORMAT_R16_SFLOAT => 2,
        VK_FORMAT_R8G8B8_UNORM
        | VK_FORMAT_R8G8B8_SNORM
        | VK_FORMAT_R8G8B8_USCALED
        | VK_FORMAT_R8G8B8_SSCALED
        | VK_FORMAT_R8G8B8_UINT
        | VK_FORMAT_R8G8B8_SINT
        | VK_FORMAT_R8G8B8_SRGB
        | VK_FORMAT_B8G8R8_UNORM
        | VK_FORMAT_B8G8R8_SNORM
        | VK_FORMAT_B8G8R8_USCALED
        | VK_FORMAT_B8G8R8_SSCALED
        | VK_FORMAT_B8G8R8_UINT
        | VK_FORMAT_B8G8R8_SINT
        | VK_FORMAT_B8G8R8_SRGB => 3,
        VK_FORMAT_R32_UINT
        | VK_FORMAT_R32_SINT
        | VK_FORMAT_R32_SFLOAT
        | VK_FORMAT_D32_SFLOAT
        | VK_FORMAT_D24_UNORM_S8_UINT => 4,
        VK_FORMAT_R8G8B8A8_UNORM
        | VK_FORMAT_R8G8B8A8_SNORM
        | VK_FORMAT_R8G8B8A8_USCALED
        | VK_FORMAT_R8G8B8A8_SSCALED
        | VK_FORMAT_R8G8B8A8_UINT
        | VK_FORMAT_R8G8B8A8_SINT
        | VK_FORMAT_R8G8B8A8_SRGB
        | VK_FORMAT_B8G8R8A8_UNORM
        | VK_FORMAT_B8G8R8A8_SNORM
        | VK_FORMAT_B8G8R8A8_USCALED
        | VK_FORMAT_B8G8R8A8_SSCALED
        | VK_FORMAT_B8G8R8A8_UINT
        | VK_FORMAT_B8G8R8A8_SINT
        | VK_FORMAT_B8G8R8A8_SRGB
        | VK_FORMAT_A2B10G10R10_UNORM_PACK32
        | VK_FORMAT_A2B10G10R10_UINT_PACK32
        | VK_FORMAT_A2R10G10B10_UNORM_PACK32
        | VK_FORMAT_A2R10G10B10_UINT_PACK32
        | VK_FORMAT_R16G16_UNORM
        | VK_FORMAT_R16G16_SNORM
        | VK_FORMAT_R16G16_USCALED
        | VK_FORMAT_R16G16_SSCALED
        | VK_FORMAT_R16G16_UINT
        | VK_FORMAT_R16G16_SINT
        | VK_FORMAT_R16G16_SFLOAT => 4,
        VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT | VK_FORMAT_R32G32_SFLOAT => 8,
        VK_FORMAT_R32G32B32A32_SFLOAT | VK_FORMAT_R32G32B32A32_UINT | VK_FORMAT_R32G32B32A32_SINT => 16,
        _ => panic!("unsupported or block-compressed format"),
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FormatNumericType {
    SInt,
    UInt,
    Float,
}

pub fn format_numeric_type(fmt: VkFormat) -> FormatNumericType {
    match fmt {
        VK_FORMAT_R8_UINT
        | VK_FORMAT_R8G8_UINT
        | VK_FORMAT_R8G8B8_UINT
        | VK_FORMAT_R8G8B8A8_UINT
        | VK_FORMAT_R16_UINT
        | VK_FORMAT_R16G16_UINT
        | VK_FORMAT_R16G16B16_UINT
        | VK_FORMAT_R16G16B16A16_UINT
        | VK_FORMAT_R32_UINT
        | VK_FORMAT_R32G32_UINT
        | VK_FORMAT_R32G32B32_UINT
        | VK_FORMAT_R32G32B32A32_UINT
        | VK_FORMAT_R64_UINT
        | VK_FORMAT_R64G64_UINT
        | VK_FORMAT_R64G64B64_UINT
        | VK_FORMAT_R64G64B64A64_UINT => FormatNumericType::UInt,

        VK_FORMAT_R8_SINT
        | VK_FORMAT_R8G8_SINT
        | VK_FORMAT_R8G8B8_SINT
        | VK_FORMAT_R8G8B8A8_SINT
        | VK_FORMAT_R16_SINT
        | VK_FORMAT_R16G16_SINT
        | VK_FORMAT_R16G16B16_SINT
        | VK_FORMAT_R16G16B16A16_SINT
        | VK_FORMAT_R32_SINT
        | VK_FORMAT_R32G32_SINT
        | VK_FORMAT_R32G32B32_SINT
        | VK_FORMAT_R32G32B32A32_SINT
        | VK_FORMAT_R64_SINT
        | VK_FORMAT_R64G64_SINT
        | VK_FORMAT_R64G64B64_SINT
        | VK_FORMAT_R64G64B64A64_SINT => FormatNumericType::SInt,

        VK_FORMAT_R16_SFLOAT
        | VK_FORMAT_R16G16_SFLOAT
        | VK_FORMAT_R16G16B16_SFLOAT
        | VK_FORMAT_R16G16B16A16_SFLOAT
        | VK_FORMAT_R32_SFLOAT
        | VK_FORMAT_R32G32_SFLOAT
        | VK_FORMAT_R32G32B32_SFLOAT
        | VK_FORMAT_R32G32B32A32_SFLOAT
        | VK_FORMAT_R64_SFLOAT
        | VK_FORMAT_R64G64_SFLOAT
        | VK_FORMAT_R64G64B64_SFLOAT
        | VK_FORMAT_R64G64B64A64_SFLOAT => FormatNumericType::Float,

        // TODO
        _ => FormatNumericType::Float,
    }
}

/// Specifies the image aspect to consider in image operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImageAspect {
    /// All aspects of the image (for a color format, this represents the color aspect,
    /// for a depth/stencil image this represents the depth and/or stencil aspects).
    #[default]
    All = 1,
    /// Operate on the depth aspect of the image (for depth-stencil images).
    Depth = 2,
    /// Operate on the stencil aspect of the image (for depth-stencil images).
    Stencil = 4,
}

impl ImageAspect {
    /// Converts this enum to a `VkImageAspectFlags` value, based on the specified image format.
    pub fn to_view_aspect_flags(self, format: Format) -> VkImageAspectFlags {
        match self {
            ImageAspect::All => aspects_for_format(format),
            ImageAspect::Depth => VK_IMAGE_ASPECT_DEPTH_BIT,
            ImageAspect::Stencil => VK_IMAGE_ASPECT_STENCIL_BIT,
        }
    }

    pub fn to_aspect(self, format: Format) -> VkImageAspectFlags {
        if (is_depth_and_stencil_format(format) || is_depth_only_format(format) || is_stencil_only_format(format))
            && self == ImageAspect::All
        {
            panic!("ImageAspect::All is not valid for depth/stencil formats");
        }
        match self {
            ImageAspect::All => VK_IMAGE_ASPECT_COLOR_BIT,
            ImageAspect::Depth => VK_IMAGE_ASPECT_DEPTH_BIT,
            ImageAspect::Stencil => VK_IMAGE_ASPECT_STENCIL_BIT,
        }
    }
}

pub fn is_depth_format(fmt: VkFormat) -> bool {
    is_depth_only_format(fmt) || is_depth_and_stencil_format(fmt)
}

pub fn is_depth_and_stencil_format(fmt: VkFormat) -> bool {
    matches!(fmt, VK_FORMAT_D16_UNORM_S8_UINT | VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_D32_SFLOAT_S8_UINT)
}

pub fn is_depth_only_format(fmt: VkFormat) -> bool {
    matches!(fmt, VK_FORMAT_D16_UNORM | VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D32_SFLOAT)
}

pub fn is_stencil_only_format(fmt: VkFormat) -> bool {
    matches!(fmt, VK_FORMAT_S8_UINT)
}

pub fn aspects_for_format(fmt: Format) -> VkImageAspectFlags {
    if is_depth_only_format(fmt) {
        VK_IMAGE_ASPECT_DEPTH_BIT
    } else if is_stencil_only_format(fmt) {
        VK_IMAGE_ASPECT_STENCIL_BIT
    } else if is_depth_and_stencil_format(fmt) {
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
    } else {
        VK_IMAGE_ASPECT_COLOR_BIT
    }
}

/// Dimensionality of an image.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImageType {
    Image1D,
    Image2D,
    Image3D,
}

impl ImageType {
    pub const fn to_vk_image_type(self) -> VkImageType {
        match self {
            Self::Image1D => VK_IMAGE_TYPE_1D,
            Self::Image2D => VK_IMAGE_TYPE_2D,
            Self::Image3D => VK_IMAGE_TYPE_3D,
        }
    }

    pub const fn to_vk_image_view_type(self, layers: u32) -> VkImageViewType {
        match self {
            Self::Image1D => {
                if layers > 1 {
                    VK_IMAGE_VIEW_TYPE_1D_ARRAY
                } else {
                    VK_IMAGE_VIEW_TYPE_1D
                }
            }
            Self::Image2D => {
                if layers > 1 {
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY
                } else {
                    VK_IMAGE_VIEW_TYPE_2D
                }
            }
            Self::Image3D => VK_IMAGE_VIEW_TYPE_3D,
        }
    }
}

impl From<ImageType> for VkImageType {
    fn from(ty: ImageType) -> Self {
        ty.to_vk_image_type()
    }
}

bitflags! {
    /// Bitmask describing the intended usage of an image.
    #[repr(transparent)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
    pub struct ImageUsage: u32 {
        // NOTE: TRANSFER_SRC and TRANSFER_DST have been retired and are now set by default on all
        //       created images.
        // const TRANSFER_SRC = 0b1;
        // const TRANSFER_DST = 0b10;
        const SAMPLED = 0b100;
        const STORAGE = 0b1000;
        const COLOR_ATTACHMENT = 0b1_0000;
        const DEPTH_STENCIL_ATTACHMENT = 0b10_0000;
        const INPUT_ATTACHMENT = 0b1000_0000;
    }
}

impl Default for ImageUsage {
    fn default() -> Self {
        Self::empty()
    }
}

impl ImageUsage {
    pub const fn to_vk_image_usage_flags(self) -> VkImageUsageFlags {
        self.bits()
    }
}

impl From<ImageUsage> for VkImageUsageFlags {
    fn from(usage: ImageUsage) -> Self {
        usage.to_vk_image_usage_flags()
    }
}

/// Describes the image subresources to include in an image operation.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImageSubresourceLayers {
    pub aspect: ImageAspect = ImageAspect::All,
    pub mip_level: u32 = 0,
    pub base_array_layer: u32 = 0,
    pub layer_count: u32 = 1,
}

impl Default for ImageSubresourceLayers {
    fn default() -> Self {
        Self { .. }
    }
}

/// Image view creation parameters.
///
/// See [VkImageViewCreateInfo](https://docs.vulkan.org/refpages/latest/refpages/source/VkImageViewCreateInfo.html)
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImageViewInfo {
    pub view_type: VkImageViewType,
    pub format: Format,
    pub subresource_range: ImageSubresourceRange,
    pub component_mapping: [VkComponentSwizzle; 4],
}

/// Describes a subresource range of an image.
///
/// See [VkImageSubresourceRange](https://docs.vulkan.org/refpages/latest/refpages/source/VkImageSubresourceRange.html)
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImageSubresourceRange {
    pub aspect_mask: VkImageAspectFlags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// Represents the layout of image data in a buffer.
#[derive(Copy, Clone, Debug)]
pub struct ImageDataLayout {
    /// Offset in bytes from the start of the buffer.
    pub offset: u64,
    /// Size of a row, in texels. Equivalently, the number of texels between each row.
    ///
    /// If `None`, the row length is considered to be tightly packed to the image width.
    pub texel_row_length: Option<u32>,
    /// Height of the image (number of rows).
    pub row_count: Option<u32>,
}

impl ImageDataLayout {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { offset: 0, texel_row_length: Some(width), row_count: Some(height) }
    }
}

/// Sampler parameters.
///
/// See [VkSamplerCreateInfo](https://docs.vulkan.org/refpages/latest/refpages/source/VkSamplerCreateInfo.html)
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerParams {
    pub mag_filter: VkFilter = VK_FILTER_LINEAR,
    pub min_filter: VkFilter = VK_FILTER_LINEAR,
    pub mipmap_mode: VkSamplerMipmapMode =  VK_SAMPLER_MIPMAP_MODE_LINEAR,
    pub address_mode_u: VkSamplerAddressMode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    pub address_mode_v: VkSamplerAddressMode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    pub address_mode_w: VkSamplerAddressMode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    pub mip_lod_bias: f32 = 0.0,
    pub anisotropy_enable: bool = false,
    pub max_anisotropy: f32 = 0.0,
    pub compare_enable: bool = false,
    pub compare_op: VkCompareOp = VK_COMPARE_OP_ALWAYS,
    pub min_lod: f32 = 0.0,
    pub max_lod: f32 = 0.0,
    pub border_color: VkBorderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
    pub unnormalized_coordinates: bool = false,
}

impl Default for SamplerParams {
    fn default() -> Self {
        SamplerParams { .. }
    }
}

/// [`SamplerParams`] but hashable and usable as a key in a hash map.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq, Ord, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerParamsHashable {
    pub mag_filter: VkFilter,
    pub min_filter: VkFilter,
    pub mipmap_mode: VkSamplerMipmapMode,
    pub address_mode_u: VkSamplerAddressMode,
    pub address_mode_v: VkSamplerAddressMode,
    pub address_mode_w: VkSamplerAddressMode,
    pub mip_lod_bias_f32_bits: u32,
    pub anisotropy_enable: bool,
    pub max_anisotropy_f32_bits: u32,
    pub compare_enable: bool,
    pub compare_op: VkCompareOp,
    pub min_lod_f32_bits: u32,
    pub max_lod_f32_bits: u32,
    pub border_color: VkBorderColor,
    pub unnormalized_coordinates: bool,
}

impl From<SamplerParams> for SamplerParamsHashable {
    fn from(info: SamplerParams) -> Self {
        Self {
            mag_filter: info.mag_filter,
            min_filter: info.min_filter,
            mipmap_mode: info.mipmap_mode,
            address_mode_u: info.address_mode_u,
            address_mode_v: info.address_mode_v,
            address_mode_w: info.address_mode_w,
            mip_lod_bias_f32_bits: info.mip_lod_bias.to_bits(),
            anisotropy_enable: info.anisotropy_enable,
            max_anisotropy_f32_bits: info.max_anisotropy.to_bits(),
            compare_enable: info.compare_enable,
            compare_op: info.compare_op,
            min_lod_f32_bits: info.min_lod.to_bits(),
            max_lod_f32_bits: info.max_lod.to_bits(),
            border_color: info.border_color,
            unnormalized_coordinates: info.unnormalized_coordinates,
        }
    }
}

/// Represents a clear value for use in image clear operations.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ClearColorValue {
    /// Floating-point clear value.
    ///
    /// Should be used with floating-point and normalized image formats (UNORM/SNORM).
    Float([f32; 4]),
    /// Integer clear value.
    ///
    /// Should be used with signed integer image formats (SINT).
    Int([i32; 4]),
    /// Unsigned integer clear value.
    ///
    /// Should be used with unsigned integer image formats (UINT).
    Uint([u32; 4]),
}

impl From<[f32; 4]> for ClearColorValue {
    fn from(v: [f32; 4]) -> Self {
        Self::Float(v)
    }
}

impl From<[i32; 4]> for ClearColorValue {
    fn from(v: [i32; 4]) -> Self {
        Self::Int(v)
    }
}

impl From<[u32; 4]> for ClearColorValue {
    fn from(v: [u32; 4]) -> Self {
        Self::Uint(v)
    }
}

impl From<ClearColorValue> for VkClearColorValue {
    fn from(v: ClearColorValue) -> Self {
        match v {
            ClearColorValue::Float(v) => VkClearColorValue { float32: v },
            ClearColorValue::Int(v) => VkClearColorValue { int32: v },
            ClearColorValue::Uint(v) => VkClearColorValue { uint32: v },
        }
    }
}

/// Blending parameters for a color attachment.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlendState {
    pub src_color_blend_factor: VkBlendFactor,
    pub dst_color_blend_factor: VkBlendFactor,
    pub color_blend_op: VkBlendOp,
    pub src_alpha_blend_factor: VkBlendFactor,
    pub dst_alpha_blend_factor: VkBlendFactor,
    pub alpha_blend_op: VkBlendOp,
}

impl Default for BlendState {
    fn default() -> Self {
        Self::REPLACE
    }
}

impl BlendState {
    pub const REPLACE: Self = Self {
        src_color_blend_factor: VK_BLEND_FACTOR_ONE,
        dst_color_blend_factor: VK_BLEND_FACTOR_ZERO,
        color_blend_op: VK_BLEND_OP_ADD,
        src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
        dst_alpha_blend_factor: VK_BLEND_FACTOR_ZERO,
        alpha_blend_op: VK_BLEND_OP_ADD,
    };

    pub const ALPHA_BLENDING: Self = Self {
        src_color_blend_factor: VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_blend_op: VK_BLEND_OP_ADD,
        src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
        dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_blend_op: VK_BLEND_OP_ADD,
    };

    // TODO: check if this is correct
    pub const PREMULTIPLIED_ALPHA_BLENDING: Self = Self {
        src_color_blend_factor: VK_BLEND_FACTOR_ONE,
        dst_color_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_blend_op: VK_BLEND_OP_ADD,
        src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
        dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_blend_op: VK_BLEND_OP_ADD,
    };
}

/// Describes a color attachment format and blending parameters.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColorTargetState {
    pub format: Format = VK_FORMAT_UNDEFINED,
    pub blend: Option<BlendState> = None,
    pub color_write_mask: VkColorComponentFlags = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
}

impl Default for ColorTargetState {
    fn default() -> Self {
        Self { .. }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexBufferLayoutDescription {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: VkVertexInputRate,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexInputAttributeDescription {
    pub location: u32,
    pub binding: u32,
    pub format: Format,
    pub offset: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct VertexInputState<'a> {
    pub buffers: &'a [VertexBufferLayoutDescription] = &[],
    pub attributes: &'a [VertexInputAttributeDescription] = &[],
}

/// Trait implemented by types that represent vertex data in a vertex buffer.
pub unsafe trait Vertex: Copy + 'static {
    const ATTRIBUTES: &'static [VertexInputAttributeDescription];
    const BUFFER_DESC: &'static VertexBufferLayoutDescription;

    fn vertex_input_state() -> VertexInputState<'static> {
        VertexInputState { buffers: slice::from_ref(Self::BUFFER_DESC), attributes: Self::ATTRIBUTES }
    }
}

/// Trait implemented by types that can serve as indices.
pub unsafe trait VertexIndex: Copy + 'static {
    /// Index type.
    const FORMAT: VkIndexType;
}

/// Description of a vertex attribute within a vertex layout.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexAttributeDescription {
    pub format: VkFormat,
    pub offset: u32,
}

/// Trait implemented by types that can serve as a vertex attribute.
pub unsafe trait VertexAttribute {
    /// Returns the corresponding data format (the layout of the data in memory).
    const FORMAT: VkFormat;
}

/// Wrapper type for normalized integer attributes.
///
/// Helper for `normalized` in `derive(Vertex)`.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
#[repr(transparent)]
pub struct Norm<T>(pub T);

// Vertex attribute types
macro_rules! impl_vertex_attr {
    ($t:ty, $fmt:ident) => {
        unsafe impl VertexAttribute for $t {
            const FORMAT: VkFormat = $fmt;
        }
    };
}

// F32
impl_vertex_attr!(f32, VK_FORMAT_R32_SFLOAT);
impl_vertex_attr!([f32; 2], VK_FORMAT_R32G32_SFLOAT);
impl_vertex_attr!([f32; 3], VK_FORMAT_R32G32B32_SFLOAT);
impl_vertex_attr!([f32; 4], VK_FORMAT_R32G32B32A32_SFLOAT);

// U32
impl_vertex_attr!(u32, VK_FORMAT_R32_UINT);
impl_vertex_attr!([u32; 2], VK_FORMAT_R32G32_UINT);
impl_vertex_attr!([u32; 3], VK_FORMAT_R32G32B32_UINT);
impl_vertex_attr!([u32; 4], VK_FORMAT_R32G32B32A32_UINT);

impl_vertex_attr!(i32, VK_FORMAT_R32_SINT);
impl_vertex_attr!([i32; 2], VK_FORMAT_R32G32_SINT);
impl_vertex_attr!([i32; 3], VK_FORMAT_R32G32B32_SINT);
impl_vertex_attr!([i32; 4], VK_FORMAT_R32G32B32A32_SINT);

// U16
impl_vertex_attr!(u16, VK_FORMAT_R16_UINT);
impl_vertex_attr!([u16; 2], VK_FORMAT_R16G16_UINT);
impl_vertex_attr!([u16; 3], VK_FORMAT_R16G16B16_UINT);
impl_vertex_attr!([u16; 4], VK_FORMAT_R16G16B16A16_UINT);

impl_vertex_attr!(i16, VK_FORMAT_R16_SINT);
impl_vertex_attr!([i16; 2], VK_FORMAT_R16G16_SINT);
impl_vertex_attr!([i16; 3], VK_FORMAT_R16G16B16_SINT);
impl_vertex_attr!([i16; 4], VK_FORMAT_R16G16B16A16_SINT);

// UNORM16
impl_vertex_attr!(Norm<u16>, VK_FORMAT_R16_UNORM);
impl_vertex_attr!(Norm<[u16; 2]>, VK_FORMAT_R16G16_UNORM);
impl_vertex_attr!(Norm<[u16; 3]>, VK_FORMAT_R16G16B16_UNORM);
impl_vertex_attr!(Norm<[u16; 4]>, VK_FORMAT_R16G16B16A16_UNORM);

// SNORM16
impl_vertex_attr!(Norm<i16>, VK_FORMAT_R16_SNORM);
impl_vertex_attr!(Norm<[i16; 2]>, VK_FORMAT_R16G16_SNORM);
impl_vertex_attr!(Norm<[i16; 3]>, VK_FORMAT_R16G16B16_SNORM);
impl_vertex_attr!(Norm<[i16; 4]>, VK_FORMAT_R16G16B16A16_SNORM);

// U8
impl_vertex_attr!(u8, VK_FORMAT_R8_UINT);
impl_vertex_attr!([u8; 2], VK_FORMAT_R8G8_UINT);
impl_vertex_attr!([u8; 3], VK_FORMAT_R8G8B8_UINT);
impl_vertex_attr!([u8; 4], VK_FORMAT_R8G8B8A8_UINT);

impl_vertex_attr!(Norm<u8>, VK_FORMAT_R8_UNORM);
impl_vertex_attr!(Norm<[u8; 2]>, VK_FORMAT_R8G8_UNORM);
impl_vertex_attr!(Norm<[u8; 3]>, VK_FORMAT_R8G8B8_UNORM);
impl_vertex_attr!(Norm<[u8; 4]>, VK_FORMAT_R8G8B8A8_UNORM);

impl_vertex_attr!(i8, VK_FORMAT_R8_SINT);
impl_vertex_attr!([i8; 2], VK_FORMAT_R8G8_SINT);
impl_vertex_attr!([i8; 3], VK_FORMAT_R8G8B8_SINT);
impl_vertex_attr!([i8; 4], VK_FORMAT_R8G8B8A8_SINT);

impl_vertex_attr!(math::Vec2, VK_FORMAT_R32G32_SFLOAT);
impl_vertex_attr!(math::Vec3, VK_FORMAT_R32G32B32_SFLOAT);
impl_vertex_attr!(math::Vec4, VK_FORMAT_R32G32B32A32_SFLOAT);

impl_vertex_attr!(math::U16Vec2, VK_FORMAT_R16G16_UINT);
impl_vertex_attr!(math::U16Vec3, VK_FORMAT_R16G16B16_UINT);
impl_vertex_attr!(math::U16Vec4, VK_FORMAT_R16G16B16A16_UINT);

impl_vertex_attr!(Norm<math::U16Vec2>, VK_FORMAT_R16G16_UNORM);
impl_vertex_attr!(Norm<math::U16Vec3>, VK_FORMAT_R16G16B16_UNORM);
impl_vertex_attr!(Norm<math::U16Vec4>, VK_FORMAT_R16G16B16A16_UNORM);

#[cfg(feature = "color")]
unsafe impl VertexAttribute for color::Srgba8 {
    const FORMAT: Format = VK_FORMAT_R8G8B8A8_UNORM;
}

macro_rules! impl_index_data {
    ($t:ty, $fmt:ident) => {
        unsafe impl VertexIndex for $t {
            const FORMAT: VkIndexType = $fmt;
        }
    };
}

impl_index_data!(u16, VK_INDEX_TYPE_UINT16);
impl_index_data!(u32, VK_INDEX_TYPE_UINT32);

/// Graphics state configuration for a graphics pipeline.
#[derive(Clone)]
pub struct GraphicsState<'a> {
    pub rasterization: RasterizationState = RasterizationState { .. },
    pub depth_stencil: DepthStencilState = DepthStencilState { .. },
    pub color_targets: &'a [ColorTargetState] = &[],
}

impl<'a> Default for GraphicsState<'a> {
    fn default() -> Self {
        Self { .. }
    }
}

/// Primitive topology.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(i32)]
pub enum PrimitiveTopology {
    TriangleList = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    TriangleStrip = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    LineList = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
    LineStrip = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
    PointList = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
    PatchList = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
}

impl PrimitiveTopology {
    /// Converts this enum to a `VkPrimitiveTopology` enum.
    pub const fn to_vk_primitive_topology(self) -> VkPrimitiveTopology {
        self as VkPrimitiveTopology
    }
}

/// Polygon orientation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Face {
    /// Front face of a polygon.
    Front = 0,
    /// Back face of a polygon.
    Back = 1,
}

#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthBias {
    pub constant_factor: f32,
    pub clamp: f32,
    pub slope_factor: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RasterizationState {
    pub polygon_mode: VkPolygonMode = VK_POLYGON_MODE_FILL,
    pub cull_mode: VkCullModeFlags = VK_CULL_MODE_NONE,
    pub front_face: VkFrontFace = VK_FRONT_FACE_CLOCKWISE,
    pub depth_clamp_enable: bool = false,
    pub conservative_rasterization_mode: VkConservativeRasterizationModeEXT = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StencilOpState {
    pub compare_op: VkCompareOp,
    pub fail_op: VkStencilOp,
    pub depth_fail_op: VkStencilOp,
    pub pass_op: VkStencilOp,
}

//  Adapted from WGPU
impl StencilOpState {
    pub const IGNORE: Self = StencilOpState {
        compare_op: VK_COMPARE_OP_ALWAYS,
        fail_op: VK_STENCIL_OP_KEEP,
        depth_fail_op: VK_STENCIL_OP_KEEP,
        pass_op: VK_STENCIL_OP_KEEP,
    };

    /// Returns true if the face state doesn't mutate the target values.
    pub fn is_read_only(&self) -> bool {
        self.pass_op == VK_STENCIL_OP_KEEP
            && self.depth_fail_op == VK_STENCIL_OP_KEEP
            && self.fail_op == VK_STENCIL_OP_KEEP
    }
}

impl StencilOpState {
    pub const fn to_vk_stencil_op_state(&self) -> VkStencilOpState {
        VkStencilOpState {
            failOp: self.fail_op,
            passOp: self.pass_op,
            depthFailOp: self.depth_fail_op,
            compareOp: self.compare_op,
            compareMask: !0,
            writeMask: !0,
            reference: 0,
        }
    }
}

impl From<StencilOpState> for VkStencilOpState {
    fn from(state: StencilOpState) -> Self {
        state.to_vk_stencil_op_state()
    }
}

/*
#[derive(Copy, Clone, Debug)]
pub struct StencilState {
    pub front: StencilOpState = StencilOpState::IGNORE,
    pub back: StencilOpState = StencilOpState::IGNORE,
    pub read_mask: u32 = 0,
    pub write_mask: u32 = 0,
}

//  Adapted from WGPU
impl StencilState {
    /// Returns true if the stencil test is enabled.
    pub fn is_enabled(&self) -> bool {
        (self.front != StencilOpState::IGNORE || self.back != StencilOpState::IGNORE)
            && (self.read_mask != 0 || self.write_mask != 0)
    }

    /// Returns true if the state doesn't mutate the target values.
    pub fn is_read_only(&self, cull_mode: Option<Face>) -> bool {
        // The rules are defined in step 7 of the "Device timeline initialization steps"
        // subsection of the "Render Pipeline Creation" section of WebGPU
        // (link to the section: https://gpuweb.github.io/gpuweb/#render-pipeline-creation)
        if self.write_mask == 0 {
            return true;
        }
        let front_ro = cull_mode == Some(Face::Front) || self.front.is_read_only();
        let back_ro = cull_mode == Some(Face::Back) || self.back.is_read_only();
        front_ro && back_ro
    }
}

impl Default for StencilState {
    fn default() -> Self {
        Self { .. }
    }
}*/

/// Describes how a graphics pipeline reads and modifies a depth-stencil attachment.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthStencilState {
    pub format: VkFormat = VK_FORMAT_UNDEFINED,
    pub depth_test_enable: bool = false,
    pub depth_write_enable: bool = false,
    pub depth_compare_op: VkCompareOp = VK_COMPARE_OP_LESS,
    pub stencil_front: StencilOpState = StencilOpState::IGNORE,
    pub stencil_back: StencilOpState = StencilOpState::IGNORE,
    pub stencil_read_mask: u32 = 0,
    pub stencil_write_mask: u32 = 0,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self { .. }
    }
}

/// Controls multisampling for a graphics pipeline.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultisampleState {
    /// Number of samples per pixel.
    ///
    /// `1` means that multisampling is disabled.
    pub count: u32 = 1,
    pub mask: u64 = !0,
    pub alpha_to_coverage_enabled: bool = false,
}

impl Default for MultisampleState {
    fn default() -> Self {
        Self { .. }
    }
}

/// Controls the fragment shader and color output stages of a graphics pipeline.
#[derive(Copy, Clone, Debug)]
pub struct FragmentState<'a> {
    pub shader: ShaderEntryPoint<'a>,
    pub multisample: MultisampleState = MultisampleState { .. },
    pub color_targets: &'a [ColorTargetState],
    pub blend_constants: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
}

/// Specifies a pipeline stage.
#[derive(Debug, Clone, Copy)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Geometry,
    Compute,
    TessControl,
    TessEvaluation,
    Mesh,
    Task,
}

impl ShaderStage {
    pub fn to_vk_shader_stage(&self) -> VkShaderStageFlags {
        match self {
            ShaderStage::Vertex => VK_SHADER_STAGE_VERTEX_BIT,
            ShaderStage::Fragment => VK_SHADER_STAGE_FRAGMENT_BIT,
            ShaderStage::Compute => VK_SHADER_STAGE_COMPUTE_BIT,
            ShaderStage::Geometry => VK_SHADER_STAGE_GEOMETRY_BIT,
            ShaderStage::TessControl => VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            ShaderStage::TessEvaluation => VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            ShaderStage::Mesh => VK_SHADER_STAGE_MESH_BIT_EXT,
            ShaderStage::Task => VK_SHADER_STAGE_TASK_BIT_EXT,
        }
    }
}

/// Describes a shader entry point.
#[derive(Debug, Clone, Copy)]
pub struct ShaderEntryPoint<'a> {
    /// SPIR-V code.
    pub code: &'a [u32],
    /// Name of the entry point function in SPIR-V code.
    pub entry_point: &'a str,
}

impl<'a> ShaderEntryPoint<'a> {
    /// Creates a shader entry point descriptor, referencing the SPIR-V byte code and the entry point name.
    pub fn new(code: &'a [u32], entry_point: &'a str) -> Self {
        Self { code, entry_point }
    }
}

/// Pointers in GPU device address space.
///
/// Like `*mut T`, but in device address space.
/// They can be used in shaders, via VK_KHR_buffer_device_address (required).
#[repr(transparent)]
pub struct Ptr<T: ?Sized + 'static> {
    pub raw: VkDeviceAddress,
    pub(crate) _phantom: PhantomData<T>,
}

impl<T: ?Sized + 'static> Ptr<T> {
    pub fn new(raw: VkDeviceAddress) -> Self {
        Ptr { raw, _phantom: PhantomData }
    }
}

impl<T: ?Sized + 'static> fmt::Debug for Ptr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU:{:#016x}", self.raw)
    }
}

impl<T: ?Sized + 'static> Ptr<T> {
    /// Null (invalid) device address.
    pub const NULL: Self = Ptr { raw: 0, _phantom: PhantomData };
}

impl<T: 'static> Ptr<T> {
    pub fn offset(self, offset: usize) -> Self {
        Ptr { raw: self.raw + (offset * size_of::<T>()) as u64, _phantom: PhantomData }
    }
}

impl<T: ?Sized + 'static> Clone for Ptr<T> {
    fn clone(&self) -> Self {
        Ptr { raw: self.raw, _phantom: PhantomData }
    }
}

impl<T: ?Sized + 'static> Copy for Ptr<T> {}

/// Combination of a GPU device address to a buffer and a host pointer to the buffer mapped in the
/// host address space.
#[repr(C)]
pub struct SharedPtr<T: ?Sized + 'static> {
    pub device: Ptr<T>,
    pub host: *mut T,
}

impl<T: ?Sized + 'static> Clone for SharedPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized + 'static> Copy for SharedPtr<T> {}

impl<T: ?Sized + 'static> PartialEq for SharedPtr<T> {
    fn eq(&self, other: &Self) -> bool {
        self.device.raw == other.device.raw && std::ptr::addr_eq(self.host, other.host)
    }
}

impl<T: ?Sized + 'static> Eq for SharedPtr<T> {}

impl<T: ?Sized + 'static> fmt::Debug for SharedPtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedPtr").field("device", &self.device).field("host", &self.host).finish()
    }
}

/// Bindless handle to an image.
// TODO remove mentions of "bindless" which is confusing. Replace with "GPU handle"?
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(C)]
pub struct TextureHandle {
    // Index in the resource descriptor heap.
    pub(crate) index: u32,
    // For compatibility with slang.
    _unused: u32,
}

impl TextureHandle {
    /// Represents an invalid texture handle.
    ///
    /// Using this in a shader is undefined behavior.
    pub const INVALID: Self = TextureHandle { index: u32::MAX, _unused: 0 };

    /// Creates a texture handle from a usize value previously returned by [`to_usize`](Self::to_usize).
    ///
    /// # Note
    ///
    /// This is not marked `unsafe`, but passing index values not returned by `to_usize` may cause undefined behavior (in shaders).
    pub const fn from_usize(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "index must fit in u32");
        TextureHandle { index: index as u32, _unused: 0 }
    }

    /// Converts the storage image handle to a usize value.
    pub const fn to_usize(self) -> usize {
        self.index as usize
    }
}

/// Bindless handle to a storage image.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(C)]
pub struct StorageImageHandle {
    // Index in the resource descriptor heap.
    pub(crate) index: u32,
    // For compatibility with slang.
    _unused: u32,
}

impl StorageImageHandle {
    /// Represents an invalid storage image handle.
    ///
    /// Using this in a shader is undefined behavior.
    pub const INVALID: Self = StorageImageHandle { index: u32::MAX, _unused: 0 };

    /// Creates a storage image handle from a usize value previously returned by [`to_usize`](Self::to_usize).
    ///
    /// # Note
    ///
    /// This is not marked `unsafe`, but passing index values not returned by `to_usize` may cause undefined behavior (in shaders).
    pub const fn from_usize(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "index must fit in u32");
        StorageImageHandle { index: index as u32, _unused: 0 }
    }

    /// Converts the storage image handle to a usize value.
    pub const fn to_usize(self) -> usize {
        self.index as usize
    }
}

/// Bindless handle to a sampler.
#[derive(Default, Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(C)]
pub struct SamplerHandle {
    // Index in the sampler descriptor heap.
    pub(crate) index: u32,
    // For compatibility with slang.
    _unused: u32,
}

impl SamplerHandle {
    /// Represents an invalid sampler.
    ///
    /// Using this in a shader is undefined behavior.
    pub const INVALID: Self = SamplerHandle { index: u32::MAX, _unused: 0 };

    pub const fn from_usize(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "index must fit in u32");
        SamplerHandle { index: index as u32, _unused: 0 }
    }

    pub const fn to_usize(self) -> usize {
        self.index as usize
    }
}

/// Typedefs for compatibility with slang reflection generated by shadertool.
#[allow(non_camel_case_types)]
pub mod shader_types {
    pub type float = f32;
    pub type vec2f = math::Vec2;
    pub type vec3f = math::Vec3;
    pub type vec4f = math::Vec4;
    pub type int = i32;
    pub type vec2i = math::IVec2;
    pub type vec3i = math::IVec3;
    pub type vec4i = math::IVec4;
    pub type uint = u32;
    pub type vec2u = math::UVec2;
    pub type vec3u = math::UVec3;
    pub type vec4u = math::UVec4;
    pub type uint8_t = u8;
    pub type vec2u8 = math::U8Vec2;
    pub type vec3u8 = math::U8Vec3;
    pub type vec4u8 = math::U8Vec4;
    pub type int8_t = i8;
    pub type vec2i8 = math::I8Vec2;
    pub type vec3i8 = math::I8Vec3;
    pub type vec4i8 = math::I8Vec4;
    pub type uint16_t = u16;
    pub type vec2u16 = math::U16Vec2;
    pub type vec3u16 = math::U16Vec3;
    pub type vec4u16 = math::U16Vec4;
    pub type int16_t = i16;
    pub type vec2i16 = math::I16Vec2;
    pub type vec3i16 = math::I16Vec3;
    pub type vec4i16 = math::I16Vec4;
    pub type mat3x3f = math::Mat3;
    pub type mat4x4f = math::Mat4;
}

//--------------------------------------------------------------------------------------------------

pub trait DescriptorMapping {
    fn get_descriptor_mapping_info() -> &'static VkShaderDescriptorSetAndBindingMappingInfoEXT;
}
