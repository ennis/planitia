use crate::device::ActiveSubmission;
use crate::query_pool::QueryPool;
use crate::{
    Buffer, BufferRangeUntyped, BufferUntyped, ColorAttachment, ComputePipeline, DepthStencilAttachment, Device, Image,
    ImageCopyBuffer, ImageCopyView, ImageCreateInfo, Ptr, ShaderReflection, SwapChain, VulkanObject, command_pool,
    query_pool, vkcall,
};
use arrayvec::ArrayVec;
use ash::prelude::VkResult;
use ash::vk::{DeviceAddress, Handle};
use bitflags::bitflags;
use gpu_allocator::MemoryLocation;
use gpu_types::{aspects_for_format, ClearColorValue, Data, ImageAspect, ImageDataLayout, ImageSubresourceLayers, ImageType, ImageUsage, Offset3D, Rect3D, Size3D};
use log::{error, trace};
pub use render::{DrawIndexedIndirectCommand, DrawIndirectCommand, RenderEncoder};
use slotmap::new_key_type;
use std::cell::{BorrowMutError, RefCell, RefMut};
use std::ffi::{CString, c_void};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::atomic::Ordering::Relaxed;
use std::{mem, ptr, slice};
use vulkan::*;

mod blit;
mod render;

union DescriptorBufferOrImage {
    image: VkDescriptorImageInfo,
    buffer: VkDescriptorBufferInfo,
}

bitflags! {
    /// Describes the memory types to invalidate during a barrier operation.
    // Under the hood, these are just VkAccessFlags2 bits
    pub struct BarrierFlags: u64 {
        const STORAGE = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        const TEXTURE = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        const INDIRECT = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        const UNIFORM = VK_ACCESS_2_UNIFORM_READ_BIT;
    }
}

// non-associated consts look better in code

/// Invalidate any cache related to shader storage memory, in preparation for storage reads or writes.
pub const BARRIER_STORAGE: BarrierFlags = BarrierFlags::STORAGE;

/// Invalidate any cache related to texture memory, in preparation for texture reads.
pub const BARRIER_TEXTURE: BarrierFlags = BarrierFlags::TEXTURE;

/// Invalidate any cache related to indirect command data, in preparation for indirect draws or dispatches.
pub const BARRIER_INDIRECT: BarrierFlags = BarrierFlags::INDIRECT;

/// Invalidate any cache related to uniform buffer memory, in preparation for uniform buffer reads.
pub const BARRIER_UNIFORM: BarrierFlags = BarrierFlags::UNIFORM;

/// Describes root parameters for a command.
#[derive(Clone, Copy)]
pub enum PushDataSource<'a, T: Copy + 'static> {
    /// Pass a GPU pointer to root parameters in push data. The shader should expect the pointer at offset 0 in push data.
    Indirect(Ptr<T>),
    /// Pass a GPU pointer to root parameters in push data. The provided data is first uploaded to an internal GPU buffer. The shader should expect the pointer at offset 0 in push data.
    IndirectUpload(&'a T),
    /// Write push data directly, without an extra indirection. The shader should expect the root parameters directly in push data.
    Direct(&'a T),
}

impl<T: Copy + 'static> From<Ptr<T>> for PushDataSource<'_, T> {
    fn from(p: Ptr<T>) -> Self {
        PushDataSource::Indirect(p)
    }
}

impl<'a, T: Copy + 'static> From<&'a T> for PushDataSource<'a, T> {
    fn from(data: &'a T) -> Self {
        PushDataSource::IndirectUpload(data)
    }
}

#[derive(Clone, Copy)]
pub struct ImmediatePushData<'a, T: Copy + 'static>(pub &'a T);

impl<'a, T: Copy + 'static> From<ImmediatePushData<'a, T>> for PushDataSource<'a, T> {
    fn from(data: ImmediatePushData<'a, T>) -> Self {
        PushDataSource::Direct(data.0)
    }
}

/// Buffer into which GPU commands are recorded.
///
/// To submit a command buffer for execution, call [`gpu::submit`](crate::submit).
/// `CommandBuffer` will panic on drop if not submitted this way.
///
/// `CommandBuffer`s should be submitted in the same frame as they were created.
pub struct CommandBuffer {
    // FIXME: the query pool should be created on-demand
    //timestamp_query_pool: VkQueryPool,
    //timestamp_query_count: u32,
    //timestamp_callbacks: Vec<Box<dyn FnOnce(u64) + Send>>,
    /// Current command buffer.
    cmdbuf: VkCommandBuffer,
    submitted: bool,
    /// The index of the frame in which this command buffer was created (and should be recorded).
    frame_index_created: u64,
    // Make this type `!Send`, `!Sync`:
    // * `!Send` because it allocates from the thread-local command pool, and the command buffers must be released to the same command pool
    // * `!Sync` because the command methods allocate from the same thread-local command pool, which is not thread-safe
    _unsync_unsend: PhantomData<*const ()>,
}

impl CommandBuffer {
    /// Creates a command buffer.
    #[inline(never)]
    pub fn new() -> CommandBuffer {
        let device = Device::instance();
        //let timestamp_query_pool = device.get_or_create_timestamp_query_pool();
        let frame_index_created = device.frame_index.load(Relaxed);
        trace!("GPU: create CommandBuffer, frame_index_created={}", frame_index_created);
        let cmdbuf = command_pool::allocate_command_buffer();
        unsafe {
            let info = VkCommandBufferBeginInfo { flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, .. };
            vkcall!(device.fns.BeginCommandBuffer(cmdbuf, &info));
            // setup default dynamic state so validation layers don't complain
            device.fns.CmdSetDepthBiasEnable(cmdbuf, VK_FALSE);
            device.bind_descriptor_heaps(cmdbuf);
        }
        CommandBuffer {
            //timestamp_query_pool,
            //timestamp_query_count: 0,
            //timestamp_callbacks: vec![],
            cmdbuf,
            submitted: false,
            frame_index_created,
            _unsync_unsend: PhantomData,
        }
    }

    /*
    /// Returns the current command buffer, creating a new one if necessary.
    ///
    /// The returned command buffer is ready to record commands.
    pub(crate) fn get_or_create_command_buffer(&mut self) -> VkCommandBuffer {
        if let Some(cb) = self.cmdbuf {
            cb
        } else {
            let cb = self.create_command_buffer_raw();

            // setup default dynamic state so validation layers don't complain
            unsafe {
                let device = Device::instance();
            }

            self.cmdbuf = Some(cb);
            cb
        }
    }*/

    /*
    /// Closes the current command buffer.
    ///
    /// This does nothing if there is no current command buffer.
    pub(crate) fn close_command_buffer(&mut self) {
        Device::instance().raw().end_command_buffer(cb).unwrap();
        if let Some(cb) = self.cmdbuf.take() {
            unsafe {
            }
            self.command_buffers_to_submit.push(cb);
        }
    }*/

    /// Internal function to emit an image memory barrier.
    ///
    /// Mostly used for image layout transitions.
    pub(crate) unsafe fn image_barrier(&mut self, barrier: &VkImageMemoryBarrier2) {
        let device = Device::instance();
        unsafe {
            device.fns.CmdPipelineBarrier2(
                self.cmdbuf,
                &VkDependencyInfo {
                    dependencyFlags: 0,
                    imageMemoryBarrierCount: 1,
                    pImageMemoryBarriers: barrier,
                    bufferMemoryBarrierCount: 0,
                    memoryBarrierCount: 0,
                    ..
                },
            );
        }
    }

    fn set_push_data<T: Data>(&mut self, cmdbuf: VkCommandBuffer, params: PushDataSource<T>) {
        // None of the relevant drivers on desktop care about the actual stages,
        // only if it's graphics, compute, or ray tracing.
        let device = Device::instance();
        unsafe {
            let tmp;
            let address: *const c_void;
            let size: usize;
            match params {
                PushDataSource::Indirect(p) => {
                    // XXX: move p into a stable variable (tmp), don't make the address point
                    //      directly into `p` as it is a temporary.
                    //      Previously this was `address = &p.raw as *const _` and this crashed
                    //      in release because `params` became invalid after the match.
                    //      We could also match `params` by reference, but I find this cleaner.
                    tmp = p.raw;
                    address = &tmp as *const _ as *const c_void;
                    size = size_of::<DeviceAddress>();
                }
                PushDataSource::IndirectUpload(data) => {
                    tmp = gpu::alloc_temp_slice(slice::from_ref(data)).raw;
                    address = &tmp as *const _ as *const c_void;
                    size = size_of::<DeviceAddress>();
                }
                PushDataSource::Direct(data) => {
                    address = data as *const _ as *const c_void;
                    size = size_of::<T>();
                }
            };
            let push_data_info =
                VkPushDataInfoEXT { offset: 0, data: VkHostAddressRangeConstEXT { address, size }, .. };
            device.fns.CmdPushDataEXT(cmdbuf, &push_data_info);
        }
    }

    /// Emits a pipeline barrier.
    ///
    /// The barrier introduces an unconditional execution dependency between all previous
    /// and subsequent commands (equivalent to an ALL_COMMANDS -> ALL_COMMANDS execution dependency
    /// in Vulkan).
    ///
    /// The `flags` specify the memory access types that should be made available to subsequent commands.
    /// You can think of it as a list of caches that should be invalidated as a result
    /// of previous commands.
    ///
    /// The barrier makes all previous writes visible unconditionally (equivalent to
    /// src_access_mask = MEMORY_WRITE).
    pub fn barrier(&mut self, flags: BarrierFlags) {
        let device = Device::instance();
        // This simplified barrier API just includes all previous stages and memory write types
        // in the source scope.
        // NVIDIA: stage execution dependencies seem to be ignored anyway.
        // AMD: this may affect performance, but I'm not sure.
        // TODO: add COLOR_ATTACHMENT & DEPTH_ATTACHMENT to InvalidateFlags
        let global_memory_barrier = VkMemoryBarrier2 {
            srcAccessMask: VK_ACCESS_2_MEMORY_WRITE_BIT,
            dstAccessMask: flags.bits()
                | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                | VK_ACCESS_2_TRANSFER_READ_BIT
                | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            srcStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            dstStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            ..
        };
        unsafe {
            device.fns.CmdPipelineBarrier2(
                self.cmdbuf,
                &VkDependencyInfo {
                    dependencyFlags: Default::default(),
                    memoryBarrierCount: 1,
                    pMemoryBarriers: &global_memory_barrier,
                    ..
                },
            );
        }
    }

    /// Writes values to a buffer.
    ///
    /// # Safety
    ///
    /// TODO not sure why this was made unsafe?
    pub unsafe fn update_buffer(&mut self, buffer: &BufferUntyped, offset: usize, data: &[u8]) {
        let device = Device::instance();
        unsafe {
            device.fns.CmdUpdateBuffer(
                self.cmdbuf,
                buffer.handle(),
                offset as VkDeviceSize,
                data.len() as VkDeviceSize,
                data.as_ptr() as *const c_void,
            );
        }
    }

    // SAFETY: TBD
    pub fn bind_compute_pipeline(&mut self, pipeline: &ComputePipeline) {
        let device = Device::instance();
        unsafe {
            device.fns.CmdBindPipeline(self.cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        }
    }

    /// Dispatches compute work items.
    ///
    /// # Arguments
    ///
    /// * `group_count_x` - Number of workgroups to dispatch in the X dimension.
    /// * `group_count_y` - Number of workgroups to dispatch in the Y dimension.
    /// * `group_count_z` - Number of workgroups to dispatch in the Z dimension.
    /// * `root_params` - Root parameters to bind for the dispatch.
    ///
    pub fn dispatch<'params, T: Copy + 'static>(
        &mut self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
        root_params: impl Into<PushDataSource<'params, T>>,
    ) {
        let device = Device::instance();
        unsafe {
            self.set_push_data(self.cmdbuf, root_params.into());
            device.fns.CmdDispatch(self.cmdbuf, group_count_x, group_count_y, group_count_z);
        }
    }

    /// TODO documentation
    pub fn push_debug_group(&mut self, label: &str) {
        let device = Device::instance();
        unsafe {
            let label = CString::new(label).unwrap();
            device.fns.CmdBeginDebugUtilsLabelEXT(
                self.cmdbuf,
                &VkDebugUtilsLabelEXT { pLabelName: label.as_ptr(), color: [0.0, 0.0, 0.0, 0.0], .. },
            );
        }
    }

    /// TODO documentation
    pub fn pop_debug_group(&mut self) {
        // TODO check that push/pop calls are balanced
        unsafe {
            Device::instance().fns.CmdEndDebugUtilsLabelEXT(self.cmdbuf);
        }
    }

    /// Surrounds a set of commands with a debug group.
    pub fn debug_group(&mut self, label: &str, f: impl FnOnce(&mut Self)) {
        self.push_debug_group(label);
        f(self);
        self.pop_debug_group();
    }

    /// TODO documentation
    pub fn write_timestamp(&mut self, query_pool: &QueryPool, index: u32) {
        assert!((index as usize) < query_pool.size, "query index out of bounds");
        assert!(query_pool.ty == VK_QUERY_TYPE_TIMESTAMP, "query pool type must be TIMESTAMP");
        unsafe {
            Device::instance().fns.CmdWriteTimestamp2(
                self.cmdbuf,
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                query_pool.pool,
                index,
            );
        }
    }

    /// TODO documentation
    pub fn upload_image_data<T: Copy>(&mut self, image: ImageCopyView, size: Size3D, data: &[T]) {
        let staging_buffer = Buffer::from_slice(data);
        self.copy_buffer_to_image(
            ImageCopyBuffer {
                buffer: staging_buffer.as_bytes(),
                layout: ImageDataLayout { offset: 0, texel_row_length: Some(size.width), row_count: Some(size.height) },
            },
            image,
            VkExtent3D { width: size.width, height: size.height, depth: size.depth },
        );
    }

    /*/// TODO documentation
    pub fn create_image_with_data<T: Copy>(
        &mut self,
        create_info: &ImageCreateInfo,
        aspect: ImageAspect,
        data: &[T],
    ) -> Image {
        let mut create_info_with_transfer_dst = create_info.clone();
        create_info_with_transfer_dst.usage |= ImageUsage::TRANSFER_DST;
        let image = Device::instance().create_image(&create_info_with_transfer_dst);
        self.upload_image_data(
            ImageCopyView { image: &image, mip_level: 0, origin: Offset3D::ZERO, aspect },
            Size3D { width: create_info.width, height: create_info.height, depth: create_info.depth },
            data,
        );
        image
    }*/

    /// TODO documentation
    pub fn blit_full_image_top_mip_level(&mut self, src: &Image, dst: &Image) {
        let width = src.width() as i32;
        let height = src.height() as i32;
        self.blit_image(
            &src,
            ImageSubresourceLayers { layer_count: 1, .. },
            Rect3D { min: Offset3D { x: 0, y: 0, z: 0 }, max: Offset3D { x: width, y: height, z: 1 } },
            &dst,
            ImageSubresourceLayers { layer_count: 1, .. },
            Rect3D { min: Offset3D { x: 0, y: 0, z: 0 }, max: Offset3D { x: width, y: height, z: 1 } },
            VK_FILTER_NEAREST,
        );
    }

    pub fn generate_mipmaps(&mut self, image: &Image) {
        let count = image.mip_levels;
        if count == 1 {
            return;
        }
        let mut width = image.width();
        let mut height = image.height();
        for i in 1..count {
            let next_width = width.div_ceil(2).max(1);
            let next_height = height.div_ceil(2).max(1);
            self.blit_image(
                image,
                ImageSubresourceLayers { mip_level: i - 1, .. },
                Rect3D {
                    min: Offset3D { x: 0, y: 0, z: 0 },
                    max: Offset3D { x: width as i32, y: height as i32, z: 1 },
                },
                image,
                ImageSubresourceLayers { mip_level: i, .. },
                Rect3D {
                    min: Offset3D { x: 0, y: 0, z: 0 },
                    max: Offset3D { x: next_width as i32, y: next_height as i32, z: 1 },
                },
                VK_FILTER_LINEAR,
            );
            self.barrier(BarrierFlags::empty());
            width = next_width;
            height = next_height;
        }
    }
}

#[cold]
fn panic_command_buffer_not_submitted() {
    // Do not panic if the thread is already panicking, to avoid masking the original panic message.
    if !std::thread::panicking() {
        panic!("a command buffer was not submitted before being dropped");
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if !self.submitted {
            panic_command_buffer_not_submitted();
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

/// Specifies a timeline semaphore wait operation.
#[derive(Copy, Clone)]
pub struct SyncWait {
    pub semaphore: VkSemaphore,
    pub value: u64,
}

/// Specifies a timeline semaphore signal operation.
#[derive(Copy, Clone)]
pub struct SyncSignal {
    pub semaphore: VkSemaphore,
    pub value: u64,
}

/// Maximum number of timeline semaphore wait or timeline semaphore signal operations that can be submitted in a single call to `sync`.
pub const MAX_SYNC_COUNT: usize = 4;

/// Executes semaphore wait and signal operations on the device.
///
/// # Arguments
/// * `waits` - semaphores to wait for
/// * `signals` - semaphores to signal, once the waits have completed
///
/// # Notes
///
/// The number of waits passed to this function
/// must not exceed `MAX_SYNC_COUNT`. Same with signals.
fn sync(waits: &[SyncWait], signals: &[SyncSignal]) {
    let device = Device::instance();
    // /!\ Lock the device for command submission.
    let submission_state = device.submission_state.lock().unwrap();
    let mut wait_semaphores = [VkSemaphore::null(); MAX_SYNC_COUNT];
    let mut signal_semaphores = [VkSemaphore::null(); MAX_SYNC_COUNT];
    let mut wait_semaphore_values = [0u64; MAX_SYNC_COUNT];
    let mut signal_semaphore_values = [0u64; MAX_SYNC_COUNT];
    let mut wait_semaphore_dst_stages = [0; MAX_SYNC_COUNT];
    for (i, signal) in signals.iter().enumerate() {
        signal_semaphores[i] = signal.semaphore;
        signal_semaphore_values[i] = signal.value;
    }
    for (i, w) in waits.iter().enumerate() {
        wait_semaphore_dst_stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_semaphores[i] = w.semaphore;
        wait_semaphore_values[i] = w.value;
    }
    let timeline_submit_info = VkTimelineSemaphoreSubmitInfo {
        waitSemaphoreValueCount: waits.len() as u32,
        pWaitSemaphoreValues: wait_semaphore_values.as_ptr(),
        signalSemaphoreValueCount: signals.len() as u32,
        pSignalSemaphoreValues: signal_semaphore_values.as_ptr(),
        ..
    };
    let submit_info = VkSubmitInfo {
        pNext: &timeline_submit_info as *const _ as *const c_void,
        waitSemaphoreCount: waits.len() as u32,
        pWaitSemaphores: wait_semaphores.as_ptr(),
        pWaitDstStageMask: wait_semaphore_dst_stages.as_ptr(),
        commandBufferCount: 0,
        pCommandBuffers: ptr::null(),
        signalSemaphoreCount: signals.len() as u32,
        pSignalSemaphores: signal_semaphores.as_ptr(),
        ..
    };
    unsafe {
        //trace!("GPU: QueueSubmit (synchronization)");
        vkcall!(device.fns.QueueSubmit(submission_state.queue, 1, &submit_info, VkFence::null()));
    }
}

/// Waits on the given timeline semaphore until it reaches the given value.
pub fn wait(semaphore: VkSemaphore, value: u64) {
    sync(&[SyncWait { semaphore, value }], &[]);
}

/// Signals the given timeline semaphore with the given value.
///
/// The value is ignored if `semaphore` is a binary semaphore.
pub fn signal(semaphore: VkSemaphore, value: u64) {
    sync(&[], &[SyncSignal { semaphore, value }]);
}

/// Submits the given commands for execution on the GPU.
///
/// This implicitly calls [`flush`](flush) to ensure that all pending commands on the default
/// command buffer are submitted before this command buffer.
#[inline(never)]
pub fn submit(mut cmd: CommandBuffer) {
    // Always submit the default command buffer before user-provided cmdbufs.
    flush();

    let device = Device::instance();

    //----------------------
    // /!\ Lock the device for command submission.
    // This effectively synchronizes submissions on the device.
    //----------------------
    let mut submission_state = device.submission_state.lock().unwrap();

    // checks
    assert!(!cmd.submitted);
    let frame_index_submitted = device.frame_index.load(Relaxed);
    assert_eq!(
        cmd.frame_index_created, frame_index_submitted,
        "a command buffer was submitted in a different frame than the one it was created in"
    );
    trace!(
        "GPU: submit CommandStream, frame_index_created={}, frame_index_submitted={}",
        cmd.frame_index_created, frame_index_submitted
    );

    // flush pending writes
    // TODO not sure that's necessary, the user should emit their own barriers, even across
    //      two different cmdbufs
    cmd.barrier(BarrierFlags::empty());
    // finish recording the command buffer & put it for delayed deletion
    unsafe {
        vkcall!(device.fns.EndCommandBuffer(cmd.cmdbuf));
    }
    command_pool::defer_free_command_buffer(cmd.cmdbuf, frame_index_submitted);

    // submit
    let signal_semaphores = vec![];
    let signal_semaphore_values = vec![];
    let timeline_submit_info = VkTimelineSemaphoreSubmitInfo {
        signalSemaphoreValueCount: signal_semaphore_values.len() as u32,
        pSignalSemaphoreValues: signal_semaphore_values.as_ptr(),
        waitSemaphoreValueCount: 0,
        ..
    };
    let cmdbufs = [cmd.cmdbuf];
    let submit_info = VkSubmitInfo {
        pNext: &timeline_submit_info as *const _ as *const c_void,
        commandBufferCount: 1,
        pCommandBuffers: cmdbufs.as_ptr(),
        signalSemaphoreCount: signal_semaphores.len() as u32,
        pSignalSemaphores: signal_semaphores.as_ptr(),
        waitSemaphoreCount: 0,
        ..
    };
    unsafe {
        // SAFETY: apart from Vulkan handles being valid, Vulkan specifies that access to the
        //         queue object should be externally synchronized, which is realized here by the
        //         lock on submission_state.
        vkcall!(device.fns.QueueSubmit(submission_state.queue, 1, &submit_info, VkFence::null()));
        submission_state.active_submissions.push_back(ActiveSubmission { frame_index: frame_index_submitted });
    };
    cmd.submitted = true;
}

/// Presents the given swap chain image to the screen.
pub fn present(swap_chain: &mut SwapChain, index: usize) {
    // Automatically flush the default command buffer before presenting.
    flush();
    // transition image to PRESENT_SRC
    let image = &swap_chain.images[index];
    let mut cmd = CommandBuffer::new();
    unsafe {
        cmd.image_barrier(&VkImageMemoryBarrier2 {
            srcStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            srcAccessMask: VK_ACCESS_2_MEMORY_WRITE_BIT,
            dstStageMask: VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            dstAccessMask: VK_ACCESS_2_NONE,
            oldLayout: VK_IMAGE_LAYOUT_GENERAL,
            newLayout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            image: image.image.handle,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: VK_REMAINING_MIP_LEVELS,
                baseArrayLayer: 0,
                layerCount: VK_REMAINING_ARRAY_LAYERS,
            },
            ..
        });
    }
    submit(cmd);

    // NOTE: submission state is unlocked here, so it's possible that another thread submits
    //       commands to the image that was transitioned to PRESENT layout before we present it.
    //       This is up to the caller to avoid doing that.
    let device = Device::instance();
    signal(image.render_finished, 0);
    unsafe {
        let submission_state = device.submission_state.lock().unwrap();
        let present_info = VkPresentInfoKHR {
            waitSemaphoreCount: 1,
            pWaitSemaphores: &image.render_finished,
            swapchainCount: 1,
            pSwapchains: &swap_chain.handle,
            pImageIndices: &[index as u32] as *const u32,
            pResults: ptr::null_mut(),
            ..
        };
        vkcall!(device.fns.QueuePresentKHR(submission_state.queue, &present_info));
    }
}

// TODO is this safe with multiple threads?
thread_local! {
    static DEFAULT_COMMAND_BUFFER: RefCell<Option<CommandBuffer>> = const { RefCell::new(None) };
}

/// Runs the closure with a reference to the default command buffer for the current thread.
///
/// If no default cmdbuf exists currently (e.g. after [`take_cmdbuf`]), a new one is created.
#[inline]
pub fn with_cmdbuf<R>(f: impl FnOnce(&mut CommandBuffer) -> R) -> R {
    // This has better codegen than calling `f` inside `with`.
    let cmdbuf = DEFAULT_COMMAND_BUFFER.with(|cmdbuf| cmdbuf as *const RefCell<Option<CommandBuffer>>);
    // SAFETY: `cmdbuf` has 'static lifetime (at least within this thread), and we keep it in this thread.
    unsafe {
        let mut cb = (*cmdbuf).borrow_mut();
        let cb = cb.get_or_insert_with(|| CommandBuffer::new());
        f(cb)
    }
}

/// Takes the default command buffer for the current thread.
pub(crate) fn take_cmdbuf() -> Option<CommandBuffer> {
    DEFAULT_COMMAND_BUFFER.take()
}

/// Dispatches compute work items.
///
/// This uses the default command buffer.
///
/// # Arguments
///
/// * `group_count_x` - Number of workgroups to dispatch in the X dimension.
/// * `group_count_y` - Number of workgroups to dispatch in the Y dimension.
/// * `group_count_z` - Number of workgroups to dispatch in the Z dimension.
/// * `root_params` - Root parameters to bind for the dispatch.
pub fn dispatch<'params, T: Copy + 'static>(
    pipeline: &ComputePipeline,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
    root_params: impl Into<PushDataSource<'params, T>>,
) {
    with_cmdbuf(|cb| {
        cb.bind_compute_pipeline(pipeline);
        cb.dispatch(group_count_x, group_count_y, group_count_z, root_params);
    });
}

/// Encodes a render pass on the default command buffer.
pub fn render(
    color_attachments: &[ColorAttachment],
    depth_stencil_attachment: Option<DepthStencilAttachment>,
    encoder_fn: impl FnOnce(&mut RenderEncoder),
) {
    with_cmdbuf(|cb| {
        let mut encoder = cb.begin_rendering(color_attachments, depth_stencil_attachment);
        encoder_fn(&mut encoder);
        encoder.finish();
    });
}

/// Starts a debug group on the default command buffer.
#[inline(never)]
pub fn push_debug_group(label: &str) {
    with_cmdbuf(|cb| {
        cb.push_debug_group(label);
    });
}

/// Ends a debug group on the default command buffer.
#[inline(never)]
pub fn pop_debug_group() {
    with_cmdbuf(|cb| {
        cb.pop_debug_group();
    });
}

/// Defines a barrier ordering memory transactions.
///
/// `barrier` ensures that memory writes issued prior to this barrier
/// are visible to operations of the kind specified in `flags` after this barrier.
///
/// # Implementation details
///
/// This calls `vkCmdPipelineBarrier`, with an `ALL_COMMANDS -> ALL_COMMANDS` execution dependency
/// and a single memory barrier.
/// All previous writes are made visible unconditionally (i.e. `srcAccessMask = MEMORY_WRITE`).
/// `flags` define which memory access types are concerned for subsequent command (it determines `dstAccessMask`).
#[inline(never)]
pub fn barrier(flags: BarrierFlags) {
    with_cmdbuf(|cb| {
        cb.barrier(flags);
    });
}

#[inline(never)]
pub fn update_buffer(buffer: &BufferUntyped, offset: usize, data: &[u8]) {
    with_cmdbuf(|cb| {
        unsafe {
            // TODO figure out why we needed unsafe here
            cb.update_buffer(buffer, offset, data);
        }
    });
}

#[inline(never)]
pub fn upload_image_data<T: Copy>(image: ImageCopyView, size: Size3D, data: &[T]) {
    with_cmdbuf(|cb| {
        cb.upload_image_data(image, size, data);
    });
}

pub fn create_image_2d(format: VkFormat, width: u32, height: u32) -> Image {
    let aspects = aspects_for_format(format);
    let usage = ImageUsage::SAMPLED
        | ImageUsage::STORAGE
        | if (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0 {
            ImageUsage::DEPTH_STENCIL_ATTACHMENT
        } else {
            ImageUsage::COLOR_ATTACHMENT
        };
    let create_info = ImageCreateInfo {
        memory_location: MemoryLocation::GpuOnly,
        format,
        width,
        height,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        usage,
        type_: ImageType::Image2D,
        samples: 0,
    };
    Image::new(create_info)
}

pub fn create_image_with_data<T: Copy>(create_info: &ImageCreateInfo, aspect: ImageAspect, data: &[T]) -> Image {
    let image = Image::new(*create_info);
    upload_image_data(
        ImageCopyView { image: &image, mip_level: 0, origin: Offset3D::ZERO, aspect },
        Size3D { width: create_info.width, height: create_info.height, depth: create_info.depth },
        data,
    );
    image
}

/// Blits the top-level mipmap of the source image to the destination image.
#[inline(never)]
pub fn blit_full_image_top_mip_level(src: &Image, dst: &Image) {
    with_cmdbuf(|cb| {
        cb.blit_full_image_top_mip_level(src, dst);
    });
}

#[inline(never)]
pub fn fill_buffer(range: &BufferRangeUntyped, data: u32) {
    with_cmdbuf(|cb| {
        cb.fill_buffer(range, data);
    });
}

#[inline(never)]
pub fn clear_image(image: &Image, clear_color_value: ClearColorValue) {
    with_cmdbuf(|cb| {
        cb.clear_image(image, clear_color_value);
    });
}

pub fn clear_image_float(image: &Image, color: [f32; 4]) {
    clear_image(image, ClearColorValue::Float(color));
}

pub fn clear_image_uint(image: &Image, color: [u32; 4]) {
    clear_image(image, ClearColorValue::Uint(color));
}

pub fn clear_image_int(image: &Image, color: [i32; 4]) {
    clear_image(image, ClearColorValue::Int(color));
}

#[inline(never)]
pub fn clear_depth_image(image: &Image, depth: f32) {
    with_cmdbuf(|cb| {
        cb.clear_depth_image(image, depth);
    });
}

#[inline(never)]
pub fn copy_image_to_image(source: ImageCopyView<'_>, destination: ImageCopyView<'_>, copy_size: VkExtent3D) {
    with_cmdbuf(|cb| {
        cb.copy_image_to_image(source, destination, copy_size);
    });
}

/// Copies data from one buffer to another.
#[inline(never)]
pub fn copy_buffer(source: &BufferUntyped, src_offset: u64, destination: &BufferUntyped, dst_offset: u64, size: u64) {
    with_cmdbuf(|cb| {
        cb.copy_buffer(source, src_offset, destination, dst_offset, size);
    });
}

/// Copies data from a buffer to an image.
///
/// TODO copy to layer other than 0
#[inline(never)]
pub fn copy_buffer_to_image(source: ImageCopyBuffer<'_>, destination: ImageCopyView<'_>, copy_size: VkExtent3D) {
    with_cmdbuf(|cb| {
        cb.copy_buffer_to_image(source, destination, copy_size);
    });
}

/// Copies data from an image to a buffer.
#[inline(never)]
pub fn copy_image_to_buffer(source: ImageCopyView<'_>, destination: ImageCopyBuffer<'_>, copy_size: Size3D) {
    with_cmdbuf(|cb| {
        cb.copy_image_to_buffer(source, destination, copy_size);
    });
}

#[inline(never)]
pub fn create_image_with_mip_maps_u8(
    format: VkFormat,
    width: u32,
    height: u32,
    aspect: ImageAspect,
    data: &[u8],
) -> Image {
    let mip_levels = gpu::mip_level_count(width, height);
    let create_info = ImageCreateInfo {
        memory_location: MemoryLocation::GpuOnly,
        format,
        width,
        height,
        depth: 1,
        mip_levels,
        array_layers: 1,
        usage: ImageUsage::SAMPLED,
        type_: ImageType::Image2D,
        samples: 0,
    };
    let image = create_image_with_data(&create_info, aspect, data);
    with_cmdbuf(|cb| {
        cb.generate_mipmaps(&image);
        image
    })
}

pub fn create_image_with_mip_maps<T: Copy>(
    format: VkFormat,
    width: u32,
    height: u32,
    aspect: ImageAspect,
    data: &[T],
) -> Image {
    create_image_with_mip_maps_u8(format, width, height, aspect, unsafe { crate::as_u8_slice(data) })
}

#[inline(never)]
pub fn blit_image(
    src: &Image,
    src_subresource: ImageSubresourceLayers,
    src_region: Rect3D,
    dst: &Image,
    dst_subresource: ImageSubresourceLayers,
    dst_region: Rect3D,
    filter: VkFilter,
) {
    with_cmdbuf(|cb| {
        cb.blit_image(src, src_subresource, src_region, dst, dst_subresource, dst_region, filter);
    });
}

/// Submits commands in the default command buffer for execution on the GPU.
#[inline(never)]
pub fn flush() {
    if let Some(cb) = take_cmdbuf() {
        submit(cb)
    }
}

/// Writes a timestamp.
#[inline(never)]
pub fn write_timestamp(query_pool: &QueryPool, index: u32) {
    with_cmdbuf(|cb| cb.write_timestamp(query_pool, index));
}
