# Compute Shader Render Pass

Also called: Compute Shader Pass

## Overview
A compute shader render pass dispatches a compute shader to process data in parallel on the GPU, writing results directly to storage buffers or images while explicitly managing resource layouts and synchronization [S1, unofficial]. It solves the problem of performing custom parallel computations (such as sorting, buffer initialization, or custom projections) without relying on the fixed-function graphics pipeline [S1, unofficial].

## How it works
The method binds a compute pipeline to storage buffers, pushes screen dimensions as constants, transitions image layouts for compute access, dispatches workgroups, and transitions the image back for presentation or GUI rendering [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** A compute pipeline (`renderPipeline`), descriptor sets binding storage buffers, push constants containing screen dimensions (`uint32_t[2]`), and a target swapchain image [S1, unofficial].
*   **Outputs:** Updated storage buffers or image contents after compute execution [S1, unofficial].

**Data Structures:**
*   **Descriptor Sets:** Map storage buffers to shader stages at specific indices (e.g., indices `{0, currentImageIndex}`) [S1, unofficial].
*   **Push Constants:** Hold a `uint32_t[2]` array containing the width and height of the target resolution [S1, unofficial].
*   **Image Layouts:** Track GPU access permissions, transitioning between `eUndefined`, `eGeneral`, `eColorAttachmentOptimal`, and `ePresentSrcKHR` [S1, unofficial].

**Steps:**
1.  Bind `renderPipeline` with descriptor set indices `{0, currentImageIndex}` [S1, unofficial].
2.  Push width and height as `uint32_t[2]` constants [S1, unofficial].
3.  Transition the swapchain image layout from `eUndefined` to `eGeneral` to allow compute shader access [S1, unofficial].
4.  Dispatch the compute shader with workgroup counts calculated to cover the screen resolution [S1, unofficial].
5.  Transition the image layout to `eColorAttachmentOptimal` if a GUI is enabled, otherwise transition directly to `ePresentSrcKHR` [S1, unofficial].
6.  If the GUI is enabled, draw the GUI overlay, then transition the image layout from `eColorAttachmentOptimal` back to `ePresentSrcKHR` [S1, unofficial].

**Formulas:**
The number of workgroups required to cover the screen resolution is calculated using ceiling division:
$$
W_x = \left\lceil \frac{\text{width}}{16} \right\rceil = \frac{\text{width} + 15}{16}, \quad W_y = \left\lceil \frac{\text{height}}{16} \right\rceil = \frac{\text{height} + 15}{16}
$$
where $W_x$ and $W_y$ are the workgroup counts in the X and Y dimensions, and 16 is the standard thread group size [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_shader_render_pass(render_pipeline, descriptor_sets, width, height, image, gui_enabled):
    # 1. Bind pipeline and descriptor sets
    bind_pipeline(render_pipeline)  # [G] Standard graphics API call
    bind_descriptor_sets(descriptor_sets, {0: current_image_index})  # [G] Standard graphics API call

    # 2. Push dimensions as constants
    push_constants_uint32_array([width, height])  # [G] Standard graphics API call

    # 3. Transition image layout for compute access
    transition_image_layout(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL)  # [G] Standard graphics API call

    # 4. Dispatch compute workgroups (16x16 threads per group)
    workgroup_x = (width + 15) // 16
    workgroup_y = (height + 15) // 16
    dispatch_compute(workgroup_x, workgroup_y, 1)  # [G] Standard graphics API call

    # 5. Transition image layout for presentation or GUI
    if gui_enabled:
        transition_image_layout(image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)  # [G] Standard graphics API call
        draw_gui_overlay()  # [G] Standard graphics API call
        transition_image_layout(image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)  # [G] Standard graphics API call
    else:
        transition_image_layout(image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)  # [G] Standard graphics API call

# Standard helper definitions (marked [G] as standard graphics API operations)
def bind_pipeline(pipeline): pass  # [G] Standard graphics API call
def bind_descriptor_sets(descriptor_sets, indices): pass  # [G] Standard graphics API call
def push_constants_uint32_array(data): pass  # [G] Standard graphics API call
def transition_image_layout(image, old_layout, new_layout): pass  # [G] Standard graphics API call
def dispatch_compute(x, y, z): pass  # [G] Standard graphics API call
def draw_gui_overlay(): pass  # [G] Standard graphics API call
```

**Parameters:**
*   **Workgroup Size:** 16 threads per dimension (16x16x1) [S1, unofficial].
*   **Push Constant Size:** 8 bytes for `uint32_t[2]` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Layout Transitions:** Failing to transition the image to `eGeneral` before dispatch causes undefined behavior or pipeline stalls [S1, unofficial].
*   **GUI Synchronization:** Drawing a GUI requires an intermediate `eColorAttachmentOptimal` layout transition, adding overhead if the GUI is disabled [S1, unofficial].
*   **Thread Group Alignment:** The ceiling division formula ensures all pixels are covered, but may launch extra workgroups that must be guarded against out-of-bounds memory access [G].

## Subtopics

### [Atomic Depth-Color Packing for Point Clouds](10206-atomic-depth-color-packing-for-point-clouds.md)
This method renders point clouds by replacing the standard graphics pipeline's `GL_POINTS` primitive with a compute shader that writes directly into a custom interleaved depth and color buffer using 64-bit atomic operations. It resolves visibility and color simultaneously by packing linear depth and RGB color into a single 64-bit integer, allowing a single `atomicMin` instruction to select the closest point for each pixel. Unlike hardware pipelines that suffer from depth precision loss due to hyperbolic transformations, this approach uses linear depth directly, and unlike previous compute-based methods that use busy-loops or lack thread safety, it provides a robust, high-performance alternative.

### [Buffer Reset](10360-buffer-reset.md)
Buffer Reset is a compute shader primitive used to reset a buffer to a specific value. It builds on [Compute Shader Render Pass](3658-compute-shader-render-pass.md) and is cited for bulk buffer initialization.

### Overlapped Compute-Render Scheduling
A double-buffering strategy to systematically overlap compute (LOD calculation, vertex assembly) and rendering passes by swapping front and back buffers between frames [S2].
*   **Step:** Frame N: CPU submits command buffer encoding compute passes for LOD calculation and vertex assembly, writing results into the back buffer [S2]. Frame N: CPU submits second command buffer encoding a render pass, drawing the terrain mesh using the front buffer (prepared in the previous frame) [S2]. Synchronization is implicitly handled by the WebGPU queue, guaranteeing commands are executed in submission order [S2]. Results of compute work from frame N are consumed by render pass of frame N+1 after swapping buffer roles [S2].
*   **Layout:** Two sets of resources are allocated: vertex buffers and indirect draw buffers, functioning as a front buffer and a back buffer [S2].
*   **Pitfall:** Introduces a one-frame latency (about 16.7 ms), which is considered negligible for interactive terrain navigation [S2].
*   **Performance:** Improves effective frame rate by approximately 11% compared to a serial execution model, measured in experimental scenarios [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources for the base method [S1, unofficial]. The overlapped variant improves effective frame rate by approximately 11% compared to a serial execution model [S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. Requires storage for descriptor sets, push constants, and target image/buffers [S1, unofficial].
*   **Measured Performance:** The overlapped variant achieves 59.7 FPS on SRTM30m and NASADEM datasets, compared to 37.2 FPS for a serial WebGL 2.0 scheme [S2].
*   **Strengths:** Explicit layout control; supports custom parallel workloads; avoids fixed-function pipeline limitations [S1, unofficial].
*   **Limitations:** Requires manual synchronization and layout management; GUI overlay adds layout transition overhead [S1, unofficial].
*   **When to Use:** Custom GPU data processing, buffer initialization, or rendering pipelines requiring explicit compute dispatch control [S1, unofficial].
*   **When Not to Use:** Standard rasterization tasks where the fixed-function pipeline is sufficient and faster [G].

## Background
The method originates from Vulkan compute shader implementations for Gaussian Splatting and data sorting [S1, unofficial]. It addresses the need for explicit GPU resource management and custom parallel execution paths [S1, unofficial]. The overlapped scheduling variant was developed for large-scale terrain rendering using WebGPU to hide compute latency behind rendering [S2].

## Sources
[S1] Show HN: 3DGS.cpp – performant, cross platform Gaussian Splatting with Vulkan, https://github.com/shg8/3DGS.cpp, fetched 2026-10-26 (unofficial)
[S2] Efficient Parsing and Rendering of Large-Scale Terrain Data Based on WebGPU, https://doi.org/10.1145/3844212.3844228, fetched 2026-11-02
