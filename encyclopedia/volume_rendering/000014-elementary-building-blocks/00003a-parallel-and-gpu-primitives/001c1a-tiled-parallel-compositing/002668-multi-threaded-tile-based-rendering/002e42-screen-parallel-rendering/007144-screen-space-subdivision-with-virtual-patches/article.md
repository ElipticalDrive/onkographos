# Screen-space Subdivision with Virtual Patches

Also called: Buffered Pixel-planes, Virtual Pixel Approach

## Overview
Screen-space subdivision with virtual patches is a parallel rendering scheme that divides the screen into small, disjoint 128x128-pixel regions (patches) processed simultaneously by independent SIMD engines called Renderers [S1, unofficial]. It differs from previous work using a single large computing surface of SIMD processors operating on the entire screen space by using multiple small engines for flexible mapping and cost/performance trading [S1, unofficial]. It builds on [Screen Parallel Rendering](5725-screen-parallel-rendering.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of transformed 3D primitives and the target screen resolution (e.g., 1280x1024 pixels) [S1, unofficial].
*   **Output:** A fully rendered image stored in the Frame Buffer [S1, unofficial].

**Data Structures:**
*   **Bins:** An array of lists, one per patch, storing references to primitives that overlap the corresponding screen region [S1, unofficial].
*   **Backing Store:** Secondary VRAM storage used to persist pixel color values after a Renderer finishes a patch [S1, unofficial].
*   **On-chip Pixel Memory:** Fast SRAM (~200 bits per pixel processor) associated with each Renderer, holding the active patch's Z-buffer and color buffer [S1, unofficial].
*   **Frame Buffer:** Double-buffered conventional VRAM that drives the display refresh [S1, unofficial].

**Numbered Steps:**
1.  **Binning:** Sort transformed primitives into bins corresponding to each 128x128 patch-sized region of screen space [S1, unofficial]. Primitives falling into multiple regions are placed into the bins for all such regions [S1, unofficial].
2.  **Assignment:** Assign all available Renderers to patches on the screen and dispatch primitives from their corresponding bins to these Renderers [S1, unofficial].
3.  **Rendering:** Each Renderer processes its assigned patch using on-chip pixel processors [S1, unofficial].
4.  **Context Switch:** When a Renderer completes a patch, it discards its Z-buffer and all other pixel values besides colors [S1, unofficial]. It transfers pixel color values from on-chip pixel memory to the backing store [S1, unofficial].
5.  **Reassignment:** The Renderer is assigned to the next patch to be processed [S1, unofficial]. Patches are processed in raster order [S1, unofficial].
6.  **Final Transfer:** After the entire image is rendered, transfer each region from the backing store in a block to the double-buffered display memory in the Frame Buffer [S1, unofficial].

**Parameters and Formulas:**
*   Patch size: 128x128 pixels [S1, unofficial].
*   Display resolution: 1280x1024 pixels [S1, unofficial].
*   Number of patches: $N = (W / 128) \times (H / 128)$, yielding 80 patches for a 1280x1024 display ($10 \times 8 = 80$) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
PATCH_W = 128
PATCH_H = 128
SCREEN_W = 1280
SCREEN_H = 1024
PATCHES_X = SCREEN_W // PATCH_W  # 10
PATCHES_Y = SCREEN_H // PATCH_H # 8
TOTAL_PATCHES = PATCHES_X * PATCHES_Y # 80

# Data Structures
bins = [[] for _ in range(TOTAL_PATCHES)]
backing_store = [None] * TOTAL_PATCHES
frame_buffer = [[None] * SCREEN_W for _ in range(SCREEN_H)]

def bin_primitives(primitives):
    for prim in primitives:
        min_x, max_x, min_y, max_y = prim.bbox  # Screen-space bounding box [G]
        start_px = max(0, min_x // PATCH_W)
        end_px = min(PATCHES_X - 1, max_x // PATCH_W)
        start_py = max(0, min_y // PATCH_H)
        end_py = min(PATCHES_Y - 1, max_y // PATCH_H)
        for py in range(start_py, end_py + 1):
            for px in range(start_px, end_px + 1):
                bins[py * PATCHES_X + px].append(prim)

def process_patch(patch_id):
    primitives = bins[patch_id]
    # Initialize on-chip memory for this patch
    z_buffer = [[float('inf')] * PATCH_W for _ in range(PATCH_H)]
    color_buffer = [[(0, 0, 0)] * PATCH_W for _ in range(PATCH_H)]
    # Rasterize primitives into on-chip buffers [G]
    for prim in primitives:
        # Rasterize primitive into z_buffer and color_buffer [G]
        pass
    # Save results to backing store
    backing_store[patch_id] = color_buffer
    # Discard Z-buffer and on-chip color buffer to free resources

def render_scene(primitives, num_renderers):
    bin_primitives(primitives)
    patch_queue = list(range(TOTAL_PATCHES))
    active_patches = []
    # Assign initial patches to renderers
    for i in range(min(num_renderers, len(patch_queue))):
        pid = patch_queue.pop(0)
        process_patch(pid)
        active_patches.append(pid)
    # Process remaining patches as renderers become free
    while patch_queue:
        active_patches.pop(0)  # Renderer finishes current patch
        if patch_queue:
            next_pid = patch_queue.pop(0)
            process_patch(next_pid)
            active_patches.append(next_pid)
    # Final transfer to frame buffer
    for pid in range(TOTAL_PATCHES):
        py = pid // PATCHES_X
        px = pid % PATCHES_X
        for y in range(PATCH_H):
            for x in range(PATCH_W):
                frame_buffer[py * PATCH_H + y][px * PATCH_W + x] = backing_store[pid][y][x]
```

**Edge Cases and Pitfalls:**
*   **Primitive Overlap:** Primitives falling into more than one region must be processed multiple times, which reduces actual performance compared to raw performance [S1, unofficial].
*   **Context Switch Overhead:** Switching between patches incurs a context switch time of ~0.4 msec, which is the time to render about 100 primitives [S1, unofficial]. This overhead can be fully overlapped with pixel processing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering into a window of arbitrary size incurs only a linear time penalty [S1, unofficial].
*   **Performance Metrics:** A single Renderer achieves a raw performance of ~150,000 Phong-shaded triangles per second [S1, unofficial]. Simulated actual performance drops to ~100,000 triangles/sec due to redundant multi-patch processing [S1, unofficial]. Graphics Processors (GPs) are estimated at ~30,000 Phong-shaded triangles per second [S1, unofficial].
*   **Scalability:** The system permits cost/performance to be traded nearly linearly by adding or removing small rendering units [S1, unofficial].
*   **Strengths:** Modular architecture, flexible mapping of virtual pixel spaces, and efficient utilization of multiple independent SIMD engines [S1, unofficial].
*   **Limitations:** Performance reduction from redundant processing of primitives spanning multiple patches, plus context switch overhead [S1, unofficial].

## Background
This scheme was developed for the PxplS system, a heterogeneous multiprocessor graphics architecture [S1, unofficial]. It extends earlier "buffered" Pixel-planes concepts by introducing flexible mapping of small virtual pixel spaces onto the screen space [S1, unofficial]. The design targets workstation cabinets with standard power requirements, driving a 1280x1024 display at >60Hz and updating full scene images at >20 frames/second [S1, unofficial].

## Sources
[S1] DTIC ADA208089: A Heterogeneous Multiprocessor Graphics System Using Processor-Enhanced Memories, https://archive.org/details/DTIC_ADA208089, fetched 2026-10-26 (unofficial)
