# Shared Memory Per-Pixel Occlusion Testing
Also called: Shared Memory Occlusion Testing
## Overview
This method accelerates volume rendering by using shared memory bits to track per-pixel occlusion states, allowing rays to skip rendering behind already-drawn surfaces [S1, unofficial]. It differs from [Perspective Grid for Primary Rays](22973-perspective-grid-for-primary-rays.md) by explicitly maintaining a per-pixel occlusion buffer in shared memory rather than relying on screen-space grid sampling [G].
## How it works
### Inputs and outputs
- **Input**: A block of primary camera rays, a shared memory buffer for occlusion state, and the current block dimensions $W \times H$ [G].
- **Output**: Rendered image with occluded pixels skipped [G].
### Data structures
- **Shared Memory Occlusion Buffer**: A bit array where each bit corresponds to one pixel in the current block [S1, unofficial].
  - **Layout**: 1 bit per pixel [G].
  - **Size**: $W \times H$ bits, where $W$ and $H$ are the block width and height [G].
  - **Initialization**: All bits set to 0 (unoccluded) at the start of block processing [G].
### Steps
1. Initialize the shared memory occlusion buffer by setting all bits to 0 [G].
2. Iterate through each ray in the block [G].
   a. Trace the ray to find the first opaque surface intersection [G].
   b. If an intersection is found at pixel coordinates $(x, y)$:
      i. Read the bit at index $y \times W + x$ in shared memory [G].
      ii. If the bit is 1, the pixel is already occluded; skip rendering this ray [G].
      iii. If the bit is 0, render the fragment and set the bit at index $y \times W + x$ to 1 [G].
3. Finalize by copying the occlusion state to global memory if subsequent blocks depend on it [G].
### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shared_memory_occlusion_test(block_rays, block_width, block_height, shared_mem_bits):
    # Initialize buffer to 0
    for i in range(block_width * block_height):
        shared_mem_bits[i] = 0
    
    for ray in block_rays:
        # [G] Standard ray traversal to find first opaque surface intersection
        intersection = None
        
        if intersection is not None:
            pixel_x, pixel_y = intersection.screen_coords
            bit_index = pixel_y * block_width + pixel_x
            
            # [G] Atomic read-modify-write to prevent race conditions
            if shared_mem_bits[bit_index] == 0:
                # [G] Standard fragment shading: compute color and write to framebuffer
                shared_mem_bits[bit_index] = 1
```
### Parameters
- **Block Size**: Not given in the sources.
- **Shared Memory Size**: Must accommodate $W \times H$ bits [G].
### Edge cases and pitfalls
- **Precision**: Bit-level operations must be handled carefully to avoid race conditions if multiple threads write to the same bit; atomic bit-set operations are required [G].
- **Boundaries**: Ensure pixel coordinates are within the block bounds to prevent out-of-bounds memory access [G].
- **Degenerate Input**: None specified.
## Subtopics

### [Occlusion List Management](25163-occlusion-list-management.md)
Uses a dynamic linked list of boundary records instead of per-pixel bits, suitable for non-block-based or varying-resolution scenarios [G]. Choose it when occlusion patterns are irregular or when block-based traversal is not used [G].

## Operating characteristics
- **Time Complexity**: $O(1)$ per pixel for occlusion test [G].
- **Memory Complexity**: $O(W \times H)$ bits for shared memory buffer [G].
- **Performance**: Achieves approximately a 25% rendering speedup [S1, unofficial].
- **Strengths**: Fast occlusion testing, low memory overhead [G].
- **Limitations**: Limited to block-based rendering, requires shared memory [G].
- **When to use**: When rendering large scenes with significant occlusion and shared memory is available [G].
- **When not to use**: When occlusion is minimal or shared memory is constrained [G].
## Background
Introduced in community discussions around real-time voxel raytracing, specifically noted by Spacerat in 2008 [S1, unofficial]. Used in voxel-based rendering engines to optimize performance [G].
## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
