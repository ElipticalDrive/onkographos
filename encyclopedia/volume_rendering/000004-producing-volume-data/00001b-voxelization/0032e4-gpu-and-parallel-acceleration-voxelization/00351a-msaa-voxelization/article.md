# MSAA Voxelization

Also called: 8xMSAA Voxelization, Conservative Raster via MSAA, Conservative Rasterization with MSAA render target, Multi-Sampling Anti-Aliasing Voxelization

## Overview
MSAA Voxelization is a GPU-based technique that approximates conservative rasterization by leveraging Multi-Sampling Anti-Aliasing (MSAA) hardware to determine primitive coverage, thereby avoiding the computational overhead of explicit edge expansion in the Geometry Shader [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of primitives to be voxelized [S1, unofficial].
*   **Output:** Voxel data (occupancy flags or color) written to a render target or buffer [S1, unofficial].

**Data Structures:**
*   **MSAA Render Target:** A render target texture configured with an MSAA sample count (typically 8x) [S1, unofficial].
*   **Voxel Grid:** Layout details are not given in the sources.

**Numbered Steps:**
1.  **Configure Rasterizer State:** Enable MSAA with a sample count of 8 [S1, unofficial].
2.  **Bind Render Target:** Bind an MSAA-capable render target to the Output Merger stage [S1, unofficial]. Alternatively, on DirectX 11.1+ hardware, use Forced Sample Count to enable MSAA rasterization without binding an MSAA render target [S1, unofficial].
3.  **Rasterize Primitives:** Issue draw calls for the primitives [S1, unofficial].
4.  **Pixel Shader Invocation:** The pixel shader is invoked exactly once per pixel if any of the 8 subsamples are covered by the primitive [S1, unofficial].
5.  **Voxel Write:** Inside the pixel shader, write voxel data for the covered primitive, relying on the subsample coverage to determine inclusion [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **MSAA Sample Count:** 8x is the standard value cited, providing sufficient spacing to approximate conservative rasterization [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Holes:** Primitives that lie strictly between subsamples may not trigger the pixel shader, resulting in holes in the voxel grid [S1, unofficial].
*   **Mitigation:** Ensure the voxel grid resolution is high enough relative to the size of the voxelized primitives so that primitives are unlikely to fall entirely between subsamples [S1, unofficial].
*   **Memory:** Binding an MSAA render target slightly increases video memory cost [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Setup phase (driver-specific; sources do not provide exact API calls)
rasterizer_state.sample_count = 8
output_merger.bind_render_target(msaa_render_target)

# Rendering phase
for primitive in primitives:
    # [G] Standard GPU draw call dispatch
    dispatch_draw(primitive)

# Pixel shader logic (invoked once per pixel if any subsample is covered)
def pixel_shader(screen_pos):
    # [G] Standard screen-to-voxel coordinate mapping
    voxel_pos = transform_screen_to_voxel(screen_pos)
    # [G] Standard voxel buffer write operation
    voxel_buffer[voxel_pos] = 1
```

## Subtopics

### Conservative Rasterization via Edge Expansion
The traditional alternative that expands primitive edges in the Geometry Shader [S1, unofficial]. It consumes many GPU cycles and requires primitive-voxel intersection tests to remove redundant voxels [S1, unofficial]. Choose it when exact conservative coverage is required and hardware MSAA approximation is insufficient [S1, unofficial]. See [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md).

### Hardware Conservative Rasterization
Native support introduced in NVIDIA Maxwell architecture and later [S1, unofficial]. It is the recommended approach for Maxwell or higher architectures, replacing the MSAA approximation [S1, unofficial]. Choose it on Maxwell or higher architectures [S1, unofficial]. See [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md).

## Operating characteristics
*   **Invocation Count:** The pixel shader is invoked once per covered pixel, regardless of the number of subsamples covered [S1, unofficial].
*   **Memory Complexity:** Slightly increases video memory cost when binding an MSAA render target [S1, unofficial].
*   **Performance:** On hardware prior to Maxwell architecture, this method is reasonable and efficient for most cases due to the simplified Geometry Shader and lack of extra pixel shader calls [S1, unofficial].
*   **Strengths:** Simplifies the Geometry Shader; eliminates the need for primitive-voxel intersection tests to remove redundant voxels; no extra pixel shader calls compared to standard rasterization [S1, unofficial].
*   **Limitations:** It is an approximation, not genuine conservative rasterization; prone to holes if primitives are small relative to subsample spacing; requires MSAA render target or specific driver support [S1, unofficial].
*   **When to use:** Recommended for GPU architectures prior to Maxwell [S1, unofficial].
*   **When not to use:** On Maxwell or higher architectures, where official conservative rasterization functions should be used instead [S1, unofficial].

## Background
MSAA Voxelization was described as a practical solution for GPU voxelization in the context of avoiding the high cost of manual conservative rasterization implementation via Geometry Shader edge expansion [S1, unofficial]. It relies on the existing MSAA hardware capabilities to approximate the coverage behavior needed for robust voxelization [S1, unofficial]. The technique is discussed in NVIDIA's Basics of GPU Voxelization documentation [S1, unofficial].

## Sources
[S1] https://developer.nvidia.com/content/basics-gpu-voxelization, fetched 2026-10-28 (unofficial)
