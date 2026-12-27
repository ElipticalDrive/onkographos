# Hardware-Accelerated Gaussian Rasterization

Also called: GauRast, Hardware Architecture Pipeline, Hardware-algorithm co-design for Gaussian rasterization

## Overview
Hardware-Accelerated Gaussian Rasterization refers to a class of hardware-algorithm co-designs that augment standard triangle rasterizers or dedicated silicon with specialized units for Gaussian projection, sorting, and blending, achieving significant speedups over general-purpose compute pipelines [S1, unofficial][S2][S3, unofficial]. Unlike software-based approaches, these methods isolate specific stages of the rendering pipeline into dedicated hardware blocks to maximize throughput and minimize memory latency [S2]. It differs from [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) by focusing on fixed-function acceleration rather than differentiability, and from [Speedy-Splat Rendering Pipeline](3543-speedy-splat-rendering-pipeline.md) by utilizing dedicated silicon units rather than optimized CUDA kernels [S2][S3, unofficial].

## How it works
The core implementation varies by specific architecture, but the most detailed specification describes a four-stage hardware pipeline [S2].

**Inputs and Outputs:**
*   **Input:** 3D Gaussian parameters (mean, covariance, opacity, spherical harmonics coefficients) and camera matrices.
*   **Output:** Final 2D image (color and transmittance buffers).

**Data Structures:**
*   **Tile Assignment:** The image is divided into $16 \times 16$ pixel tiles [S2].
*   **SRAM Bank:** Each tile is assigned to an independent SRAM bank with a fixed entry depth and address offset controller [S2].
*   **Codebook:** An index is used to look up values stored in a codebook within the SRAM [S2].
*   **Sorting Buffer:** Stage 2 uses a sorting module capable of processing 256 data elements at a time with four-way sub-sorter parallelism [S2].

**Pipeline Stages:**
The pipeline consists of two preprocessing stages (point-based) and two rendering stages (tile-based) [S2].

1.  **Stage 0: Near-plane Culling**
    *   Eliminates parameter access for invisible regions using an Axis-Aligned Bounding Box (AABB) depth-interval test [S2].
    *   This stage is isolated to handle the largest number of Gaussian points efficiently [S2].

2.  **Stage 1: Projection**
    *   Projects 3D Gaussians onto the 2D image plane [S2].
    *   Implements zero-Jacobian skipping to avoid unnecessary matrix multiplications for Gaussians with negligible screen-space extent [S2].
    *   Utilizes a $6 \times 1$ multiplier-accumulator array for the projection calculations [S2].

3.  **Stage 2: Gaussian Sorting**
    *   Sorts Gaussians within each tile by camera-space depth ($z$) to ensure correct front-to-back compositing [S2].
    *   Uses a comparison-free sorter design with four-way sub-sorter parallelism [S2].
    *   The sorter outputs the current maximum value in a linear sorting delay, which aligns with the sequential nature of alpha blending [S2].

4.  **Stage 3: Rasterization**
    *   Performs alpha-blending, processing one Gaussian point at a time aligned with the sorting output [S2].
    *   Updates the pixel color and transmittance buffers using the accumulated weights and Gaussian attributes [S1, S3, unofficial].

**Alternative Implementation (GauRast):**
In the GauRast approach, preprocessing (projection) and sorting remain on CUDA cores, while the rasterizer is augmented with dedicated units for Gaussian evaluation and accumulation [S3, unofficial]. This leaves the heavy lifting of sorting and culling to the GPU's general-purpose cores while accelerating the final blending step [S3, unofficial].

**Pseudocode (Generalized Hardware Pipeline Logic):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Stage 0: Near-plane Culling
def stage_0_cull(gaussians, camera):
    culled_gaussians = []
    for g in gaussians:
        # AABB depth-interval test against near plane
        if g.aabb_depth_overlaps_near_plane(camera):
            culled_gaussians.append(g)
    return culled_gaussians

# Stage 1: Projection
def stage_1_project(gaussians, camera):
    projected_gaussians = []
    for g in gaussians:
        # Check for zero-Jacobian to skip multiplication
        if g.jacobian_norm_is_zero():
            continue
        # Project using 6x1 multiplier-accumulator array logic
        g_2d = g.project_to_screen(camera)
        projected_gaussians.append(g_2d)
    return projected_gaussians

# Stage 2: Sorting
def stage_2_sort(projected_gaussians, tile_size=16):
    # Bin into tiles
    tiles = create_tiles(projected_gaussians, tile_size)
    sorted_tiles = {}
    for tile_id, gaussians_in_tile in tiles.items():
        # Comparison-free sort by depth z
        sorted_gaussians = comparison_free_sort(gaussians_in_tile, key='z')
        sorted_tiles[tile_id] = sorted_gaussians
    return sorted_tiles

# Stage 3: Rasterization
def stage_3_rasterize(sorted_tiles, image_width, image_height):
    color_buffer = zeros((image_height, image_width, 3))
    transmittance_buffer = zeros((image_height, image_width))
    
    for tile_id, gaussians in sorted_tiles.items():
        # Tile coordinates
        tx, ty = tile_id_to_coords(tile_id)
        
        # Independent SRAM bank access for this tile
        for g in gaussians:
            # Alpha blending for pixels covered by g
            for pixel in g.covered_pixels():
                # Accumulate color and transmittance
                # C_new = C_old * (1 - alpha) + C_g * alpha
                alpha = g.evaluate_alpha(pixel)
                color = g.evaluate_color(pixel)
                
                color_buffer[pixel] = color_buffer[pixel] * (1 - alpha) + color * alpha
                transmittance_buffer[pixel] = transmittance_buffer[pixel] * (1 - alpha)
                
    return color_buffer
```

## Subtopics

### Compressed 3D Gaussian Splatting Renderer
A renderer for compressed scenes that uses GPU sorting and hardware rasterization instead of the specialized compute pipeline used in original 3D Gaussian Splatting [S4]. It differs from the original compute pipeline by enabling seamless integration into VR/AR environments or games alongside polygon models [S4]. It is chosen when low-end devices with limited video memory (e.g., handhelds, HMDs) are used or when integration with existing polygonal rendering pipelines is required [S4].

### LS-Gaussian Hardware Architecture
A dedicated hardware accelerator built upon GSCore that enables early stages to process subsequent frames while later stages execute previous ones, improving parallelism [S5]. It enhances the Culling and Conversion Unit (CCU) with square root and logarithmic operators to replace complex OBB Intersection Test Units (OIUs) [S5]. It features a Viewpoint Transformation Unit (VTU) for sparse rendering, which retrieves pixel colors and maximum depths from reference frames and performs three matrix multiplications to reproject onto the new camera plane [S5]. It uses a counter array to track validly projected pixels per tile; if the count exceeds 56 (of the total pixels in a tile), the tile is interpolated; otherwise, it is forwarded to the Volume Rendering Unit (VRU) for full re-rendering [S5]. Components include CCU, LDU, VTU, VRU, Sorting Unit, and Interpolation Unit [S5].

## Operating characteristics
*   **Performance:** Achieves an order of magnitude speedup in the rasterization stage compared to software-based methods [S1, unofficial]. Specific implementations report 129 FPS for Full HD resolution [S2].
*   **Complexity:** The hardware pipeline isolates near-plane culling to handle the largest number of points, optimizing computational resources [S2]. The sorting stage uses comparison-free sorters with 256-element sub-sorters to manage critical path delays [S2].
*   **Memory:** Tile-based rendering assigns each $16 \times 16$ tile to an independent SRAM bank, reducing memory requirements for rasterization [S2].
*   **Limitations:** Data dependencies in the processing elements (PEs) can limit full parallelization, as certain computations must wait for others [S2]. Workload imbalance across tiles can lead to suboptimal hardware utilization, requiring strategies like early stopping depth prediction and light-to-heavy execution order [S5].
*   **Use Cases:** Ideal for real-time novel view synthesis on constrained hardware or when integrating 3D Gaussians into traditional rasterization pipelines [S4].

## Background
The concept of hardware-accelerated Gaussian rasterization emerged as a response to the computational intensity of 3D Gaussian Splatting (3DGS), which traditionally relies on specialized compute pipelines that are difficult to integrate with standard graphics APIs [S4]. Early works like GauRast proposed augmenting standard triangle rasterizers with dedicated units for Gaussian projection and blending [S1, unofficial]. Subsequent research developed full four-stage hardware pipelines (Culling, Projection, Sorting, Rasterization) to achieve real-time performance on high-resolution displays [S2]. More recent designs like LS-Gaussian focus on streaming mechanisms and sparse rendering to eliminate stalls and improve pipeline efficiency [S5].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S3] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S4] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S5] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
