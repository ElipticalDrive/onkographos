# Multiresolution Rendering with Data Reduction

Also called: Adaptive Decompression Rendering, Super-linear Multiresolution Speed-up

## Overview
Multiresolution Rendering with Data Reduction is a rendering approach that exploits data reduction across resolution levels to achieve super-linear performance increases by computing fewer voxels and increasing step lengths for low-resolution blocks [S1, unofficial]. It solves the computational bottleneck of large volumetric datasets by adaptively selecting resolution levels based on ray traversal, allowing for interactive frame rates on data that would otherwise be too large for real-time rendering [S1, unofficial]. Unlike standard multiresolution methods that primarily use lower resolutions for distant objects or early termination, this method explicitly applies a data reduction ratio to volume blocks, trading visual fidelity for significant speedups in global illumination calculations [S1, unofficial].

## How it works
The method traverses a multiresolution hierarchy of the volume data [G]. For each ray segment, the algorithm determines the appropriate resolution level based on the current step length and the desired data reduction ratio [S1, unofficial]. Lower resolution blocks are sampled with larger steps, reducing the total number of texture lookups and shading computations [S1, unofficial].

**Inputs:**
*   Multiresolution volume data (hierarchy of grids from full to reduced resolution) [G].
*   Ray origin and direction [G].
*   Data Reduction Ratio ($R$) [S1, unofficial].
*   Segment Length ($L$) [G].

**Outputs:**
*   Final color and opacity for each pixel [G].

**Data Structures:**
The volume is stored as a hierarchy of grids [G]. The source notes do not specify the exact bit-packing or field layout of the multiresolution coefficients, only that the data is reduced by a specific ratio [S1, unofficial]. The hierarchy typically consists of levels $l=0$ (full resolution) to $l=k$ (lowest resolution) [G].

**Parameters:**
*   **Data Reduction Ratio ($R$):** The compression factor applied to volume blocks [S1, unofficial]. Typical values: 8.5:1, 15.7:1, 31.4:1, 92.8:1 [S1, unofficial].
*   **Segment Length ($L$):** The number of voxels traversed at a given resolution level [G].
*   **Number of LAO Rays:** The number of rays used for Local Ambient Occlusion (LAO) calculations [S1, unofficial]. Tested counts: 128, 64, 16 [S1, unofficial].

**Steps:**
1.  **Initialize Ray:** Start at the ray origin [G].
2.  **Traverse:** For the current segment of length $L$, determine the appropriate resolution level $l$ such that the physical distance covered matches the reduced voxel size [S1, unofficial].
3.  **Sample:** Sample the volume data at level $l$ using the reduced block representation [S1, unofficial].
4.  **Shade:** Compute the color and opacity for the segment [G].
5.  **Composite:** Accumulate the color and opacity into the frame buffer using front-to-back compositing [G].
6.  **Advance:** Move the ray forward by the segment length [G]. If the ray exits the volume or reaches a threshold of opacity, terminate [G]. Otherwise, repeat from Step 2, potentially adjusting $l$ based on the distance to the next feature or boundary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multiresolution_ray(ray_origin, ray_direction, volume_levels, reduction_ratio, segment_length, base_voxel_size, volume_extent):
    """
    Renders a single ray using multiresolution data reduction.
    
    Args:
        ray_origin: (x, y, z) start position.
        ray_direction: (dx, dy, dz) normalized direction vector.
        volume_levels: List of 3D arrays from highest (index 0) to lowest resolution.
        reduction_ratio: Float, the data reduction factor (e.g., 8.5).
        segment_length: Int, number of steps per segment at current resolution.
        base_voxel_size: Float, physical size of a voxel at level 0.
        volume_extent: Float, maximum distance along ray to traverse volume.
        
    Returns:
        (color, opacity) tuple.
    """
    color = [0.0, 0.0, 0.0]
    opacity = 0.0
    t = 0.0
    level = 0
    
    while t < volume_extent and opacity < 0.99:
        # Calculate voxel size and step size for current resolution level
        # Step length increases for low-resolution blocks [S1, unofficial]
        voxel_size = base_voxel_size * (2 ** level)
        step_size = voxel_size * segment_length
        
        # Sample the volume at the current position and level
        sample_pos = ray_origin + ray_direction * t
        sample = sample_volume(volume_levels[level], sample_pos)
        
        # Compute shading and front-to-back compositing [G]
        alpha = sample * 0.5
        color[0] += (1.0 - opacity) * sample[0] * alpha
        color[1] += (1.0 - opacity) * sample[1] * alpha
        color[2] += (1.0 - opacity) * sample[2] * alpha
        opacity += (1.0 - opacity) * alpha
        
        # Advance ray forward by the segment length [G]
        t += step_size
        
        # Adjust resolution level based on distance to boundary or feature [G]
        # Sources do not specify exact level selection logic.
        if t > volume_extent * 0.5:
            level = min(level + 1, len(volume_levels) - 1)
            
    return color, opacity

def sample_volume(grid, pos):
    """Samples volume data at a given position using standard interpolation or block averaging [G]."""
    # Standard trilinear interpolation or block averaging over reduced data [G]
    return [0.5, 0.5, 0.5]
```

**Edge Cases and Pitfalls:**
*   **Shadow Volume Sensitivity:** Sensitivity to shadow volume errors increases at lower resolutions ($32^3$, $64^3$, $128^3$, $256^3$) [S1, unofficial]. Careful selection of segment length and reduction ratio is required to maintain accuracy [S1, unofficial].
*   **Mean Error:** Mean error increases with higher data reduction ratios [S1, unofficial]. Reported mean errors are 0.6 at 8.5:1, 1.2 at 15.7:1, and 1.6 at 31.4:1 [S1, unofficial].
*   **LAO Ray Count Sensitivity:** The number of rays used for LAO significantly impacts error [S1, unofficial]. 128 rays yield a mean error of 0.3, 64 rays yield 0.7, and 16 rays yield 0.9 [S1, unofficial].

## Subtopics

### [Reduced Volume Texture with Box Average](16537-reduced-volume-texture-with-box-average.md)
Reduced Volume Texture with Box Average is a technique for handling volumetric datasets that exceed the maximum texture dimensions supported by the GPU (e.g., 2048 voxels per axis). It solves the problem of rendering failure and main-thread stalling by maintaining multiple representations of the data: a full-resolution grid for high-quality rendering and a coarser grid created by box averaging for preview or low-resolution display. This approach allows the viewport to select the representation that fits the device's texture limits, ensuring continuous rendering even when the full volume cannot be loaded into GPU memory.

### [ROI-based High-Resolution Rendering](13686-roi-based-high-resolution-rendering.md)
ROI-based High-Resolution Rendering is a strategy for visualizing prohibitively large volumetric datasets by decoupling global context from local detail. It solves the problem of memory and compute constraints when full-resolution rendering exceeds hardware limits (e.g., >60 GB datasets) by first rendering the entire volume at a reduced resolution, then refining a user-selected Region of Interest (ROI) at full resolution. It differs from its sibling [Reduced Volume Texture with Box Average](16537-reduced-volume-texture-with-box-average.md) by focusing on user-defined spatial selection rather than automatic hierarchical data reduction, and from its parent [Multiresolution Rendering with Data Reduction](11186-multiresolution-rendering-with-data-reduction.md) by using a distinct two-pass workflow rather than a single pass with varying step lengths.

## Operating characteristics
*   **Performance:** The method achieves super-linear performance increases [S1, unofficial]. By computing fewer voxels and increasing step lengths for low-resolution blocks, it significantly reduces the computational load [S1, unofficial].
*   **Accuracy:** There is a trade-off between speed and accuracy [S1, unofficial]. Mean error increases with higher data reduction ratios (0.6 at 8.5:1, 1.2 at 15.7:1, 1.6 at 31.4:1) [S1, unofficial]. Shadow volume sensitivity is higher at lower resolutions [S1, unofficial].
*   **Memory:** The method requires storing multiple resolution levels of the volume data [G].
*   **Use Cases:** It is used in interactive medical visualization and virtual autopsy applications to maintain real-time performance on large datasets [S1, unofficial]. It is particularly useful for global illumination techniques like LAO, which are computationally demanding [S1, unofficial].
*   **Limitations:** The method introduces visual artifacts and errors, especially at high reduction ratios [S1, unofficial]. It requires careful tuning of parameters (segment length, reduction ratio, LAO ray count) to balance performance and accuracy [S1, unofficial].

## Background
The method was presented by Patric Ljung from Siemens Corporate Research, Princeton, USA, in the paper "Advanced Illumination Techniques for GPU-Based Volume Raycasting" [S1, unofficial]. The work was part of research into efficient global illumination techniques for volume rendering, specifically focusing on Local Ambient Occlusion (LAO) and Diffuse Shading [S1, unofficial]. The research aimed to improve medical diagnosis by enhancing the perception of shapes, densities, and depth in volumetric data [S1, unofficial]. The super-linear speed-up was demonstrated on a volume of $512^3$ voxels [S1, unofficial].

## Sources
[S1] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
