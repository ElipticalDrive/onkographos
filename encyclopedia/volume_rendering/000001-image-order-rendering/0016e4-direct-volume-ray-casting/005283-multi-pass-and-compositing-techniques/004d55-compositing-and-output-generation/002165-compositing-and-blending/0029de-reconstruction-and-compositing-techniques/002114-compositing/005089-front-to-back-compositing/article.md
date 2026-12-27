# Front-to-Back Compositing

Also called: FTB Compositing, Front-to-Back (FTB) Algorithm, Front-to-Back Accumulation, Front-to-Back Integration, Levoy's front-to-back method

## Overview
Front-to-Back (FTB) compositing is a direct volume rendering technique that synthesizes pixel color by accumulating optical contributions from resampling points along a viewing ray, ordered by increasing distance from the observer [S2, unofficial][S4][S5, S9, unofficial]. It solves the problem of simulating light absorption and emission through semi-transparent media by recursively applying the volume rendering equation, enabling real-time processing and early ray termination when accumulated opacity approaches 1.0 [S3, S6, S7, unofficial]. Unlike Back-to-Front compositing, which requires processing all samples and cannot exploit early termination, FTB allows the ray to stop once the remaining transparency drops below a negligible threshold [S6, S7, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (scalar or vector), a transfer function mapping data values to color ($C$) and opacity ($\alpha$), a camera position, and a view direction [G].
*   **Output:** A 2D image where each pixel holds an accumulated color value ($C_{out}$) [S2, unofficial][S4].

**Data Structures:**
*   **Volume Data:** 3D grid of scalar values [G].
*   **Ray State:** Per-pixel accumulators for color ($C_{dst}$ or $C_{in}$) and opacity ($\alpha_{dst}$ or $\alpha_{in}$) [S2, unofficial].
*   **Sample State:** Temporary variables for the current sample's color ($C_{src}$ or $C(x)$) and opacity ($\alpha_{src}$ or $\alpha(x)$) [S2, unofficial].

**Numbered Steps:**
1.  **Ray Casting:** For each pixel on the projection screen, emit a ray from the camera position through the 3D data field [S4][S9, unofficial].
2.  **Initialization:** Initialize accumulated color $C_{dst} = 0$ and accumulated opacity $\alpha_{dst} = 0$ [S2, S8, unofficial].
3.  **Ray Marching:** Traverse the volume from the near end (viewpoint) to the far end. Select equally spaced resampling points along the ray [S4][S6, unofficial].
4.  **Classification:** At each sample point, interpolate the volume data to obtain the scalar value, then apply the transfer function to determine the sample color $C_{src}$ and sample opacity $\alpha_{src}$ [S2, unofficial][S4].
5.  **Compositing:** Update the accumulated color and opacity using the recursive FTB formulas [S2, S3, S8, unofficial]:
    $$C_{dst} = C_{dst} + (1 - \alpha_{dst}) \cdot \alpha_{src} \cdot C_{src}$$
    $$\alpha_{dst} = \alpha_{dst} + (1 - \alpha_{dst}) \cdot \alpha_{src}$$
    [S2, S3, S8, S9, unofficial]
    *Note: $C_{src}$ and $\alpha_{src}$ are the color and opacity at the current sample point. $C_{dst}$ and $\alpha_{dst}$ are the accumulated values from preceding samples [S2, unofficial].*
6.  **Early Termination:** Check if the accumulated opacity $\alpha_{dst}$ is approximately 1.0 (or if the remaining transmittance $1 - \alpha_{dst}$ is below a threshold, e.g., 0.01) [S6, S7, S8, unofficial]. If so, terminate the ray early, as light from further structures is completely blocked [S6, S8, unofficial].
7.  **Termination Conditions:** The ray also terminates if it exits the bounding volume of the data or hits a specific surface (e.g., isosurface) [S1][S6, unofficial].
8.  **Output:** Assign the final accumulated color $C_{dst}$ to the pixel [S2, unofficial][S4].

**Formulas:**
The discrete approximation of the volume rendering equation using front-to-back compositing is:
$$C_{out} = \sum_{i=0}^{N-1} C(i\Delta s) \alpha(i\Delta s) \prod_{j=0}^{i-1} (1 - \alpha(j\Delta s))$$
where $C(i\Delta s)$ is the color at sample $i$, $\alpha(i\Delta s)$ is the opacity at sample $i$, $\Delta s$ is the sample spacing, and $N$ is the total number of samples [S6, S8, unofficial].

The recursive form, which avoids redundant multiplication of transmittance terms, is:
$$C_{out} = C_{in} + C(x) \alpha(x) (1 - \alpha_{in})$$
$$\alpha_{out} = \alpha_{in} + \alpha(x) (1 - \alpha_{in})$$
where $C_{in}, \alpha_{in}$ are the values before the current iteration, and $C_{out}, \alpha_{out}$ are the values after [S3, S9, unofficial].

**Parameters:**
*   **Sample Spacing ($\Delta s$):** Not given in the sources.
*   **Early Termination Threshold:** A small value for remaining transparency (e.g., 0.01) below which further computation is negligible [S7, unofficial].

**Pitfalls:**
*   **Boundary Conditions:** Terminate the ray when it exits the bounding volume to avoid accessing invalid memory [S1][S8, unofficial].
*   **Degenerate Input:** If the volume has no opacity (all $\alpha=0$), the result is the background color (black if not specified) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def front_to_back_compositing(volume, transfer_function, ray_origin, ray_direction, step_size, max_samples, threshold=0.01):
    """
    Performs front-to-back compositing for a single ray.
    
    Args:
        volume: 3D array of scalar values.
        transfer_function: Function mapping scalar value to (color, opacity).
        ray_origin: (x, y, z) start of ray.
        ray_direction: (dx, dy, dz) normalized direction.
        step_size: Fixed distance between resampling points.
        max_samples: Maximum number of samples to take.
        threshold: Early termination threshold for remaining transparency.
        
    Returns:
        accumulated_color: RGB tuple.
        accumulated_opacity: Float.
    """
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    pos = ray_origin
    
    for i in range(max_samples):
        # Check bounds before sampling
        if not (0 <= pos[0] < volume.shape[0] and 
                0 <= pos[1] < volume.shape[1] and 
                0 <= pos[2] < volume.shape[2]):
            break
            
        scalar = sample_volume(volume, pos)
        color, opacity = transfer_function(scalar)
        
        remaining_transparency = 1.0 - acc_opacity
        if remaining_transparency < threshold:
            break
            
        contribution = remaining_transparency * opacity
        acc_color[0] += contribution * color[0]
        acc_color[1] += contribution * color[1]
        acc_color[2] += contribution * color[2]
        acc_opacity += contribution
        
        pos = pos + ray_direction * step_size
        
    return acc_color, acc_opacity

def sample_volume(volume, pos):
    # Trilinear interpolation of the eight corner values of the enclosing voxel [G]
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Clamp indices to volume dimensions
    ix = max(0, min(ix, volume.shape[0] - 1))
    iy = max(0, min(iy, volume.shape[1] - 1))
    iz = max(0, min(iz, volume.shape[2] - 1))
    # Trilinear interpolation of the 8 corner values
    c000 = volume[ix][iy][iz]
    c100 = volume[ix+1][iy][iz] if ix+1 < volume.shape[0] else c000
    c010 = volume[ix][iy+1][iz] if iy+1 < volume.shape[1] else c000
    c001 = volume[ix][iy][iz+1] if iz+1 < volume.shape[2] else c000
    c110 = volume[ix+1][iy+1][iz] if ix+1 < volume.shape[0] and iy+1 < volume.shape[1] else c000
    c101 = volume[ix+1][iy][iz+1] if ix+1 < volume.shape[0] and iz+1 < volume.shape[2] else c000
    c011 = volume[ix][iy+1][iz+1] if iy+1 < volume.shape[1] and iz+1 < volume.shape[2] else c000
    c111 = volume[ix+1][iy+1][iz+1] if ix+1 < volume.shape[0] and iy+1 < volume.shape[1] and iz+1 < volume.shape[2] else c000
    return (c000*(1-fx)*(1-fy)*(1-fz) + c100*fx*(1-fy)*(1-fz) + c010*(1-fx)*fy*(1-fz) + c001*(1-fx)*(1-fy)*fz +
            c110*fx*fy*(1-fz) + c101*fx*(1-fy)*fz + c011*(1-fx)*fy*fz + c111*fx*fy*fz)
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray. Early ray termination can significantly reduce the average number of samples processed, especially in opaque regions [S6, S7, unofficial].
*   **Measured Performance:** Computationally intensive due to millions of summations per frame, but optimized by early termination and efficient interpolation [S9, unofficial].
*   **Strengths:** Physically plausible simulation of light transport; efficient early termination [S2, S6, S9, unofficial].
*   **Limitations:** Order-dependent; requires careful handling of transfer functions and interpolation [S8, unofficial].
*   **When to Use:** Direct volume rendering of semi-transparent data where early termination is beneficial (e.g., medical imaging, cloud rendering) [S1][S6, unofficial].
*   **When Not to Use:** When order-independent compositing is required, as FTB is inherently order-dependent [S8, unofficial].

## Background
The method is based on the volume rendering equation, which models the absorption and emission of light as it travels through a volume [S9, unofficial]. It is a foundational technique in direct volume rendering pipelines, frequently implemented in modern graphics hardware and software frameworks [S3, S6, unofficial].

## Sources
[S1] Combined volume and surface rendering with global illumination caching, https://doi.org/10.1007/s00371-023-02932-9, fetched 2026-10-26
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] Antara: An Interactive 3D Volume Rendering and Visualization Framework, https://arxiv.org/abs/1812.04233v1, fetched 2026-10-26 (unofficial)
[S4] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S5] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S6] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S7] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S8] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S9] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
