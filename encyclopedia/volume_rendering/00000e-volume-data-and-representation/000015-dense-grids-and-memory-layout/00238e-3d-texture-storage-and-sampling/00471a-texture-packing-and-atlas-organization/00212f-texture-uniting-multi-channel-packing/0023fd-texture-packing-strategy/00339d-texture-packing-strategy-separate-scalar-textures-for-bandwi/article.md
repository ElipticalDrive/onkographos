# Texture Packing Strategy — Separate Scalar Textures for Bandwidth Optimization

Also called: GPU Memory Management via Texture Mapping, Separate Scalar Textures

## Overview
This method reduces GPU memory consumption by mapping a single underlying volume dataset to multiple texture units, applying scalar multipliers to adjust lookup values for different physical properties (emission, absorption, reflection) [S2]. It avoids storing redundant copies of similar volume attributes by exploiting the fact that they often differ only by scalar factors [S2]. Host-to-GPU data transfer is minimized by copying volumes only when modified [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** One or more logical volume datasets (e.g., emission, absorption, reflection) that are linearly related or share spatial structure [S2].
*   **Output:** Rendered image using optimized texture lookups with scalar adjustments [S2].

**Data Structures:**
*   **Volume Storage:** A single dense 3D grid stored in GPU memory [S2].
*   **Texture Units:** Multiple texture samplers bound to the same underlying data or derived views [S2].
*   **Scalar Multipliers:** Three scalar values: $k_{em}$ (emission), $k_{ab}$ (absorption), and $k_{ref}$ (reflection) [S2].

**Steps:**
1.  **Volume Mapping:** Map the single logical volume to multiple texture units [S2]. For example, map the emission volume `volem` to texture unit `texem`, absorption `volab` to `texab`, and reflection `volref` to `texref` [S2].
2.  **Scalar Setup:** Configure the renderer with scalar multipliers $k_{em}, k_{ab}, k_{ref}$ to adjust the values retrieved from the textures during shading calculations [S2].
3.  **Gradient Computation (Optional):** To save additional GPU memory, compute gradients on the fly rather than storing them [S2]. This increases computational expense, particularly for movie sequences [S2]. If computed, the normal vector $\vec{n}$ is derived from the gradient $\nabla_{x,y,z}$ [S2].
4.  **Data Transfer:** Copy illumination volumes and light sources to GPU memory only if they have been modified since the last rendering process [S2]. This minimizes host-to-GPU transactions [S2].
5.  **Sampling:** Perform all texture lookups using trilinear interpolation [S2].
6.  **Shading:** Retrieve values from the textures and multiply by the respective scalar multipliers [S2]. For reflection, use the normal vector $\vec{n}$ (computed or stored) to determine interaction with light sources [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_scalar_textured_volume(ray_origin, ray_direction, volume_dims, volume_data, k_em, k_ab, k_ref, step_size=0.5):
    # [G] Initialize color and opacity accumulators
    color = [0.0, 0.0, 0.0, 0.0]
    opacity = 0.0
    t = 0.0
    max_dist = max(volume_dims) * 2.0

    while t < max_dist:
        # [G] Compute current position along the ray
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]

        # [G] Boundary check
        if not all(0.0 <= pos[i] < volume_dims[i] for i in range(3)):
            break

        # [G] Normalize to texture coordinates [0, 1]
        tex = [pos[i] / volume_dims[i] for i in range(3)]

        # [G] Trilinear interpolation of the underlying volume data
        # The same logical volume is mapped to multiple texture units
        val_em = trilinear_sample(volume_data, tex)
        val_ab = trilinear_sample(volume_data, tex)
        val_ref = trilinear_sample(volume_data, tex)

        # Apply scalar multipliers to adjust lookup values
        em = k_em * val_em
        ab = k_ab * val_ab
        ref = k_ref * val_ref

        # [G] Front-to-back compositing
        alpha = val_ab
        weight = (1.0 - opacity) * alpha
        color[0] += weight * em
        color[1] += weight * ref
        color[2] += weight * ab
        color[3] = 1.0 - (1.0 - opacity) * (1.0 - alpha)
        opacity = color[3]

        if opacity >= 1.0:
            break

        t += step_size

    return color

def trilinear_sample(data, coords):
    # [G] Standard trilinear interpolation implementation
    # Assumes data is a 3D array and coords are in [0, 1]
    dims = [len(data), len(data[0]), len(data[0][0])]
    idx = [c * (d - 1) for c, d in zip(coords, dims)]
    x0, y0, z0 = [int(i) for i in idx]
    x1, y1, z1 = min(x0 + 1, dims[0] - 1), min(y0 + 1, dims[1] - 1), min(z0 + 1, dims[2] - 1)
    w_x, w_y, w_z = [i - int(i) for i in idx]
    
    # Interpolate along x
    v00 = data[x0][y0][z0] * (1 - w_x) + data[x1][y0][z0] * w_x
    v10 = data[x0][y1][z0] * (1 - w_x) + data[x1][y1][z0] * w_x
    v01 = data[x0][y0][z1] * (1 - w_x) + data[x1][y0][z1] * w_x
    v11 = data[x0][y1][z1] * (1 - w_x) + data[x1][y1][z1] * w_x
    
    # Interpolate along y
    v0 = v00 * (1 - w_y) + v10 * w_y
    v1 = v01 * (1 - w_y) + v11 * w_y
    
    # Interpolate along z
    return v0 * (1 - w_z) + v1 * w_z
```

**Parameters:**
*   $k_{em}, k_{ab}, k_{ref}$: Scalar multipliers that adjust the lookup values for emission, absorption, and reflection respectively [S2].
*   `compute_gradients_on_fly`: Boolean. Set to `True` to compute gradients on the fly and save GPU memory, at the cost of increased computational expense [S2].

**Edge Cases and Pitfalls:**
*   **Computational Cost:** Computing gradients on the fly is significantly more expensive, especially for video sequences [S2].
*   **Data Consistency:** This method assumes the logical volumes are linearly related [S2]. If they are not, separate textures without scalar mapping are required [S2].
*   **Modification Tracking:** Incorrectly tracking volume modifications can lead to stale data on the GPU or unnecessary bandwidth usage [S2].

## Subtopics

### [Parametric Texturing with Lightmap and Reference Map](20190-parametric-texturing-with-lightmap-and-reference-map.md)
A texturing scheme for voxel landscapes that uses a single shader script for the entire landscape while storing varying parameters in separate arrays to avoid the memory overhead of per-voxel textures. It solves the problem of tiling and memory exhaustion in large voxel worlds by decoupling texture selection from the rendering loop, using a reference map to blend between two textures and a lightmap for shading. It is distinguished from per-voxel shader storage by its extreme inner-loop speed, despite offering limited blending ranges compared to more complex multi-texture approaches. Choose it when rendering large voxel landscapes with limited GPU memory and when inner-loop performance is critical. [20190-parametric-texturing-with-lightmap-and-reference-map.md]

## Operating characteristics
*   **Memory Reduction:** Significant reduction in GPU memory usage by sharing underlying data across multiple logical volumes [S2].
*   **Bandwidth:** Reduces host-to-GPU transfer volume by only copying modified data [S2].
*   **Performance:** Trilinear interpolation is used for all lookups [S2]. On-the-fly gradient computation increases CPU/GPU computational load [S2].
*   **Scaling:** Effective for high-resolution volumes where storing multiple copies of similar data is prohibitive [S2].
*   **Limitations:** Requires that volume attributes are scalar multiples of each other. Not suitable for arbitrary, uncorrelated volume data [S2].

## Background
This technique is described in the context of GPU-enabled volume rendering for MATLAB, leveraging NVIDIA CUDA texture mapping capabilities [S2].

## Sources
[S1] Volumetric reconstruction and interactive rendering of trees from photographs, https://doi.org/10.1145/1015706.1015785, fetched 2026-10-26
[S2] GPU-Enabled Volume Renderer for Use with MATLAB, https://doi.org/10.3390/digital4040049, fetched 2026-10-29
