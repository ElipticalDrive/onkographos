# PlenVDB Rendering

Also called: Sparse VDB rendering, Two-pass VDB ray marching

## Overview
PlenVDB is a rendering method that exploits scene sparsity via a VDB structure to reduce unnecessary computation compared to dense point sampling in DVGO [S1, unofficial]. It differs from PlenOctrees by using trilinear interpolation for higher quality, and from Plenoxels by using a sparse data structure rather than a dense grid [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray $\mathbf{r} = \mathbf{o} + t\mathbf{d}$, scene bounding box, DensityVDB (sparse volume storing density), ColorVDB (sparse volume storing color features of dimension $3n$), density threshold $\tau$, accumulated weight threshold $W_{thresh}$, step size $\Delta t$ [S1, unofficial].
*   **Outputs:** Final pixel color (RGB) [S1, unofficial].

**Data Structures:**
*   **DensityVDB:** Sparse voxel grid storing density values [S1, unofficial].
*   **ColorVDB:** Sparse voxel grid storing color feature vectors of size $3n$ [S1, unofficial].
*   **Merged VDB ($M_{vdb}$):** A buffer of size $(nVoxels + 1) \times (1 + 3n)$ used to merge DensityVDB and ColorVDB to reduce topology redundancy, where $nVoxels$ is the count of all active voxels. Density values are transferred to the index, and color values are copied to the buffer [S1, unofficial].
*   **Valid Points Buffer:** Size $N_{valid} \times 3n$, storing color features for valid samples [S1, unofficial].
*   **Weight Buffer:** Size $N_{valid} \times 1$, storing weight values for valid samples [S1, unofficial].

**Parameters:**
*   $\Delta t$: Step size for ray marching [S1, unofficial].
*   $\tau$: Density threshold for filtering samples [S1, unofficial].
*   $n$: Half the dimension of the color feature vector (feature vector size is $3n$) [S1, unofficial].

**Steps:**
1.  **First Ray Marching (Density Query):** Estimate $t_{min}$ and $t_{max}$ based on the ray's intersection with the scene bounding box [G]. Sample points $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ starting from $t_{min}$ with step size $\Delta t$ [S1, unofficial]. Query DensityVDB to retrieve density values for each sample point [S1, unofficial]. Filter points: drop samples that are outside the bounding box or have density below $\tau$ [S1, unofficial]. Terminate if $t$ reaches $t_{max}$ or if the accumulated weight exceeds the threshold [S1, unofficial]. Record the number of valid samples $N_{valid}$ and the first valid parameter $t_{first}$ to skip non-valid points in the second pass [S1, unofficial].
2.  **Second Ray Marching (Color Query):** Allocate a buffer of size $N_{valid} \times 3n$ for color features and $N_{valid} \times 1$ for weights [S1, unofficial]. Query ColorVDB for the valid points identified in the first pass [S1, unofficial]. Write the color features and corresponding weights into the respective buffers [S1, unofficial].
3.  **Color Mapping:** Use a Multi-Layer Perceptron (MLP) implemented in CUDA to map the $3n$-dimensional color feature vector to an RGB color value for each valid point [S1, unofficial].
4.  **Compositing:** Composite the RGB colors and weights along the ray to produce the final pixel color [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_ray(o, d, t_min, t_max, delta_t, density_threshold, weight_threshold, density_grid, color_grid, mlp):
    valid_points = []
    valid_weights = []
    t = t_min
    accumulated_weight = 0.0
    t_first = t_min

    # First pass: density query and valid point collection
    while t <= t_max:
        p = o + t * d
        # Standard trilinear interpolation over the sparse grid [G]
        sigma = trilinear_interpolate(density_grid, p)

        if sigma >= density_threshold:
            valid_points.append(p)
            if len(valid_points) == 1:
                t_first = t

        # Standard discrete volume rendering weight calculation [G]
        alpha = 1.0 - exp(-sigma * delta_t)
        weight = alpha * (1.0 - accumulated_weight)
        valid_weights.append(weight)
        accumulated_weight += weight
        t += delta_t

        # Termination condition per evidence
        if t >= t_max or accumulated_weight > weight_threshold:
            break

    N_valid = len(valid_points)

    # Second pass: color query and compositing
    final_color = [0.0, 0.0, 0.0]
    acc_transmittance = 1.0
    for i in range(N_valid):
        p = valid_points[i]
        weight = valid_weights[i]
        color_feat = trilinear_interpolate(color_grid, p) # [G]
        rgb = mlp(color_feat)
        final_color += rgb * weight * acc_transmittance
        acc_transmittance *= (1.0 - weight)
        if acc_transmittance < 1e-4:
            break
    return final_color

def trilinear_interpolate(grid, p):
    # Standard trilinear interpolation [G]
    # Assumes grid is defined on a regular lattice with known spacing and origin
    # Returns interpolated value at p
    pass
```

**Edge Cases and Pitfalls:**
*   **Sparsity:** The method relies on high sparsity. Table 1 in [S1, unofficial] shows $N_{valid}/N_{posb}$ ranging from 0.69% to 10.28%, indicating significant reduction in typical scenes.
*   **Interpolation:** PlenVDB uses trilinear interpolation, which is higher quality but potentially slower than nearest neighbor used in PlenOctrees [S1, unofficial].
*   **Merging VDBs:** Merging DensityVDB and ColorVDB into $M_{vdb}$ reduces topology redundancy but requires careful indexing to ensure density and color features are correctly aligned [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduced compared to dense sampling due to sparsity. The number of valid samples $N_{valid}$ is significantly smaller than the total possible samples $N_{posb}$ [S1, unofficial].
*   **Memory Complexity:** Sparse storage via VDB structure reduces memory usage compared to dense grids like Plenoxels [S1, unofficial].
*   **Performance:** In CUDA, one block is allocated per ray during rendering [S1, unofficial].
*   **Strengths:** High quality due to trilinear interpolation; efficient for sparse scenes [S1, unofficial].
*   **Limitations:** Performance gain depends on scene sparsity; trilinear interpolation may be slower than nearest neighbor [S1, unofficial].

## Background
PlenVDB was introduced in "PlenVDB: Memory Efficient VDB-Based Radiance Fields for Fast Training and Rendering" [S1, unofficial]. It builds on the concept of using VDB structures for radiance fields, aiming to address the computational costs of dense sampling in methods like DVGO [S1, unofficial].

## Sources
[S1] PlenVDB: Memory Efficient VDB-Based Radiance Fields for Fast Training and Rendering, https://openaccess.thecvf.com/content/CVPR2023/html/Yan_PlenVDB_Memory_Efficient_VDB-Based_Radiance_Fields_for_Fast_Training_and_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
