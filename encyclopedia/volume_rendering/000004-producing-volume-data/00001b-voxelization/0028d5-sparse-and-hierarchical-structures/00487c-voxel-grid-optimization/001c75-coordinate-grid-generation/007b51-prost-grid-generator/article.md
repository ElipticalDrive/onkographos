# ProST Grid Generator

Also called: ProSTGrid, Projective Spatial Transformer Grid Generator

## Overview
The ProST Grid Generator computes 3D ray coordinates for volume rendering by projecting from a source point through a 2D detector plane, creating a tensor suitable for differentiable volume rendering [S1, unofficial]. It generates a structured grid of homogeneous coordinates that map 2D image pixels to 3D rays defined by a minimum and maximum distance from the source, enabling differentiable registration and reconstruction by providing explicit sampling locations for neural fields [S1, unofficial].

## How it works
**Inputs:**
* `theta`: A PyTorch tensor used to clone device, dtype, and other tensor properties [S1, unofficial].
* `size`: A tensor representing the projection image dimensions, specifically height $H$ and width $W$ [S1, unofficial].
* `dist_min`, `dist_max`: Float values defining the inner and outer radius of the grid Region of Interest (ROI) along the ray [S1, unofficial].
* `src`: The normalized source z-coordinate [S1, unofficial].
* `det`: The normalized detector plane z-coordinate [S1, unofficial].
* `pix_spacing`: The normalized 2D pixel spacing (assumed isotropic) [S1, unofficial].
* `step_size`: The ray casting sampling step size [S1, unofficial].
* `align_corners`: Boolean flag passed to the function, though not explicitly used in the visible CPU logic for coordinate calculation [S1, unofficial].

**Outputs:**
* `ProST_grid`: A tensor of shape $\{N, H, W, rc\_pts, 4\}$ on CUDA, or $\{N, -1, 4\}$ (flattened $H \times W \times rc\_pts$) on CPU-only implementations, where $N$ is the batch size and $rc\_pts$ is the number of ray casting points [S1, unofficial]. The last dimension contains homogeneous coordinates $(x, y, z, w)$ [S1, unofficial].

**Data Structures:**
* `range`: A 1D tensor of ray lengths.
* `ProST_grid`: A 5D tensor initialized with zeros.

**Parameters:**
* $N$: Batch size.
* $H$: Projection height.
* $W$: Projection width.
* $rc\_pts$: Number of points along each ray, determined by the range vector size.
* $src\_det\_len$: Distance between source and detector, calculated as $|src - det|$ [S1, unofficial].

**Algorithm:**
1. Calculate the source-to-detector distance: $src\_det\_len = |src - det|$ [S1, unofficial].
2. Generate the sampling range vector for ray lengths. The vector spans from $dist\_min - step\_size$ to $dist\_max + step\_size$ with increment $step\_size$: $range = \text{torch::range}(dist\_min - step\_size, dist\_max + step\_size, step\_size, \text{options from } theta)$ [S1, unofficial]. Let $rc\_pts$ be the size of $range$.
3. Initialize the output tensor `ProST_grid` with shape $\{N, H, W, rc\_pts, 4\}$ using the data type and device options from `theta` [S1, unofficial].
4. For each batch index $cntn$ from $0$ to $N-1$:
5. For each projection height index $cntx$ from $0$ to $H-1$:
6. Calculate the current pixel x-coordinate in the projection plane ($idx$): $idx = -pix\_spacing \times \frac{H}{2} + cntx \times pix\_spacing$ [S1, unofficial].
7. For each projection width index $cnty$ from $0$ to $W-1$:
8. Calculate the current pixel y-coordinate in the projection plane ($idy$): $idy = -pix\_spacing \times \frac{W}{2} + cnty \times pix\_spacing$ [S1, unofficial].
9. Calculate the length of the ray-casting line connecting the source to the current pixel ($ray\_len\_idx$): $ray\_len\_idx = \sqrt{idx^2 + idy^2 + src\_det\_len^2}$ [S1, unofficial].
10. Calculate the normalized direction components: $x\_to\_vec = \frac{idx}{ray\_len\_idx}$, $y\_to\_vec = \frac{idy}{ray\_len\_idx}$, $z\_to\_vec = \frac{src\_det\_len}{ray\_len\_idx}$ [S1, unofficial].
11. Compute the temporary coordinate vectors by scaling the `range` vector: $tmp\_range\_x = range \times x\_to\_vec$, $tmp\_range\_y = range \times y\_to\_vec$, $tmp\_range\_z = src - (range \times z\_to\_vec)$ [S1, unofficial]. The z-component uses subtraction from `src` because the ray direction z-component is positive towards the detector, but the coordinate system implies the source is at `src` and the ray extends away [S1, unofficial].
12. Fill the `ProST_grid` tensor at indices `[cntn, cntx, cnty, :, :]`: Set x-coordinates (index 0) to `tmp_range_x`, y-coordinates (index 1) to `tmp_range_y`, z-coordinates (index 2) to `tmp_range_z`, and w-coordinate (index 3) to $1.0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def prost_grid_generator_5d(theta, N, H, W, dist_min, dist_max, src, det, pix_spacing, step_size):
    # 1. Calculate source-detector length
    src_det_len = abs(src - det)

    # 2. Generate sampling range vector for ray lengths
    # Spans from dist_min - step_size to dist_max + step_size with increment step_size
    range_tensor = torch.arange(
        dist_min - step_size,
        dist_max + step_size,
        step_size,
        device=theta.device,
        dtype=theta.dtype
    )
    rc_pts = range_tensor.size(0)

    # 3. Initialize ProST_grid tensor with shape {N, H, W, rc_pts, 4}
    ProST_grid = torch.zeros((N, H, W, rc_pts, 4), device=theta.device, dtype=theta.dtype)

    # 4. Loop over batch size
    for cntn in range(N):
        # 5. Loop over projection height
        for cntx in range(H):
            # 6. Calculate current pixel x-coordinate in projection plane
            idx = -pix_spacing * (H / 2.0) + cntx * pix_spacing

            # 7. Loop over projection width
            for cnty in range(W):
                # 8. Calculate current pixel y-coordinate in projection plane
                idy = -pix_spacing * (W / 2.0) + cnty * pix_spacing

                # 9. Calculate length of ray-casting line
                ray_len_idx = torch.sqrt(idx * idx + idy * idy + src_det_len * src_det_len)

                # 10. Calculate normalized direction components
                x_to_vec = idx / ray_len_idx
                y_to_vec = idy / ray_len_idx
                z_to_vec = src_det_len / ray_len_idx

                # 11. Apply ratios to range vector
                tmp_range_x = range_tensor * x_to_vec
                tmp_range_y = range_tensor * y_to_vec
                tmp_range_z = src - (range_tensor * z_to_vec)

                # 12. Fill coordinates into ProST_grid
                ProST_grid[cntn, cntx, cnty, :, 0] = tmp_range_x
                ProST_grid[cntn, cntx, cnty, :, 1] = tmp_range_y
                ProST_grid[cntn, cntx, cnty, :, 2] = tmp_range_z
                ProST_grid[cntn, cntx, cnty, :, 3] = 1.0

    return ProST_grid
```

**Edge Cases and Pitfalls:**
* **Zero Division:** If $src\_det\_len$ is $0$ and the pixel is at the center ($idx=0, idy=0$), $ray\_len\_idx$ becomes $0$, causing division by zero in direction calculation [S1, unofficial].
* **CPU vs CUDA Layout:** The CUDA version returns a 5D tensor $\{N, H, W, rc\_pts, 4\}$, while the CPU-only version flattens the middle dimensions to $\{N, -1, 4\}$ [S1, unofficial]. Implementers must handle this layout difference if supporting both [S1, unofficial].
* **Isotropic Pixels:** The method currently only supports isotropic pixel spacing (`pix_spacing`) [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources. The algorithm iterates over $N \times H \times W$ pixels and performs constant-time vector operations for each [G].
* **Memory Complexity:** The output tensor requires $O(N \cdot H \cdot W \cdot rc\_pts \cdot 4)$ memory [G]. Intermediate tensors like `range` are small, but the full grid is large [G].
* **Performance:** The CUDA implementation is optimized for parallel execution with block dimensions $32 \times 32$ and grid dimensions $\lceil H/32 \rceil \times \lceil W/32 \rceil$ [S1, unofficial]. The CPU version is significantly slower due to Python/C++ loop overhead [S1, unofficial].
* **Strengths:** Provides explicit, differentiable ray coordinates for volume rendering, facilitating gradient-based optimization in registration tasks [S1, unofficial].
* **Limitations:** Requires CUDA for optimal performance (CPU version is provided but less efficient) [S1, unofficial]. Assumes isotropic pixels [S1, unofficial]. The ROI is defined by min/max distances, which must be carefully chosen to cover the volume of interest [S1, unofficial].

## Background
The ProST Grid Generator was introduced as part of the Projective Spatial Transformers (ProST) framework for differentiable volume rendering and registration [S1, unofficial]. It was developed by Gao et al. and presented at MICCAI 2020 [S1, unofficial]. The method is inspired by the Spatial Transformer Network (STN) PyTorch C++ source code but implements custom geometries and kernel functions for 3D volume data [S1, unofficial]. It is used in medical image analysis, specifically for 2D/3D registration of CT scans, leveraging gradient-NCC similarity metrics [S1, unofficial].

## Sources

[S1] gaocong13/Projective-Spatial-Transformers, https://github.com/gaocong13/Projective-Spatial-Transformers, fetched 2026-11-06 (unofficial)
