# ProST Grid Generator

Also called: ProSTGrid, Projective Spatial Transformer Grid Generator

## Overview
The ProST Grid Generator computes 3D ray coordinates for volume rendering by projecting from a source point through a 2D detector plane, creating a tensor suitable for differentiable volume rendering [S1, unofficial]. It generates a structured grid of homogeneous coordinates that map 2D image pixels to 3D rays defined by a minimum and maximum distance from the source, enabling differentiable registration and reconstruction by providing explicit sampling locations for neural fields [S1, unofficial].

## How it works
**Inputs:**
*   `theta`: A PyTorch tensor used to clone device, dtype, and other tensor properties [S1, unofficial].
*   `size`: A tensor representing the projection image dimensions, specifically height $H$ and width $W$ [S1, unofficial].
*   `dist_min`, `dist_max`: Float values defining the inner and outer radius of the grid Region of Interest (ROI) along the ray [S1, unofficial].
*   `src`: The normalized source z-coordinate [S1, unofficial].
*   `det`: The normalized detector plane z-coordinate [S1, unofficial].
*   `pix_spacing`: The normalized 2D pixel spacing (assumed isotropic) [S1, unofficial].
*   `step_size`: The ray casting sampling step size [S1, unofficial].
*   `align_corners`: Boolean flag (passed to the function, though not explicitly used in the visible CPU logic for coordinate calculation) [S1, unofficial].

**Outputs:**
*   `ProST_grid`: A tensor of shape $\{N, H, W, rc\_pts, 4\}$ on CUDA, or $\{N, -1, 4\}$ (flattened $H \times W \times rc\_pts$) on CPU-only implementations, where $N$ is the batch size and $rc\_pts$ is the number of ray casting points [S1, unofficial]. The last dimension contains homogeneous coordinates $(x, y, z, w)$ [S1, unofficial].

**Data Structures:**
*   `range`: A 1D tensor of ray lengths.
*   `ProST_grid`: A 5D tensor initialized with zeros.

**Parameters:**
*   $N$: Batch size.
*   $H$: Projection height.
*   $W$: Projection width.
*   $rc\_pts$: Number of points along each ray, determined by the range vector size.
*   $src\_det\_len$: Distance between source and detector, calculated as $|src - det|$ [S1, unofficial].

**Algorithm:**

1.  Calculate the source-to-detector distance:
    $$ src\_det\_len = |src - det| $$
2.  Generate the sampling range vector for ray lengths. The vector spans from $dist\_min - step\_size$ to $dist\_max + step\_size$ with increment $step\_size$:
    $$ range = \text{torch::range}(dist\_min - step\_size, dist\_max + step\_size, step\_size, \text{options from } theta) $$
    Let $rc\_pts$ be the size of $range$.
3.  Initialize the output tensor `ProST_grid` with shape $\{N, H, W, rc\_pts, 4\}$ using the data type and device options from `theta` [S1, unofficial].
4.  For each batch index $cntn$ from $0$ to $N-1$:
5.  For each projection height index $cntx$ from $0$ to $H-1$:
6.  Calculate the current pixel x-coordinate in the projection plane ($idx$):
    $$ idx = -pix\_spacing \times \frac{H}{2} + cntx \times pix\_spacing $$
7.  For each projection width index $cnty$ from $0$ to $W-1$:
8.  Calculate the current pixel y-coordinate in the projection plane ($idy$):
    $$ idy = -pix\_spacing \times \frac{W}{2} + cnty \times pix\_spacing $$
9.  Calculate the length of the ray-casting line connecting the source to the current pixel ($ray\_len\_idx$):
    $$ ray\_len\_idx = \sqrt{idx^2 + idy^2 + src\_det\_len^2} $$
10. Calculate the normalized direction components:
    $$ x\_to\_vec = \frac{idx}{ray\_len\_idx} $$
    $$ y\_to\_vec = \frac{idy}{ray\_len\_idx} $$
    $$ z\_to\_vec = \frac{src\_det\_len}{ray\_len\_idx} $$
11. Compute the temporary coordinate vectors by scaling the `range` vector:
    $$ tmp\_range\_x = range \times x\_to\_vec $$
    $$ tmp\_range\_y = range \times y\_to\_vec $$
    $$ tmp\_range\_z = src - (range \times z\_to\_vec) $$
    *Note: The z-component uses subtraction from `src` because the ray direction z-component is positive towards the detector, but the coordinate system implies the source is at `src` and the ray extends away. The source code explicitly uses `src - range * z_to_vec` [S1, unofficial].*
12. Fill the `ProST_grid` tensor at indices `[cntn, cntx, cnty, :, :]`:
    *   Set x-coordinates (index 0): `ProST_grid[cntn, cntx, cnty, :, 0] = tmp_range_x`
    *   Set y-coordinates (index 1): `ProST_grid[cntn, cntx, cnty, :, 1] = tmp_range_y`
    *   Set z-coordinates (index 2): `ProST_grid[cntn, cntx, cnty, :, 2] = tmp_range_z`
    *   Set w-coordinate (index 3): `ProST_grid[cntn, cntx, cnty, :, 3] = 1.0`

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def prost_grid_generator(theta, size, dist_min, dist_max, src, det, pix_spacing, step_size):
    """
    Generates a ProST grid for volume rendering.
    
    Args:
        theta: Tensor for device/dtype inference.
        size: Tensor [H, W] or similar representing image size.
        dist_min: Float, min distance from source.
        dist_max: Float, max distance from source.
        src: Float, source z-coordinate.
        det: Float, detector z-coordinate.
        pix_spacing: Float, pixel spacing.
        step_size: Float, ray sampling step size.
        
    Returns:
        ProST_grid: Tensor of shape (N, H, W, rc_pts, 4) or flattened equivalent.
    """
    # Extract dimensions
    # Note: 'size' in the source is used as proj_img.size(). 
    # Assuming size is a tuple/list or tensor containing H and W.
    if isinstance(size, torch.Tensor):
        H, W = size[0], size[1]
    else:
        H, W = size
    
    # Get batch size from theta or assume 1 if not specified in this simplified view.
    # The source code passes N explicitly to the CUDA/C++ function.
    # Here we assume theta has a batch dimension or we infer N.
    # In the provided C++ snippet, N is an explicit argument.
    # We will assume N=1 for this pure Python implementation unless theta has batch dim.
    # If theta is just for dtype/device:
    device = theta.device
    dtype = theta.dtype
    
    # 1. Calculate source-detector length
    src_det_len = abs(src - det)
    
    # 2. Generate range tensor
    # torch.arange(start, end, step)
    # The source uses torch::range(dist_min-step_size, dist_max+step_size, step_size)
    # This implies an exclusive end or inclusive? Standard range usually excludes end.
    # We use arange.
    range_tensor = torch.arange(
        dist_min - step_size, 
        dist_max + step_size, 
        step_size, 
        device=device, 
        dtype=dtype
    )
    rc_pts = range_tensor.size(0)
    
    # 3. Initialize ProST_grid
    # Shape: {N, H, W, rc_pts, 4}
    # We assume N=1 for this standalone function. 
    # In the full implementation, N is a loop variable.
    N = 1 
    ProST_grid = torch.zeros((N, H, W, rc_pts, 4), device=device, dtype=dtype)
    
    # 4. Precompute pixel coordinates to avoid repeated multiplication in loops
    # x coordinates for each row (cntx)
    # idx = -pix_spacing * H/2 + cntx * pix_spacing
    x_coords = torch.arange(H, device=device, dtype=dtype) * pix_spacing - pix_spacing * (H / 2.0)
    
    # y coordinates for each col (cnty)
    # idy = -pix_spacing * W/2 + cnty * pix_spacing
    y_coords = torch.arange(W, device=device, dtype=dtype) * pix_spacing - pix_spacing * (W / 2.0)
    
    # 5. Vectorized calculation
    # Expand dimensions for broadcasting
    # x_coords: (H, 1)
    # y_coords: (1, W)
    x_expanded = x_coords.unsqueeze(1) # (H, 1)
    y_expanded = y_coords.unsqueeze(0) # (1, W)
    
    # Calculate ray length for each pixel
    # ray_len_idx = sqrt(idx^2 + idy^2 + src_det_len^2)
    ray_len = torch.sqrt(x_expanded**2 + y_expanded**2 + src_det_len**2) # (H, W)
    
    # Direction components
    x_to_vec = x_expanded / ray_len # (H, W)
    y_to_vec = y_expanded / ray_len # (H, W)
    z_to_vec = src_det_len / ray_len # (H, W)
    
    # Range tensor shape: (rc_pts,)
    # We need to broadcast range to (H, W, rc_pts)
    # range_tensor.unsqueeze(0).unsqueeze(0) -> (1, 1, rc_pts)
    range_expanded = range_tensor.unsqueeze(0).unsqueeze(0) # (1, 1, rc_pts)
    
    # Calculate coordinates
    # tmp_range_x = range * x_to_vec
    tmp_range_x = range_expanded * x_to_vec.unsqueeze(2) # (H, W, rc_pts)
    
    # tmp_range_y = range * y_to_vec
    tmp_range_y = range_expanded * y_to_vec.unsqueeze(2) # (H, W, rc_pts)
    
    # tmp_range_z = src - range * z_to_vec
    tmp_range_z = src - (range_expanded * z_to_vec.unsqueeze(2)) # (H, W, rc_pts)
    
    # Fill the grid
    # ProST_grid[0, :, :, :, 0] = tmp_range_x
    # ProST_grid[0, :, :, :, 1] = tmp_range_y
    # ProST_grid[0, :, :, :, 2] = tmp_range_z
    # ProST_grid[0, :, :, :, 3] = 1.0
    
    ProST_grid[0, :, :, :, 0] = tmp_range_x
    ProST_grid[0, :, :, :, 1] = tmp_range_y
    ProST_grid[0, :, :, :, 2] = tmp_range_z
    ProST_grid[0, :, :, :, 3] = 1.0
    
    return ProST_grid
```

**Edge Cases and Pitfalls:**
*   **Zero Division:** If $src\_det\_len$ is 0 and the pixel is at the center ($idx=0, idy=0$), $ray\_len\_idx$ becomes 0, causing division by zero in direction calculation. The source assumes a valid geometric setup where the source is not on the detector plane at the center pixel [S1, unofficial].
*   **CPU vs CUDA Layout:** The CUDA version returns a 5D tensor $\{N, H, W, rc\_pts, 4\}$, while the CPU-only version flattens the middle dimensions to $\{N, -1, 4\}$ [S1, unofficial]. Implementers must handle this layout difference if supporting both.
*   **Isotropic Pixels:** The method currently only supports isotropic pixel spacing (`pix_spacing`) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm iterates over $N \times H \times W$ pixels and performs constant-time vector operations for each. The complexity is $O(N \cdot H \cdot W \cdot rc\_pts)$ for the final assignment, but the vectorized approach reduces the constant factor significantly. The CPU implementation uses nested loops which is $O(N \cdot H \cdot W \cdot rc\_pts)$ with high overhead.
*   **Memory Complexity:** The output tensor requires $O(N \cdot H \cdot W \cdot rc\_pts \cdot 4)$ memory. Intermediate tensors like `range` are small, but the full grid is large.
*   **Performance:** The CUDA implementation is optimized for parallel execution with block dimensions $32 \times 32$ [S1, unofficial]. The CPU version is significantly slower due to Python/C++ loop overhead.
*   **Strengths:** Provides explicit, differentiable ray coordinates for volume rendering, facilitating gradient-based optimization in registration tasks [S1, unofficial].
*   **Limitations:** Requires CUDA for optimal performance (CPU version is provided but less efficient). Assumes isotropic pixels. The ROI is defined by min/max distances, which must be carefully chosen to cover the volume of interest [S1, unofficial].

## Background
The ProST Grid Generator was introduced as part of the Projective Spatial Transformers (ProST) framework for differentiable volume rendering and registration [S1, unofficial]. It was developed by Gao et al. and presented at MICCAI 2020 [S1, unofficial]. The method is inspired by the Spatial Transformer Network (STN) PyTorch C++ source code but implements custom geometries and kernel functions for 3D volume data [S1, unofficial]. It is used in medical image analysis, specifically for 2D/3D registration of CT scans, leveraging gradient-NCC similarity metrics [S1, unofficial].

## Sources

[S1] gaocong13/Projective-Spatial-Transformers, https://github.com/gaocong13/Projective-Spatial-Transformers, fetched 2026-11-06 (unofficial)
