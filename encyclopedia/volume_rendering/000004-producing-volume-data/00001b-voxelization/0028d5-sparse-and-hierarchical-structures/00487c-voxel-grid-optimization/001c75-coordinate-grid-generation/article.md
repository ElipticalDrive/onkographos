# Coordinate Grid Generation

Also called: Meshgrid Setup, Pixel coordinate grid, Pixel Coordinate Generation, NDC Pixel Coordinate Generation

## Overview
Coordinate Grid Generation produces a structured set of sample points (coordinates) within a defined spatial domain, typically mapping discrete voxel indices or pixel locations to continuous physical or Normalized Device Coordinates (NDC). It solves the problem of providing the input coordinate tensor required for downstream neural field training, Signed Distance Function (SDF) evaluation, or volumetric density estimation [S1, unofficial][S3][S4, S5, S6, unofficial]. It builds on [Voxel Grid Optimization](4131-voxel-grid-optimization.md) by explicitly handling the mapping from discrete grid indices to continuous space, serving as the foundational coordinate layout for [3D Coordinate Grid Generation](2333-3d-coordinate-grid-generation.md) and [Image Grid Sampling](15838-image-grid-sampling.md).

## How it works
### Inputs and Outputs
*   **Inputs:**
    *   `image_size` or `grid_size`: Dimensions of the grid (Width $W$, Height $H$, and optionally Depth $D$) [S1, unofficial][S3][S4, S5, S6, unofficial].
    *   `scale` or `points_distance`: Physical spacing or scaling factor for the coordinates [S3][S6, unofficial].
    *   `device`: Computation device (e.g., 'cuda', 'cpu') [S3][S6, unofficial].
    *   `info_size`: Number of channels per cell (e.g., RGB + Alpha) for 3D grids [S6, unofficial].
*   **Outputs:**
    *   `xy_grid` or `grid_coords`: A tensor of shape `[N, dim]` containing the generated coordinates, where $N$ is the total number of points ($W \times H$ or $W \times H \times D$) and `dim` is the spatial dimension (2 or 3) [S2, unofficial][S3][S4, S5, S6, unofficial].
    *   `grid_cells` (optional): For 3D grids, a learnable tensor of shape `[sx, sy, sz, info_size]` storing attributes like RGB and alpha [S6, unofficial].

### Data Structures
*   **Coordinate Tensor:** A float32 tensor of shape `[N, dim]`. Rows correspond to individual sample points, and columns correspond to spatial axes (x, y, z) [S2, S6, unofficial].
*   **Grid Cells Tensor (3D only):** A float32 tensor of shape `[sx, sy, sz, info_size]` with `requires_grad=True` for learnable attributes [S6, unofficial].

### Steps
1.  **Extract Dimensions:** Obtain width $W$, height $H$, and depth $D$ (if 3D) from the input `image_size` or `grid_size` [S3][S4, S5, S6, unofficial].
2.  **Generate Index Ranges:** Create 1D tensors for each axis representing integer indices.
    *   For 2D: $x_{idx} \in [0, W-1]$ and $y_{idx} \in [0, H-1]$ [S4, S5, unofficial].
    *   For 3D: $x_{idx} \in [0, sx-1]$, $y_{idx} \in [0, sy-1]$, $z_{idx} \in [0, sz-1]$ [S6, unofficial].
3.  **Normalize to NDC [-1, 1]:** Convert integer indices to Normalized Device Coordinates.
    *   Formula:
        $$ x_{ndc} = \frac{x_{idx} - \frac{W-1}{2}}{\frac{W-1}{2}} $$
        $$ y_{ndc} = \frac{y_{idx} - \frac{H-1}{2}}{\frac{H-1}{2}} $$
        $$ z_{ndc} = \frac{z_{idx} - \frac{D-1}{2}}{\frac{D-1}{2}} $$
    *   This maps the center index to 0 and the edges to $\pm 1$ [S4, S5, unofficial].
4.  **Create Meshgrid:** Generate a grid of coordinates using `torch.meshgrid` (or equivalent) with `indexing="ij"` to match array layout [S2, S6, unofficial].
    *   For 2D, sources often reverse the order to `(x, y)` before stacking [S3][S4, S5, unofficial].
5.  **Stack and Flatten:** Stack the coordinate dimensions along the last axis to form a tensor of shape `[H, W, 2]` (or `[D, H, W, 3]`), then reshape/flatten to `[N, dim]` [S2, unofficial][S3][S4, S5, S6, unofficial].
6.  **Apply Scaling/Offset (Optional):**
    *   If physical spacing is required, center the grid by subtracting $\lceil dim/2 \rceil - 1$ and multiply by `points_distance` [S6, unofficial].
    *   Some implementations negate the final grid coordinates (e.g., `return -xy_grid`) to align with specific camera or rendering conventions [S1, unofficial][S3][S4, S5, unofficial].
7.  **Initialize Grid Cells (3D only):** If generating a 3D voxel grid with attributes, initialize `grid_cells` of shape `[sx, sy, sz, info_size]` with `requires_grad=True` [S6, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def generate_coordinate_grid(image_size, dim=2, scale=1.0, device='cpu'):
    """
    Generates a coordinate grid in NDC space [-1, 1].
    
    Args:
        image_size: Tuple (W, H) for 2D or (W, H, D) for 3D.
        dim: Spatial dimension (2 or 3).
        scale: Scaling factor for physical coordinates (default 1.0 for NDC).
        device: Computation device.
        
    Returns:
        grid_coords: Tensor of shape [N, dim] with coordinates in [-1, 1] (or scaled).
    """
    if dim == 2:
        W, H = image_size
        # Step 2: Generate index ranges
        x_idx = torch.linspace(0, W - 1, W, device=device)
        y_idx = torch.linspace(0, H - 1, H, device=device)
        
        # Step 3: Normalize to NDC [-1, 1]
        # Formula: (idx - center) / center
        x_ndc = (x_idx - (W - 1) / 2) / ((W - 1) / 2)
        y_ndc = (y_idx - (H - 1) / 2) / ((H - 1) / 2)
        
        # Step 4: Create Meshgrid with 'ij' indexing
        # Note: Some sources reverse order to (y, x) then swap, or stack directly as (x, y)
        # Standard meshgrid(y, x) creates grids where first dim is y, second is x.
        # We want output shape [H, W, 2] with last dim [x, y]
        grid_y, grid_x = torch.meshgrid(y_ndc, x_ndc, indexing='ij')
        
        # Step 5: Stack and Flatten
        # Stack along last dimension
        grid_2d = torch.stack((grid_x, grid_y), dim=-1) # Shape [H, W, 2]
        grid_coords = grid_2d.view(-1, 2) # Shape [H*W, 2]
        
    elif dim == 3:
        W, H, D = image_size
        sx, sy, sz = W, H, D
        
        # Step 2: Generate index ranges
        x_idx = torch.arange(sx, device=device)
        y_idx = torch.arange(sy, device=device)
        z_idx = torch.arange(sz, device=device)
        
        # Step 3: Normalize to NDC [-1, 1]
        x_ndc = (x_idx - (sx - 1) / 2) / ((sx - 1) / 2)
        y_ndc = (y_idx - (sy - 1) / 2) / ((sy - 1) / 2)
        z_ndc = (z_idx - (sz - 1) / 2) / ((sz - 1) / 2)
        
        # Step 4: Create Meshgrid
        grid_x, grid_y, grid_z = torch.meshgrid(x_ndc, y_ndc, z_ndc, indexing='ij')
        
        # Step 5: Stack and Flatten
        grid_3d = torch.stack((grid_x, grid_y, grid_z), dim=-1) # Shape [sx, sy, sz, 3]
        grid_coords = grid_3d.view(-1, 3) # Shape [sx*sy*sz, 3]
        
        # Step 6: Apply Scaling (if required by specific implementation)
        # Centering adjustment as per [S6, unofficial]
        # grid_coords = grid_coords - (np.ceil(dim/2) - 1) # Note: dim here refers to spatial dim, not grid size
        # grid_coords = grid_coords * scale
        
    else:
        raise ValueError("Only 2D and 3D grids are supported.")

    # Step 6 (Optional): Negate if required by convention [S1, unofficial][S3][S4, S5, unofficial]
    # grid_coords = -grid_coords
    
    return grid_coords
```

### Parameters
*   `image_size`: Tuple of integers $(W, H)$ or $(W, H, D)$. Typical values: $(128, 128)$ for 2D, $(128, 128, 128)$ for 3D [S3][S6, unofficial].
*   `scale` / `points_distance`: Physical spacing between grid points. Default is often $0.5$ or $1.0$ [S3][S6, unofficial].
*   `info_size`: Number of channels per cell in 3D grids (e.g., 4 for RGBA). Default is 4 [S6, unofficial].

### Edge Cases and Pitfalls
*   **Division by Zero:** If $W=1$ or $H=1$, the denominator $(W-1)/2$ becomes 0. Handle by clamping or special casing [S4, unofficial].
*   **Indexing Convention:** `torch.meshgrid` defaults to `'xy'` indexing in some libraries but `'ij'` in others. Explicitly specify `indexing='ij'` to ensure correct axis alignment [S2, S6, unofficial].
*   **Negation Convention:** Some pipelines require negated coordinates (e.g., OpenGL vs. NDC conventions). Check the downstream renderer's expectation [S1, unofficial][S3][S4, S5, unofficial].
*   **Memory Usage:** For 3D grids, the number of points $N = W \times H \times D$ grows cubically. A $256^3$ grid requires $16$ million points, which may exceed GPU memory if not handled carefully [S6, unofficial].

## Subtopics

### [3D Coordinate Grid Generation](2333-3d-coordinate-grid-generation.md)
Produces a regular, structured set of 3D sample points within a defined spatial volume (e.g., AABB or unit cube) for SDF evaluation or neural field training. It explicitly handles 3D voxel centers and integer indices, building on [Coordinate Grid Generation](1273-coordinate-grid-generation.md) by extending the coordinate space to 3 dimensions.

### [CT Slice Voxel Construction](8351-ct-slice-voxel-construction.md)
Constructs a 3D grid cell (voxel) from two adjacent 2D CT slices by calculating the 3D coordinates of the 8 vertices and retrieving scalar values (Hounsfield units) from the slices. It differs by handling physical spacing and origin offsets of medical imaging data rather than assuming a normalized unit cube, and produces a dense volumetric structure suitable for marching cubes.

### [Image Grid Sampling](15838-image-grid-sampling.md)
Generates a grid of normalized coordinates and corresponding integer indices for a specified 2D shape. It provides the foundational coordinate layout used in downstream neural field and rendering pipelines [G].

### [Affine Grid Generator](17142-affine-grid-generator.md)
Computes a transformed coordinate grid by applying an affine transformation matrix $\theta$ to a base grid of normalized coordinates. It differs by applying a learnable or provided affine matrix to the coordinates, operating on continuous coordinate spaces rather than discrete voxel indices.

### Meshgrid XY
Mimics `np.meshgrid(..., indexing="xy")` in PyTorch, as `torch.meshgrid` only allows `"ij"` indexing by default [S9, unofficial]. It is implemented by calling `torch.meshgrid` and transposing the resulting tensors [S9, unofficial].

### Create Pixel Coordinate Grid
Creates a grid of pixel coordinates $(x, y)$ and frame indices for a sequence of frames, returning arrays for all frames and individual coordinate components [S10, unofficial]. It broadcasts single-frame coordinate grids across the frame dimension to create a 4D tensor of shape `(num_frames, height, width, 3)` [S10, unofficial].

### Field to Grid Evaluation
A method to convert a field (a function evaluated at arbitrary positions) into a grid (a data container) by evaluating the field for each voxel and tile and storing the results [S11, unofficial]. It uses the standard Position node or Voxel Index node as field inputs to evaluate the field based on the grid topology [S11, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the total number of grid points ($W \times H$ or $W \times H \times D$). The generation involves linear scans and meshgrid operations which are highly parallelizable on GPUs [S2, S6, unofficial].
*   **Memory Complexity:** $O(N \times dim)$ for the coordinate tensor, plus $O(N \times info\_size)$ if storing grid cells [S2, S6, unofficial].
*   **Performance:** Generation is extremely fast (milliseconds for typical resolutions) on modern GPUs due to vectorized tensor operations [S2, S6, unofficial].
*   **Strengths:** Simple, deterministic, and provides a consistent coordinate system for neural fields and rendering [S1, unofficial][S3][S4, S5, unofficial].
*   **Limitations:** Memory usage scales cubically with resolution for 3D grids, making high-resolution dense grids impractical without sparsity techniques [S6, unofficial].
*   **When to Use:** When training neural radiance fields (NeRF), evaluating SDFs, or sampling rays for volume rendering [S1, unofficial][S3][S4, S5, S6, unofficial].
*   **When Not to Use:** When memory is constrained and the scene is sparse; consider sparse hierarchical structures like [HieRarchical Sparse Radiance Grid (HrSRG)](20637-hierarchical-sparse-radiance-grid-hrsrg.md) instead [S6, unofficial].

## Background
Coordinate Grid Generation is a fundamental technique in computer graphics and neural rendering, originating from the need to sample continuous spaces for discrete evaluation. It is widely used in NeRF (Neural Radiance Fields) implementations, SDF (Signed Distance Function) modeling, and voxel-based rendering pipelines [S1, unofficial][S3][S4, S5, S6, unofficial]. The method has been standardized in various open-source repositories and academic assignments for volume rendering and neural field training [S1, S2, unofficial][S3][S4, S5, S6, S7, S8, S9, S10, unofficial].

## Sources
[S1] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S2] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S3] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S4] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S5] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S6] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S7] cvg/depthsplat, https://github.com/cvg/depthsplat, fetched 2026-10-27 (unofficial)
[S8] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
[S9] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S10] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S11] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
