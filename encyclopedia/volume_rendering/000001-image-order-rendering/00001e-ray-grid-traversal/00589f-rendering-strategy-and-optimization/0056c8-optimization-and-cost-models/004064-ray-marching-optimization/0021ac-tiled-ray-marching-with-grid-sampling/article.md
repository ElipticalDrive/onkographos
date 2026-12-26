# Tiled Ray Marching with Grid Sampling

Also called: Python-loop renderer, Tiled rendering

## Overview
Renders a single view of a 3D volume by generating rays, sampling density via grid sampling, and accumulating attenuation, supporting tiling to manage memory usage for large images [S1, unofficial]. It differs from its siblings by explicitly decoupling the ray traversal logic from the sampling primitive, using a Python-loop structure to iterate over tiles and rays while relying on a library's `grid_sample` for interpolation, whereas [Voxel Ray Marching with Traversal Order Optimization](1251-voxel-ray-marching-with-traversal-order-optimization.md) typically integrates traversal and sampling in a single tight loop, and [Volume Ray Marching Optimization](14309-volume-ray-marching-optimization.md) focuses on broader cost models rather than this specific tiled Python-loop architecture.

## How it works
**Inputs:**
- `camera_matrix`: $(4 \times 4)$ matrix, either camera-to-world or world-to-camera [S1, unofficial].
- `ijk2ras`: $(4 \times 4)$ transformation matrix from IJK voxel space to RAS world space [S1, unofficial].
- `volume_shape`: Tuple $(I, J, K)$ representing the dimensions of the volume grid in voxels [S1, unofficial].
- `density`: Tensor of shape $(C, W, H, D)$ or $(1, C, W, H, D)$ containing volume density values [S1, unofficial].
- `ray_samples`: Integer, number of samples per ray [S1, unofficial].
- `near`, `far`: Floats or tensors $(B,)$ defining the clipping range in world units [S1, unofficial].
- `fov`: Float, vertical field of view in degrees [S1, unofficial].
- `tile_h`, `tile_w`: Integers, tile dimensions (default 256) [S1, unofficial].
- `use_beer_lambert`: Boolean, selects accumulation model [S1, unofficial].
- `density_factor`: Float, scaling factor for non-Beer-Lambert mode [S1, unofficial].
- `margin`: Float, safety margin for near/far calculation (default 30.0) [S1, unofficial].

**Outputs:**
- Color/Alpha tensor corresponding to the rendered image [S1, unofficial].

**Data Structures:**
- `dirs_cam`: Buffer of shape $(H, W, 3)$ storing normalized camera-space view directions [S1, unofficial].
- `dirs_world`: Tensor of shape $(H, W, 3)$ storing world-space view directions [S1, unofficial].
- `origin_ijk`: Tensor of shape $(3,)$ or $(B, 3)$ storing the camera position in IJK space [S1, unofficial].
- `ijk`: Tensor of shape $(D, H, W, 3)$ storing the sample coordinates in IJK space, where $D$ is `ray_samples` [S1, unofficial].

**Steps:**

1.  **Camera Setup:**
    - Determine if `camera_matrix` is camera-to-world or world-to-camera by checking the norm of the translation vector `test_pos = camera_matrix[:, :3, 3]` [S1, unofficial].
    - If `norm(test_pos) < 1.0`, invert the matrix to get `cam_to_world` [S1, unofficial].
    - Extract `cam2world` (rotation) and `cam_pos_ras` (position) from `cam_to_world` [S1, unofficial].
    - Compute `view_dir` from the third column of `cam_to_world` and normalize it [S1, unofficial].
    - Compute `near` and `far` by projecting the 8 corners of the volume bounding box (transformed from IJK to RAS) onto `view_dir` from `cam_pos_ras`, then applying `margin` [S1, unofficial].
    - Generate `dirs_cam` based on `fov` and image dimensions $(H, W)$, normalize, and store [S1, unofficial].

2.  **Ray Generation:**
    - Extract RAS-to-IJK rotation $R$ and translation $t$ from `ijk2ras` [S1, unofficial].
    - Compute scale factor $s = 2.0 / (vol\_shape - 1)$ [S1, unofficial].
    - Transform world-space directions to IJK space: $dirs_{ijk} = dirs_{world} \cdot R^T$ [S1, unofficial].
    - Transform camera position to IJK space: $origin_{ijk} = cam\_pos \cdot R^T + t$ [S1, unofficial].
    - Generate sample depths: $depths = near + (far - near) \cdot \text{linspace}(0, 1, ray\_samples)$ [S1, unofficial].
    - Compute IJK coordinates for all samples:
      $$ijk = s \cdot (origin_{ijk} + dirs_{ijk} \cdot depths) - 1$$
      This results in a tensor of shape $(D, H, W, 3)$ [S1, unofficial].

3.  **Tiled Rendering Loop:**
    - If image dimensions $(H, W)$ are smaller than $2 \cdot tile\_h \times 2 \cdot tile\_w$, render the full image in one tile [S1, unofficial].
    - Otherwise, iterate over $y$ in steps of $tile\_h$ and $x$ in steps of $tile\_w$ [S1, unofficial]:
        - Extract the sub-grid of coordinates $ijk_{tile}$ corresponding to the tile [S1, unofficial].
        - Call `render_tile` with $ijk_{tile}$ and the density tensor [S1, unofficial].
        - Concatenate outputs along $H$ and $W$ axes [S1, unofficial].

4.  **Tile Rendering (`render_tile`):**
    - Prepare density tensor for sampling by unsqueezing to $(1, C, W, H, D)$ [S1, unofficial].
    - Sample density using $F.grid\_sample(density, coords_{tile}, align\_corners=False)$ [S1, unofficial].
    - **Accumulation:**
        - If `use_beer_lambert` is True:
            - Compute optical depth $\tau = \sum (density_{tile} \cdot step\_size)$, where $step\_size = 0.1 \cdot (far - near) / ray\_samples$ [S1, unofficial].
            - If `return_tau` is True, apply Poisson noise to $\tau$ [S1, unofficial].
            - Otherwise, apply Poisson noise to $\exp(-\tau)$ and return $1 - noisy\_transmission$ [S1, unofficial].
        - If `use_beer_lambert` is False:
            - Compute $d = density\_factor \cdot density_{tile} / ray\_samples$ [S1, unofficial].
            - Compute transmission $T = \text{cumprod}(1.0 - d, dim=2)$ [S1, unofficial].
            - Compute weight $w = d \cdot T$ [S1, unofficial].
            - Compute alpha $\alpha = 1 - \prod (1.0 - d, dim=2)$ [S1, unofficial].
            - Return $(\sum w / (\sum w + 10^{-6})) \cdot \alpha$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def tiled_ray_marching(
    camera_matrix, ijk2ras, volume_shape, density, ray_samples,
    near, far, fov, tile_h=256, tile_w=256, use_beer_lambert=True,
    density_factor=1.0, margin=30.0
):
    # 1. Camera Setup
    device = camera_matrix.device
    dtype = camera_matrix.dtype
    
    # Handle batched or single camera matrix
    if camera_matrix.ndim == 3:
        cam_mat = camera_matrix
    else:
        cam_mat = camera_matrix.unsqueeze(0)
        
    # Determine orientation
    test_pos = cam_mat[:, :3, 3]
    needs_invert = torch.norm(test_pos, dim=1) < 1.0
    
    cam_to_world = torch.inverse(cam_mat)
    cam_pos_ras = torch.where(needs_invert.view(-1, 1), cam_to_world[:, :3, 3], cam_mat[:, :3, 3])
    view_dir = torch.where(needs_invert.view(-1, 1), cam_to_world[:, :3, 2], cam_mat[:, :3, 2])
    view_dir = view_dir / torch.norm(view_dir, dim=1, keepdim=True)
    
    # Compute near/far
    I, J, K = volume_shape
    corners_ijk = torch.tensor([
        [0, 0, 0], [I-1, 0, 0], [0, J-1, 0], [I-1, J-1, 0],
        [0, 0, K-1], [I-1, 0, K-1], [0, J-1, K-1], [I-1, J-1, K-1]
    ], dtype=dtype, device=device)
    
    corners_homog = torch.cat([corners_ijk, torch.ones(8, 1, device=device)], dim=1)
    corners_ras = (ijk2ras @ corners_homog.T).T[:, :3]
    
    to_corners = corners_ras.unsqueeze(0) - cam_pos_ras.unsqueeze(1)
    distances = torch.sum(to_corners * view_dir.unsqueeze(1), dim=2)
    
    near = torch.min(distances, dim=1).values - margin
    far = torch.max(distances, dim=1).values + margin
    near = torch.clamp(near, min=0.1)
    
    # Generate dirs_cam
    h, w = near.shape[0], 1 # Placeholder for H,W extraction from context or input
    # In practice, H and W are derived from the output image size or fov
    # Assuming H, W are known or derived from fov and aspect ratio
    # For this implementation, we assume H, W are passed or inferred.
    # Here we assume H, W are fixed for the example structure.
    # Note: The source implies H, W are part of the module state or input.
    # We will assume H, W are available.
    
    # Generate dirs_cam based on fov
    # This part is simplified; actual implementation requires aspect ratio handling
    # dirs_cam = ... (see source for full trigonometry)
    # For the sake of the algorithm, we assume dirs_cam is computed and normalized
    
    # 2. Ray Generation
    R = ijk2ras[:3, :3]
    t = ijk2ras[:3, 3]
    scale = 2.0 / (torch.tensor(volume_shape, dtype=dtype, device=device) - 1)
    
    # dirs_world is derived from dirs_cam and cam_to_world rotation
    # dirs_world = einsum('ij,hwj->hwi', cam2world_rot, dirs_cam)
    # For simplicity, assume dirs_world is computed
    
    dirs_ijk = dirs_world @ R.T
    origin_ijk = cam_pos_ras @ R.T + t
    
    depths = near + (far - near) * torch.linspace(0, 1, ray_samples, device=device)
    # depths shape: (B,) or (1,)
    # dirs_ijk shape: (H, W, 3)
    # origin_ijk shape: (B, 3) or (3,)
    
    # Broadcast and compute IJK
    # ijk shape: (ray_samples, H, W, 3)
    ijk = scale * (origin_ijk.unsqueeze(0).unsqueeze(0).unsqueeze(0) + 
                   dirs_ijk.unsqueeze(0) * depths[:, None, None, None]) - 1
    
    # 3. Tiled Rendering
    H, W = dirs_world.shape[:2]
    if H < 2 * tile_h and W < 2 * tile_w:
        return render_tile(ijk, density, use_beer_lambert, density_factor, step_size=(far-near)/ray_samples)
    else:
        out = []
        for y in range(0, H, tile_h):
            row = []
            for x in range(0, W, tile_w):
                y_end = min(y + tile_h, H)
                x_end = min(x + tile_w, W)
                ijk_tile = ijk[:, y:y_end, x:x_end, :]
                tile_out = render_tile(ijk_tile, density, use_beer_lambert, density_factor, step_size=(far-near)/ray_samples)
                row.append(tile_out)
            out.append(torch.cat(row, dim=2)) # Concat along W
        return torch.cat(out, dim=1) # Concat along H

def render_tile(ijk, density, use_beer_lambert, density_factor, step_size):
    # density shape: (C, W, H, D) or (1, C, W, H, D)
    # ijk shape: (D, H, W, 3)
    
    # Prepare density for grid_sample
    if density.ndim == 4:
        density = density.unsqueeze(0)
        
    # Sample density
    # grid_sample expects (N, C, H, W) or (N, C, D, H, W) for 3D
    # ijk is normalized to [-1, 1]
    dens_tile = F.grid_sample(density, ijk, align_corners=False)
    
    if use_beer_lambert:
        tau = torch.sum(dens_tile * step_size, dim=2)
        # Poisson noise application would go here
        transmission = torch.exp(-tau)
        return 1.0 - transmission
    else:
        d = density_factor * dens_tile / ray_samples
        transmission = torch.cumprod(1.0 - d, dim=2)
        weight = d * transmission
        alpha = 1.0 - torch.prod(1.0 - d, dim=2)
        w_sum = torch.sum(weight, dim=2)
        return (w_sum / (w_sum + 1e-6)) * alpha
```

**Parameters:**
- `tile_h`, `tile_w`: Default 256. Ignored if image is smaller than $2 \cdot tile\_h \times 2 \cdot tile\_w$ [S1, unofficial].
- `use_checkpointing`: Boolean. If True and training, uses `torch.utils.checkpoint.checkpoint` to save memory during backprop [S1, unofficial].
- `use_beer_lambert`: Boolean. If True, uses Beer-Lambert law; if False, uses cumulative product model [S1, unofficial].
- `scatter`: Optional scatter function. If present, scatter channels are processed separately and concatenated [S1, unofficial].
- `density_factor`: Scaling factor for non-Beer-Lambert mode [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: The use of `grid_sample` with `align_corners=False` requires careful handling of coordinate normalization to avoid boundary artifacts [S1, unofficial].
- Boundaries: The `margin` parameter is critical for ensuring rays intersect the volume; too small a margin may cause rays to miss the volume entirely [S1, unofficial].
- Degenerate Input: If `near` is negative or zero, it is clamped to 0.1 to prevent division by zero or invalid ray origins [S1, unofficial].

## Subtopics

### [Opt-in GPU Sampling for tifxyz Rendering](7397-opt-in-gpu-sampling-for-tifxyz-rendering.md)
This method accelerates the sampling step of `vc_render_tifxyz` surface rendering by offloading trilinear sampling and pyramid generation to a CUDA or ROCm GPU, while maintaining byte-identical output to the CPU reference implementation. It differs from native integration by using `LD_PRELOAD` interposition to intercept the CPU sampling function, allowing the existing C++ renderer to remain unchanged.

### [Naive PyTorch Baseline Renderer](13676-naive-pytorch-baseline-renderer.md)
The Naive PyTorch Baseline Renderer is a reference implementation for differentiable rendering that processes all primitives for every pixel sequentially using standard PyTorch tensor operations. It serves as a performance baseline to demonstrate the efficiency gains of optimized CUDA implementations, which utilize tile-based culling, per-pixel parallelism, and FP16 optimization. Unlike its siblings, it lacks spatial optimization, tile-based binning, or specialized kernels, resulting in significant memory and computational overhead.

### Image-Space Ray Casting on Multicomputers
This variant extends the tiled approach to distributed systems. It iterates over each tile, then each ray through the tile, then each ray step. If the neighbors of the current step are not located on the local node, it fetches the required macros from other nodes. If the neighbors have not been shaded, it shades them [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(H \cdot W \cdot ray\_samples)$ for sampling and accumulation, with overhead from tiling and potential communication in distributed variants [S1, unofficial][S2, unofficial].
- **Memory Complexity:** $O(tile\_h \cdot tile\_w \cdot ray\_samples)$ due to tiling, which bounds peak memory usage regardless of image size [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales well with image size due to tiling, but may suffer from overhead in Python loops compared to native CUDA kernels [S1, unofficial].
- **Strengths:** Memory efficient for large images, flexible accumulation models, easy to implement in Python/PyTorch [S1, unofficial].
- **Limitations:** Python loop overhead, potential precision issues with `grid_sample`, not optimized for distributed memory without additional communication logic [S1, unofficial][S2, unofficial].
- **When to use:** When memory is constrained for large images, or when using PyTorch for differentiable rendering [S1, unofficial].
- **When not to use:** When maximum performance is required and native CUDA kernels are feasible, or when distributed rendering is needed without custom communication logic [S1, unofficial][S2, unofficial].

## Background
The method originates from the `flashdrr` repository, which implements a Python-loop renderer for volume rendering using PyTorch [S1, unofficial]. The tiled rendering approach is a common technique to manage memory in large-scale rendering tasks [S1, unofficial]. The distributed variant, "Image-Space Ray Casting on Multicomputers," was described in a 1990 report on taxonomy and algorithms for volume rendering on multicomputers [S2, unofficial].

## Sources
[S1] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA236632: Taxonomy and Algorithms for Volume Rendering on Multicomputers, https://archive.org/details/DTIC_ADA236632, fetched 2026-10-26 (unofficial)
