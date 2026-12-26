# Flattened Ray Generation for Training

Also called: Ray Flattening, Ray Generation for Training Views

## Overview
Flattens ray indices for points sampled along rays, mapping point offsets to ray IDs [S1, unofficial]. Samples random rays and corresponding pixel colors for training from a batch of images [S4, unofficial].

## How it works
The method processes a set of training images and camera poses to produce flattened tensors of ray origins, directions, view directions, and target RGB values [S2, unofficial]. It supports both regular grid-based scenes and irregular shapes, and can downsample rays to reduce memory usage [S2, unofficial].

### Inputs and Outputs
**Inputs:**
- `rgb_tr`: Tensor of training images, shape `[B, V, H, W, 3]` or list of images [S2, unofficial].
- `train_poses`: List or tensor of camera-to-world transformation matrices (`c2w`) [S2, unofficial].
- `K`: Intrinsic camera matrix, shape `[3, 3]` [S2, unofficial].
- `world_size`: Size of the voxel grid, used for sampling step calculation [S3, unofficial].
- `xyz_min`, `xyz_max`: Bounding box of the scene [S3, unofficial].
- `near`, `far`: Near and far plane distances for ray clipping [S3, unofficial].
- `stepsize`: Base step size for ray sampling [S3, unofficial].
- `downrate`: Downsampling factor for rays [S2, unofficial].
- `irregular_shape`: Boolean flag indicating if images have varying dimensions [S3, unofficial].
- `DEVICE`: Target device (e.g., `cuda`) [S2, unofficial].

**Outputs:**
- `rays_o_tr`: Flattened ray origins, shape `[N, 3]` [S2, unofficial].
- `rays_d_tr`: Flattened ray directions, shape `[N, 3]` [S2, unofficial].
- `viewdirs_tr`: Flattened view directions, shape `[N, 3]` [S2, unofficial].
- `rgb_tr`: Flattened target RGB colors, shape `[N, 3]` [S2, unofficial].
- `imsz`: List of image sizes (number of pixels per image) [S2, unofficial].
- `res`: Integer tensor of shape `[M]`, containing the ray index for each point [S1, unofficial].

### Data Structures
- `rays_o_tr`, `rays_d_tr`, `viewdirs_tr`, `rgb_tr`: PyTorch tensors on the target device [S2, unofficial].
- `imsz`: List of integers, storing `H*W` for each image in the training set [S2, unofficial].
- `top`: Integer, current offset in the flattened tensors [S2, unofficial].
- `rays`: Tensor of shape `[N, 2]`, containing `(point_offset, point_count)` for each ray [S1, unofficial].
- `M`: Scalar integer, total count of points [S1, unofficial].

### Steps
1. Calculate total number of pixels $N = \sum (\text{im.shape}[0] \times \text{im.shape}[1])$ across all training images [S2, unofficial].
2. Initialize `rays_o_tr`, `rays_d_tr`, `viewdirs_tr`, and `rgb_tr` as zero tensors of shape `[N, 3]` on the target device [S2, unofficial].
3. Iterate over each training pose `c2w` in `train_poses` and corresponding image `img` [S2, unofficial].
4. Generate rays for the view using camera intrinsics `K` and pose `c2w` to obtain `rays_o`, `rays_d`, and `viewdirs` [S2, unofficial].
5. Calculate $n = H \times W$ [S2, unofficial].
6. Copy flattened data into output tensors starting at index `top`: `rgb_tr[top:top+n].copy_(img.flatten(0,1))`, `rays_o_tr[top:top+n].copy_(rays_o.flatten(0,1).to(DEVICE))`, `rays_d_tr[top:top+n].copy_(rays_d.flatten(0,1).to(DEVICE))`, `viewdirs_tr[top:top+n].copy_(viewdirs.flatten(0,1).to(DEVICE))` [S2, unofficial].
7. Update indices: `imsz.append(n)`, `top += n` [S2, unofficial].
8. Split `rays_o_tr` and `rays_d_tr` by `imsz` [S3, unofficial].
9. If `irregular_shape` is true, split rays by 10000; else downsample by `downrate`, flatten, and split by 10000 [S3, unofficial].
10. Ensure rays are on CUDA and contiguous [S1, unofficial].
11. Allocate `res` as zeros of shape `[M]` on CUDA [S1, unofficial].
12. Call CUDA backend function `flatten_rays` with `rays`, `N`, `M`, and output buffer `res` [S1, unofficial].
13. Rearrange origins and directions to shape `(batch, view*grid_elements, dim)` [S4, unofficial].
14. Calculate total possible rays: `num_possible_rays = v * prod(grid_shape)` [S4, unofficial].
15. Sample random ray indices: `ray_indices = torch.randint(num_possible_rays, (b, num_rays), device=device)` [S4, unofficial].
16. Create batch indices: `batch_indices = repeat(torch.arange(b, device=device), "b -> b n", n=num_rays)` [S4, unofficial].
17. Index origins, directions, and pixels using `batch_indices` and `ray_indices` [S4, unofficial].

### Formulas
- **Ray Sampling Step** (for volume rendering):
  $$
  \begin{aligned}
  N_{\text{samples}} &= \lfloor \| \text{world\_size} + 1 \| / \text{stepsize} \rfloor + 1 \\
  \text{vec} &= \text{where}(rays\_d == 0, 1e-6, rays\_d) \\
  \text{rate\_a} &= (\text{xyz\_max} - rays\_o) / \text{vec} \\
  \text{rate\_b} &= (\text{xyz\_min} - rays\_o) / \text{vec} \\
  t_{\text{min}} &= \text{clamp}(\text{amin}(\text{rate\_a}, \text{rate\_b}), \text{min}=near, \text{max}=far) \\
  t_{\text{max}} &= \text{clamp}(\text{amax}(\text{rate\_a}, \text{rate\_b}), \text{min}=near, \text{max}=far) \\
  \text{step} &= \text{stepsize} \cdot \text{voxel\_size} \cdot \text{rng} \\
  \text{interpx} &= t_{\text{min}}[..., \text{None}] + \text{step} / \|rays\_d\| \\
  \text{rays\_pts} &= rays\_o[..., \text{None}, :] + rays\_d[..., \text{None}, :] \cdot \text{interpx}[..., \text{None}]
  \end{aligned}
  $$
  [S3, unofficial]

### Parameters
- `near`: Near plane distance [S3, unofficial].
- `far`: Far plane distance [S3, unofficial].
- `stepsize`: Step size for sampling [S3, unofficial].
- `downrate`: Downsampling rate for rays [S2, unofficial].
- `irregular_shape`: Boolean flag for irregular ray shapes [S3, unofficial].
- `rays`: Tensor of shape `[N, 2]`, containing `(point_offset, point_count)` for each ray [S1, unofficial].
- `M`: Scalar integer, total count of points [S1, unofficial].
- `rng`: Float tensor of range(`N_samples`), shape `[1, N_samples]` [S3, unofficial].
- `count`: Zero tensor with same shape as density grid [S3, unofficial].

### Edge Cases and Pitfalls
- **Precision**: When `rays_d` is zero, a small epsilon (`1e-6`) is used to avoid division by zero in step calculation [S3, unofficial].
- **Boundaries**: Ray clipping to `near` and `far` planes is essential to prevent sampling outside the scene bounds [S3, unofficial]. The `far` parameter is overwritten to `1e9` in some implementations [S3, unofficial].
- **Memory**: Flattening all rays into a single tensor can consume significant GPU memory for high-resolution datasets [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def get_training_rays_flatten(rgb_tr, train_poses, K, world_size, xyz_min, xyz_max, 
                              near, far, stepsize, downrate=1, irregular_shape=False, 
                              DEVICE='cuda'):
    """
    Generate flattened ray tensors for training.
    
    Args:
        rgb_tr: Tensor of shape [B, V, H, W, 3] or list of images.
        train_poses: Tensor of shape [B*V, 4, 4] or list of c2w matrices.
        K: Intrinsic matrix [3, 3].
        world_size: Size of the voxel grid.
        xyz_min, xyz_max: Scene bounding box.
        near, far: Near and far plane distances.
        stepsize: Base step size.
        downrate: Downsampling factor.
        irregular_shape: Flag for irregular image sizes.
        DEVICE: Target device.
        
    Returns:
        rays_o_tr, rays_d_tr, viewdirs_tr, rgb_tr_flat, imsz
    """
    # Calculate total number of pixels
    if isinstance(rgb_tr, list):
        imsz = [im.shape[0] * im.shape[1] for im in rgb_tr]
        N = sum(imsz)
    else:
        B, V, H, W, _ = rgb_tr.shape
        imsz = [H * W] * (B * V)
        N = B * V * H * W
        
    # Initialize output tensors
    rays_o_tr = torch.zeros(N, 3, device=DEVICE)
    rays_d_tr = torch.zeros(N, 3, device=DEVICE)
    viewdirs_tr = torch.zeros(N, 3, device=DEVICE)
    rgb_tr_flat = torch.zeros(N, 3, device=DEVICE)
    
    top = 0
    for i, (c2w, img) in enumerate(zip(train_poses, rgb_tr.flatten(0,1))):
        H, W = img.shape[0], img.shape[1]
        
        # Generate rays for this view
        rays_o, rays_d, viewdirs = get_rays_of_a_view(H, W, K, c2w, DEVICE)
        
        # Flatten and copy
        n = H * W
        rgb_tr_flat[top:top+n].copy_(img.flatten(0,1))
        rays_o_tr[top:top+n].copy_(rays_o.flatten(0,1).to(DEVICE))
        rays_d_tr[top:top+n].copy_(rays_d.flatten(0,1).to(DEVICE))
        viewdirs_tr[top:top+n].copy_(viewdirs.flatten(0,1).to(DEVICE))
        
        top += n
        
    return rays_o_tr, rays_d_tr, viewdirs_tr, rgb_tr_flat, imsz

def get_rays_of_a_view(H, W, K, c2w, DEVICE):
    """
    Helper function to generate rays for a single view.
    """
    # Create pixel coordinates
    i, j = torch.meshgrid(torch.arange(W, device=DEVICE), torch.arange(H, device=DEVICE), indexing='ij')
    dirs = torch.stack([(i - K[0,2])/K[0,0], (j - K[1,2])/K[1,1], torch.ones_like(i)], dim=-1)
    
    # Transform to world space
    rays_d = (dirs @ c2w[:3,:3].T).to(DEVICE)
    rays_o = c2w[:3,3].expand_as(rays_d).to(DEVICE)
    
    # Normalize directions
    rays_d = F.normalize(rays_d, dim=-1)
    
    # View directions (same as rays_d for perspective)
    viewdirs = rays_d
    
    return rays_o, rays_d, viewdirs
```

## Subtopics

### Precomputed Ray Buffering
Precomputed Ray Buffering stores all rays and RGB values in CPU RAM before training [S5, unofficial]. It iterates over training images, computes rays for each, and concatenates them into large tensors (`self.all_rays` of shape `(B, 8)` and `self.all_rgbs` of shape `(B, 3)`) [S5, unofficial]. This approach simplifies the training loop by providing pre-computed data but can exhaust CPU RAM for high-resolution datasets (e.g., 800x800) [S5, unofficial]. Validation and test splits often bypass this buffer to save memory [S5, unofficial].

### Lidar Ray Generation
Lidar Ray Generation generates 3D direction vectors for lidar rays based on predefined pitch and azimuth angles [S6, unofficial]. It computes initial pitch angles for $k=0$ to $9$ using the formula $\pi/2 - \arctan(k+1)$, extends them by adding the delta of the last two angles until the angle exceeds $0.21$ radians, and iterates azimuth angles from $0$ to $359$ degrees [S6, unofficial]. Ray direction components are computed as $x = \cos(\text{pitch}) \cdot \cos(\text{azimuth})$, $y = \cos(\text{pitch}) \cdot \sin(\text{azimuth})$, $z = \sin(\text{pitch})$ [S6, unofficial]. The lidar FOV pitch range is $[0.2107773983152201, -0.5439104895672159]$ radians [S6, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ for initial ray generation, where $N$ is the total number of pixels [G].
- **Memory Complexity**: $O(N)$ for storing flattened rays and colors [G].
- **Performance**: Efficient for training as it avoids per-batch ray generation overhead [G].
- **Strengths**: Simplifies data loading, enables random ray sampling across the entire dataset [G].
- **Limitations**: High memory consumption, especially for high-resolution images [S5, unofficial].
- **When to Use**: When training on a fixed dataset with manageable memory requirements [G].
- **When Not to Use**: When memory is constrained or when dealing with extremely high-resolution images [S5, unofficial].

## Background
Not given in the sources.

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] sjtuytc/UnboundedNeRFPytorch, https://github.com/sjtuytc/UnboundedNeRFPytorch, fetched 2026-10-26 (unofficial)
[S3] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
[S4] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S5] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S6] GitHub - moonseokha/StreamOcc: StreamOcc: Streaming Dense Voxel ..., https://github.com/moonseokha/streamOcc, fetched 2026-10-30 (unofficial)
