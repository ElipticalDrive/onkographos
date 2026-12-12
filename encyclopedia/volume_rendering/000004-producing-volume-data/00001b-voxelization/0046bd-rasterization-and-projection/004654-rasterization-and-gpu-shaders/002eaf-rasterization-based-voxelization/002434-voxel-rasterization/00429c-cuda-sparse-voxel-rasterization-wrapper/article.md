# CUDA Sparse Voxel Rasterization Wrapper

Also called: Plenoxel CUDA Extension, Plenoxel Implementation, PyTorch autograd wrapper for CUDA sparse voxel rasterization

## Overview
The CUDA Sparse Voxel Rasterization Wrapper is a PyTorch autograd wrapper for a CUDA extension that rasterizes sparse voxels into image space, supporting differentiable rendering with depth, normal, and distortion outputs [S1, unofficial]. It solves the problem of efficient, differentiable volume rendering for sparse voxel representations, which are not well-supported by modern autodiff libraries [S2, unofficial]. Unlike dense voxelization methods, it operates on a sparse set of voxels, leveraging gradient sparsity to maintain performance [S2, unofficial]. It builds on [Voxel Rasterization](3204-voxel-rasterization.md) by providing the high-level PyTorch interface and preprocessing logic required to feed data into the underlying CUDA kernel [S1, unofficial].

## How it works
The method consists of input validation, octree preprocessing to identify frustum-visible voxels, parameter extraction, and the invocation of the differentiable CUDA rasterization kernel [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `vox_centers`: Tensor of shape `[N, 3]`, voxel centers in world coordinates [S1, unofficial].
*   `geos`: Tensor of shape `[N, 8]`, geometric parameters for each voxel [S1, unofficial].
*   `rgbs`: Tensor of shape `[N, 3]`, color values for each voxel [S1, unofficial].
*   `subdiv_p`: Tensor of shape `[N, 1]`, subdivision probability or level indicator [S1, unofficial].
*   `n_samp_per_vox`: Integer, number of samples per voxel, must be in `[1, _C.MAX_N_SAMP]` [S1, unofficial].
*   `raster_settings`: A `RasterSettings` NamedTuple containing camera matrices, image dimensions, and loss weights [S1, unofficial].

**Outputs:**
*   `out_color`: Rendered color image [S1, unofficial].
*   `out_depth`: Rendered depth image [S1, unofficial].
*   `out_normal`: Rendered normal image [S1, unofficial].
*   `out_T`: Transmittance image [S1, unofficial].
*   `max_w`: Maximum weight (marked non-differentiable) [S1, unofficial].
*   `num_rendered`: Number of voxels rendered [S1, unofficial].
*   `binningBuffer`, `imgBuffer`: Intermediate buffers for the backward pass [S1, unofficial].

### Data Structures
**RasterSettings** NamedTuple [S1, unofficial]:
*   `color_mode` (str): Rendering mode.
*   `n_samp_per_vox` (int): Samples per voxel.
*   `image_width` (int): Image width in pixels.
*   `image_height` (int): Image height in pixels.
*   `tanfovx` (float): Tangent of horizontal field of view.
*   `tanfovy` (float): Tangent of vertical field of view.
*   `cx` (float): Principal point x-coordinate.
*   `cy` (float): Principal point y-coordinate.
*   `w2c_matrix` (torch.Tensor): World-to-camera transformation matrix.
*   `c2w_matrix` (torch.Tensor): Camera-to-world transformation matrix.
*   `bg_color` (float, default 0): Background color value.
*   `near_plane` (float, default 0.02): Near clipping plane distance.
*   `need_depth` (bool): Flag to enable depth output.
*   `need_normal` (bool): Flag to enable normal output.
*   `track_max_w` (bool): Flag to track maximum weight.
*   `lambda_R_concen` (float): Regularization weight for concentration.
*   `lambda_ascending` (float): Regularization weight for ascending order.
*   `lambda_dist` (float): Regularization weight for distortion. If `> 0`, enables distortion regularization [S1, unofficial].
*   `gt_color` (torch.Tensor, default empty): Ground truth color tensor of shape `[3, H, W]` used for color concentration loss in the backward pass [S1, unofficial].
*   `debug` (bool): Debug mode flag.

### Steps
1.  **Validate Inputs**: Check that `n_samp_per_vox` is within `[1, _C.MAX_N_SAMP]` [S1, unofficial]. Verify shapes: `vox_centers` is `[N, 3]`, `geos` is `[N, 8]`, `rgbs` is `[N, 3]`, `subdiv_p` is `[N, 1]` [S1, unofficial]. Enforce device consistency for `w2c_matrix`, `c2w_matrix`, `vox_centers`, `vox_lengths`, `geos`, `rgbs`, and `gt_color` [S1, unofficial].
2.  **Preprocess Octree Geometry**: Call the C++ extension function `_C.rasterize_preprocess` with camera matrices, image dimensions, and voxel data [S1, unofficial]. This returns `n_duplicates` (count of duplicates/visibility info) and `geomBuffer` [S1, unofficial].
3.  **Identify Voxels in Frustum**: Use `torch.where(n_duplicates > 0)[0]` to get `in_frusts_idx`, the indices of voxels visible in the current camera view [S1, unofficial].
4.  **Extract Voxel Parameters**: Gather the relevant `geos`, `rgbs`, and `subdiv_p` tensors for the visible voxels using `in_frusts_idx` [S1, unofficial].
5.  **Invoke Rasterization**: Call the CUDA kernel `_C.rasterize_voxels` with the extracted parameters and raster settings [S1, unofficial]. This returns `num_rendered`, `binningBuffer`, `imgBuffer`, `out_color`, `out_depth`, `out_normal`, `out_T`, and `max_w` [S1, unofficial].
6.  **Save for Backward**: Save `octree_paths`, `vox_centers`, `vox_lengths`, `geos`, `rgbs`, `geomBuffer`, `binningBuffer`, `imgBuffer`, `out_T`, `out_depth`, and `out_normal` to the context for the backward pass [S1, unofficial].
7.  **Mark Non-Differentiable**: Mark `max_w` as non-differentiable using `ctx.mark_non_differentiable(max_w)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import _C  # The compiled CUDA/C++ extension

def rasterize_wrapper(
    vox_centers,      # [N, 3]
    geos,             # [N, 8]
    rgbs,             # [N, 3]
    subdiv_p,         # [N, 1]
    n_samp_per_vox,   # int
    raster_settings,  # RasterSettings NamedTuple
    octree_paths,     # Tensor
    vox_lengths,      # Tensor
    ctx               # PyTorch autograd context
):
    N = vox_centers.shape[0]
    # 1. Validate inputs
    assert 1 <= n_samp_per_vox <= _C.MAX_N_SAMP
    assert vox_centers.shape == (N, 3)
    assert geos.shape == (N, 8)
    assert rgbs.shape == (N, 3)
    assert subdiv_p.shape == (N, 1)

    # Device mismatch checks [S1, unofficial]
    devices = [vox_centers.device, geos.device, rgbs.device]
    if raster_settings.gt_color.numel() > 0:
        devices.append(raster_settings.gt_color.device)
    if len(set(d.type() for d in devices)) > 1:
        raise ValueError("Device mismatch detected")

    # 2. Preprocess octree geometry
    n_duplicates, geomBuffer = _C.rasterize_preprocess(
        vox_centers, geos, subdiv_p,
        raster_settings.w2c_matrix,
        raster_settings.image_width,
        raster_settings.image_height
    )

    # 3. Identify voxels in frustum
    in_frusts_idx = torch.where(n_duplicates > 0)[0]

    # 4. Forward voxel parameters to GPU (explicit gathering)
    visible_geos = geos[in_frusts_idx]
    visible_rgbs = rgbs[in_frusts_idx]
    visible_subdiv_p = subdiv_p[in_frusts_idx]

    # 5. Invoke differentiable rasterization
    args = (
        visible_geos,
        visible_rgbs,
        visible_subdiv_p,
        n_samp_per_vox,
        raster_settings.tanfovx,
        raster_settings.tanfovy,
        raster_settings.cx,
        raster_settings.cy,
        raster_settings.w2c_matrix,
        raster_settings.c2w_matrix,
        raster_settings.bg_color,
        raster_settings.near_plane,
        raster_settings.need_depth,
        raster_settings.need_normal,
        raster_settings.track_max_w,
        raster_settings.lambda_R_concen,
        raster_settings.lambda_ascending,
        raster_settings.lambda_dist,
        raster_settings.gt_color,
        geomBuffer
    )

    num_rendered, binningBuffer, imgBuffer, out_color, out_depth, out_normal, out_T, max_w = _C.rasterize_voxels(*args)

    # 6. Save tensors for backward pass
    ctx.save_for_backward(
        octree_paths, vox_centers, vox_lengths,
        geos, rgbs, geomBuffer,
        binningBuffer, imgBuffer, out_T, out_depth, out_normal
    )

    # 7. Mark max_w as non-differentiable
    ctx.mark_non_differentiable(max_w)

    return out_color, out_depth, out_normal, out_T, max_w
```

### Parameters and Edge Cases
*   `lambda_dist`: Enables distortion regularization when `> 0` [S1, unofficial].
*   `gt_color`: Used for color concentration loss in the backward pass [S1, unofficial].
*   **Precision**: The method relies on CUDA kernels for precision; ensure `float32` consistency for coordinates and colors [S1, unofficial].
*   **Boundaries**: `near_plane` defaults to 0.02; voxels behind this plane are clipped [S1, unofficial].
*   **Degenerate Input**: If `n_duplicates` is all zeros, no voxels are rendered, and outputs should be handled as empty or background [S1, unofficial].

## Subtopics

### Differentiable Voxel Rasterization (PyTorch)
A differentiable rasterization function implemented as a PyTorch CUDA extension that converts predicted mesh vertices and faces into a volumetric voxel grid representation [S3, unofficial]. It receives vertices `(N, _, _)`, faces `(M, 3)`, and shape `(D, H, W)` [S3, unofficial]. It converts the shape to a CUDA int tensor, initializes an empty volume list, checks if vertices are on CUDA (moving them if necessary), and calls the compiled `rasterize_cuda` extension to populate the volume list [S3, unofficial].

### Voxel Initialization with Level of Detail
A voxel initialization method that places voxels at plausible locations with appropriate levels of detail, guided by multi-view geometry cues, to yield a strong starting point for per-scene optimization [S4, unofficial]. Given images `{I_i}` with cameras `{C_i}`, a pretrained model estimates pseudo geometry priors: cameras `{C̃_i}`, depth `{D̃_i}`, and confidence `{κ̃_i}` [S4, unofficial]. It utilizes level-of-detail unprojection to build per-image octrees `{V_i}` from these priors [S4, unofficial]. These per-image octrees are fused into a single octree `V_fusion` (as an initialized SVO), along with the prediction of the opacity of each fused voxel grid [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: The method is efficient due to sparse parameter updates [S2, unofficial]. Gradient sparsity is high: within the first 1-2 minutes of optimization, fewer than 10% of voxels have nonzero gradients [S2, unofficial]. In synthetic scenes, as few as 1% of voxels update per batch after the first 12800 batches (one epoch) [S2, unofficial].
*   **Memory Complexity**: Memory usage is proportional to the number of active voxels and the size of the intermediate buffers (`binningBuffer`, `imgBuffer`) [S1, unofficial].
*   **Measured Performance**: The custom CUDA extension provides dramatic speedup in training compared to prior methods, alongside real-time rendering capabilities [S2, unofficial]. A slower JAX implementation is also available for reference [S2, unofficial].
*   **Strengths**: Differentiable rendering, support for depth/normal/distortion outputs, high performance due to sparsity [S1, S2, unofficial].
*   **Limitations**: Requires custom CUDA extension compilation; not supported by standard autodiff libraries out-of-the-box [S2, unofficial].
*   **When to Use**: When rendering sparse voxel representations (e.g., Plenoxels) with differentiable gradients for optimization [S2, unofficial].
*   **When Not to Use**: When using dense voxel grids or when a pure Python/JAX implementation is required for debugging [S2, unofficial].

## Background
The custom PyTorch CUDA extension was created because sparse voxel volume rendering is not well-supported in modern autodiff libraries [S2, unofficial]. It has been adopted in various implementations, including unofficial Windows ports and research projects like Voxel2Mesh and Advancing Structured Priors for Sparse-Voxel Surface Reconstruction [S1, S3, S4, unofficial].

## Sources
[S1] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
[S3] cvlab-epfl/voxel2mesh, https://github.com/cvlab-epfl/voxel2mesh, fetched 2026-10-27 (unofficial)
[S4] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
