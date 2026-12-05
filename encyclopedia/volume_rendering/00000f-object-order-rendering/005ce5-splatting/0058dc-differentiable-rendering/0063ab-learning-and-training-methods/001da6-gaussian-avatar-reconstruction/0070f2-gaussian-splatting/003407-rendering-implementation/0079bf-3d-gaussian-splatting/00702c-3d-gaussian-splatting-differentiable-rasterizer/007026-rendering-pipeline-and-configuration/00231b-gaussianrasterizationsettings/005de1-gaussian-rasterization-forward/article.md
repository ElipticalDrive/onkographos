# Gaussian Rasterization (Forward)
Also called: CudaRasterizer::Rasterizer::forward, Differentiable Gaussian Rasterization Forward Pass, Forward Pass of Gaussian Rasterizer, GaussianRasterizer forward pass, GaussianRasterizer.forward

## Overview
A differentiable rasterization method that projects 3D Gaussians onto a 2D image plane to produce a rendered image and per-Gaussian screen-space radii, supporting both precomputed 3D covariances and scale/rotation parameterizations [S2, unofficial][S3, unofficial]. It differs from standard rasterization by handling alpha-blended Gaussian splats via a tile-based binning and sorting strategy optimized for CUDA, enabling efficient gradient flow for training [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `means3D`: $(N, 3)$ tensor of 3D Gaussian centers.
    *   `opacities`: $(N,)$ tensor of Gaussian opacities.
    *   `colors_precomp`: $(N, C)$ tensor of precomputed colors (optional).
    *   `shs`: $(N, K, C)$ tensor of spherical harmonic coefficients (optional).
    *   `scales`: $(N, 3)$ tensor of Gaussian scales (optional).
    *   `rotations`: $(N, 4)$ tensor of Gaussian rotations (quaternions) (optional).
    *   `cov3D_precomp`: $(N, 6)$ tensor of precomputed 3D covariances (optional).
    *   `raster_settings`: A `GaussianRasterizationSettings` NamedTuple containing image dimensions, FOV, background color, scale modifier, view/projection matrices, SH degree, camera position, prefiltering flag, and debug flag [S1, unofficial].
*   **Outputs:**
    *   `color`: $(H, W, C)$ rendered image tensor.
    *   `radii`: $(N,)$ tensor of visible Gaussian radii (or empty if all culled).
    *   `num_rendered`: Total number of Gaussian instances contributing to the image [S3, unofficial].

**Data Structures:**
The implementation relies on three main state buffers allocated via callbacks:
1.  **GeometryState:**
    *   `depths`: $(P,)$ float, projected depths.
    *   `clamped`: $(P, 3)$ float, clamped coordinates.
    *   `internal_radii`: $(P,)$ float, screen-space radii.
    *   `means2D`: $(P, 2)$ float2, projected 2D centers.
    *   `cov3D`: $(P, 6)$ float, 3D covariances.
    *   `conic_opacity`: $(P, 4)$ float4, 2D conic matrix components and opacity.
    *   `rgb`: $(P, 3)$ float, computed RGB colors.
    *   `semantic_feature`: $(P, \text{NUM\_SEMANTIC\_CHANNELS})$ float, semantic features.
    *   `tiles_touched`: $(P,)$ uint32_t, tile ID for each Gaussian.
    *   `scanning_space`: Temporary space for prefix sum, size `scan_size`.
    *   `point_offsets`: $(P,)$ uint32_t, inclusive prefix sum of `tiles_touched`.
2.  **ImageState:**
    *   `accum_alpha`: $(N=H \times W,)$ float, accumulated alpha per pixel.
    *   `n_contrib`: $(N,)$ uint32_t, number of contributors per pixel.
    *   `ranges`: $(N,)$ uint2, start/end indices in sorted point list for each tile.
3.  **BinningState:**
    *   `point_list`: $(P,)$ uint32_t, sorted Gaussian indices.
    *   `point_list_unsorted`: $(P,)$ uint32_t, unsorted indices.
    *   `point_list_keys`: $(P,)$ uint32_t, sorted keys.
    *   `point_list_keys_unsorted`: $(P,)$ uint32_t, unsorted keys.
    *   `list_sorting_space`: Temporary space for radix sort.

**Steps:**
1.  **Input Validation and Initialization:**
    *   Initialize `scales`, `rotations`, `cov3D_precomp`, `shs`, `colors_precomp` as empty tensors if `None` [S1, unofficial][S2, unofficial][S3, unofficial].
    *   Validate that exactly one of `shs` or `colors_precomp` is provided; raise exception if both or neither are present [S1, unofficial][S3, unofficial].
    *   Validate that exactly one of the pair (`scales`, `rotations`) or `cov3D_precomp` is provided; raise exception if both or neither are present [S2, unofficial][S3, unofficial].
    *   If `NUM_CHANNELS != 3` and `colors_precomp` is null, raise runtime error [S3, unofficial].
    *   If `raster_settings.debug` is true, deep-copy arguments to CPU for snapshotting [S1, unofficial].
    *   Save tensors for backward pass: `colors_precomp`, `means3D`, `scales`, `rotations`, `cov3Ds_precomp`, `radii`, `sh`, `geomBuffer`, `binningBuffer`, `imgBuffer` [S1, unofficial].

2.  **Preprocessing (Forward::preprocess):**
    *   Compute focal lengths:
        $$ \text{focal\_y} = \frac{\text{height}}{2.0 \cdot \text{tan\_fovy}} $$
        $$ \text{focal\_x} = \frac{\text{width}}{2.0 \cdot \text{tan\_fovx}} $$
        where `tan_fovx` and `tan_fovy` are tangent of horizontal and vertical field of view angles passed as inputs [S3, unofficial].
    *   Allocate `GeometryState` buffers via `geometryBuffer` callback [S3, unofficial].
    *   Compute tile grid dimensions:
        $$ \text{tile\_grid}.x = \lceil \frac{\text{width} + \text{BLOCK\_X} - 1}{\text{BLOCK\_X}} \rceil $$
        $$ \text{tile\_grid}.y = \lceil \frac{\text{height} + \text{BLOCK\_Y} - 1}{\text{BLOCK\_Y}} \rceil $$
        [S3, unofficial].
    *   Allocate `ImageState` buffers via `imageBuffer` callback with size $H \times W$ [S3, unofficial].
    *   Launch `FORWARD::preprocess` kernel to transform Gaussians:
        *   Project 3D means to 2D screen space.
        *   Compute 2D covariances and conic matrices [S3, unofficial].
        *   Compute colors (from SH or precomputed) [S3, unofficial].
        *   Compute screen-space radii.
        *   Output: `geomState.means2D`, `geomState.depths`, `geomState.cov3D`, `geomState.rgb`, `geomState.conic_opacity`, `radii`, `geomState.tiles_touched` [S3, unofficial].

3.  **Binning and Sorting:**
    *   Compute inclusive prefix sum over `tiles_touched` to get `point_offsets`. Input: `tiles_touched`. Output: `point_offsets`. Temporary space: `geomState.scanning_space` [S3, unofficial].
    *   Retrieve `num_rendered` from the last element of `point_offsets` (`point_offsets[P-1]`) [S3, unofficial].
    *   Allocate `BinningState` buffers via `binningBuffer` callback with size `num_rendered` [S3, unofficial].
    *   Launch `duplicateWithKeys` kernel to create sorting keys and duplicated Gaussian indices. Key is derived from tile ID and depth. Input: `means2D`, `depths`, `point_offsets`, `radii`, `tile_grid`. Output: `binningState.point_list_keys_unsorted`, `binningState.point_list_unsorted` [S3, unofficial].
    *   Calculate bit depth for radix sort: $\text{bit} = \text{getHigherMsb}(\text{tile\_grid}.x \cdot \text{tile\_grid}.y)$ [S3, unofficial].
    *   Sort pairs of (key, index) using `cub::DeviceRadixSort::SortPairs`. Input: `point_list_keys_unsorted`, `point_list_unsorted`. Output: `point_list_keys`, `point_list`. Sort range: `num_rendered`. Bit range: 0 to $32+\text{bit}$ [S3, unofficial].

4.  **Tile Range Identification:**
    *   Zero out `imgState.ranges` array of size $\text{tile\_grid}.x \cdot \text{tile\_grid}.y$ [S3, unofficial].
    *   If `num_rendered > 0`, launch `identifyTileRanges` kernel to compute start/end indices in the sorted `point_list` for each tile. Input: `num_rendered`, `point_list_keys`. Output: `imgState.ranges` [S3, unofficial].

5.  **Rendering (Forward::render):**
    *   Determine feature pointer: if `colors_precomp` is not null, use it; otherwise use `geomState.rgb` [S3, unofficial].
    *   Launch `FORWARD::render` kernel.
        *   Inputs: `tile_grid`, `block`, `imgState.ranges`, `binningState.point_list`, `width`, `height`, `geomState.means2D`, `feature_ptr`, `semantic_feature`, `geomState.conic_opacity`, `imgState.accum_alpha`, `imgState.n_contrib`, `background` [S3, unofficial].
        *   Outputs: `out_color`, `out_feature_map` [S3, unofficial].
    *   Return rendered `color` image and `radii` of visible Gaussians [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterize_gaussians_forward(
    means3D,
    opacities,
    colors_precomp=None,
    shs=None,
    scales=None,
    rotations=None,
    cov3D_precomp=None,
    raster_settings=None
):
    # 1. Input Validation and Initialization
    if scales is None: scales = torch.Tensor([])
    if rotations is None: rotations = torch.Tensor([])
    if cov3D_precomp is None: cov3D_precomp = torch.Tensor([])
    if shs is None: shs = torch.Tensor([])
    if colors_precomp is None: colors_precomp = torch.Tensor([])

    if (shs.numel() > 0) == (colors_precomp.numel() > 0):
        raise ValueError("Exactly one of shs or colors_precomp must be provided.")

    has_cov = cov3D_precomp.numel() > 0
    has_scale_rot = scales.numel() > 0 and rotations.numel() > 0
    if has_cov == has_scale_rot:
        raise ValueError("Exactly one of (scales, rotations) or cov3D_precomp must be provided.")

    if raster_settings.debug:
        # Deep copy arguments to CPU for snapshotting [S1, unofficial]
        pass

    # 2. Preprocessing
    tan_fovx = raster_settings.tanfovx
    tan_fovy = raster_settings.tanfovy
    width = raster_settings.image_width
    height = raster_settings.image_height

    focal_y = height / (2.0 * tan_fovy)
    focal_x = width / (2.0 * tan_fovx)

    # Allocate GeometryState buffers [S3, unofficial]
    # geom_state = allocate_geometry_state(means3D.shape[0])

    BLOCK_X = 16
    BLOCK_Y = 16
    tile_grid_x = (width + BLOCK_X - 1) // BLOCK_X
    tile_grid_y = (height + BLOCK_Y - 1) // BLOCK_Y
    tile_grid = (tile_grid_x, tile_grid_y)

    # Allocate ImageState buffers [S3, unofficial]
    # img_state = allocate_image_state(width, height)

    # Launch FORWARD::preprocess kernel [S3, unofficial]
    # Computes means2D, depths, cov3D, rgb, conic_opacity, radii, tiles_touched

    # 3. Binning and Sorting
    # Compute inclusive prefix sum over tiles_touched to get point_offsets [S3, unofficial]
    # point_offsets = torch.cumsum(tiles_touched, dim=0)
    num_rendered = point_offsets[-1].item() if point_offsets.numel() > 0 else 0

    # Allocate BinningState buffers [S3, unofficial]
    # binning_state = allocate_binning_state(num_rendered)

    # Launch duplicateWithKeys kernel [S3, unofficial]
    # Creates keys from tile ID and depth

    # Radix Sort [S3, unofficial]
    # bit = get_higher_msb(tile_grid_x * tile_grid_y)
    # Sort pairs of (key, index) using cub::DeviceRadixSort::SortPairs

    # 4. Tile Range Identification
    # img_state.ranges.zero_()
    if num_rendered > 0:
        # Launch identifyTileRanges kernel [S3, unofficial]
        # Computes start/end indices in sorted point_list for each tile

    # 5. Rendering
    # feature_ptr = colors_precomp if colors_precomp.numel() > 0 else geom_state.rgb

    # Launch FORWARD::render kernel [S3, unofficial]
    # Computes out_color and out_feature_map

    # Save for backward [S1, unofficial]
    # ctx.save_for_backward(...)

    return out_color, geom_state.internal_radii
```

## Subtopics

### [GaussianPOP Error Quantification](24217-gaussianpop-error-quantification.md)
GaussianPOP Error Quantification is a method to compute the squared error contribution ($\Delta SE_k$) of each Gaussian $k$ in a sorted list $H$ of $N$ contributing Gaussians for a single pixel, avoiding full re-rendering. Unlike naive approaches requiring $M \times V$ full rendering passes (one per Gaussian per view), this method uses a 'render-once, compute-locally' strategy, substituting intractable re-renders with parallel local operations.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Dominated by the CUDA kernels for preprocessing, sorting, and rendering. The sorting step uses Radix Sort with complexity $O(N \log (\text{num\_tiles}))$ where $N$ is the number of Gaussians touching tiles [G]. The rendering step is $O(N)$ per pixel for contributing Gaussians [G].
*   **Memory:** Requires buffers for GeometryState ($O(P)$), ImageState ($O(H \times W)$), and BinningState ($O(P)$), where $P$ is the number of Gaussians [G].

**Measured Performance:**
*   Performance depends on hardware (CUDA capability), resolution, and scene density [G]. The tile-based approach scales well with resolution by limiting work to relevant tiles [G].

**Strengths and Limitations:**
*   **Strengths:** Differentiable, efficient tile-based binning, supports both precomputed covariances and scale/rotation parameterizations [S2, unofficial][S3, unofficial].
*   **Limitations:** Requires careful handling of input validation (exactly one covariance representation). Debug mode incurs overhead [S1, unofficial].

**When to Use:**
*   Use for training differentiable Gaussian splatting models where gradients through the rasterization process are needed [G].

**When Not to Use:**
*   Use standard rasterization if differentiability is not required and performance is critical without the overhead of sorting and alpha blending logic [G].

## Background
Originated from the 3D Gaussian Splatting framework for novel view synthesis [G]. The forward pass is a core component of the differentiable rasterizer, enabling end-to-end training of Gaussian attributes [G]. It builds on [GaussianRasterizationSettings](2924-gaussianrasterizationsettings.md) [S1, unofficial].

## Sources
[S1] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S2] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S3] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
