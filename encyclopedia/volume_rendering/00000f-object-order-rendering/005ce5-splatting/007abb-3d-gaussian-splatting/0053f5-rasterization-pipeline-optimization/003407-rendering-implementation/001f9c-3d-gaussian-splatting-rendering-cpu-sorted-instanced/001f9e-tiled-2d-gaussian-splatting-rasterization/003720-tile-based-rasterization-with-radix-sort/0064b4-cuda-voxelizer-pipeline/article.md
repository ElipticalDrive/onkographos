# CUDA Voxelizer Pipeline

Also called: CudaVoxelizer Forward/Backward Pass, Tile-based 3D Gaussian Voxelization

## Overview
The CUDA Voxelizer Pipeline is a CUDA-accelerated method that voxelizes 3D Gaussians into a 3D grid, sorts them per tile using radix sort, and renders or backpropagates gradients via tile-based blending [S1, unofficial]. It builds on the tile-assignment and radix-sort principles of [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md).

## How it works
### Inputs and Outputs
**Inputs:**
*   Gaussian parameters: means, scales, rotations, opacities, and cov3D [S1, unofficial].
*   Voxel grid parameters: dimensions ($nVoxel_x, nVoxel_y, nVoxel_z$), physical spacing ($sVoxel_x, sVoxel_y, sVoxel_z$), and world-space center ($center_x, center_y, center_z$) [S1, unofficial].
*   Rendering parameters: tile grid dimensions, block sizes ($BLOCK3D_X, BLOCK3D_Y, BLOCK3D_Z$), scale modifier, and prefiltered flag [S1, unofficial].

**Outputs:**
*   Rendered 2D image [S1, unofficial].
*   Gradients for 3D mean position, conic matrix, and opacity [S1, unofficial].

### Data Structures
The pipeline maintains three primary state structures on the GPU:

1.  **GeometryState**: 
    *   `depths[P]`: Camera-space depth for each Gaussian.
    *   `internal_radii_x[P], internal_radii_y[P], internal_radii_z[P]`: Radii along principal axes.
    *   `means3D_norm[P]`: Normalized mean positions.
    *   `cov3D[P*6]`: Symmetric 3D covariance matrix (6 unique elements).
    *   `conic_opacity[P*7]`: Conic matrix (6 elements) and opacity (1 element).
    *   `tiles_touched[P]`: Count of tiles intersected by each Gaussian.
    *   `point_offsets[P]`: Cumulative offsets for tile ranges.
    *   `scanning_space[dynamic], scan_size[dynamic]`: Temporary buffers for sorting.

2.  **ImageState**: 
    *   `n_contrib[N]`: Number of contributing Gaussians per tile.
    *   `ranges[N]`: Start and end indices in the sorted point list for each tile, where $N = nVoxel_x \times nVoxel_y \times nVoxel_z$ [S1, unofficial].

3.  **BinningState**: 
    *   `point_list[P]`: Indices of Gaussians.
    *   `point_list_unsorted[P]`: Unsorted indices.
    *   `point_list_keys[P]`: 64-bit sort keys.
    *   `point_list_keys_unsorted[P]`: Unsorted keys.
    *   `list_sorting_space[dynamic], sorting_size[dynamic]`: Temporary buffers for sorting.

### Steps

1.  **Preprocessing**: Allocate geometry buffers and call `FORWARD::preprocess` with Gaussian parameters and voxel grid parameters, producing output buffers for norms, depths, cov3D, conic_opacity, tile_grid, and tiles_touched [S1, unofficial].
2.  **Prefix Sum**: Compute an inclusive prefix sum over `tiles_touched` to generate `point_offsets`, which indicate cumulative counts per tile [S1, unofficial].
3.  **Determine Render Count**: Retrieve `num_rendered` by copying the last element of `point_offsets` to host memory [S1, unofficial].
4.  **Allocate Binning Buffers**: Allocate binning buffers sized for `num_rendered` and reconstruct `BinningState` [S1, unofficial].
5.  **Duplicate and Key Generation**: Launch `duplicateWithKeys` kernel with $(P + 255) / 256$ blocks of 256 threads. It generates [tile | depth] keys and duplicates Gaussian indices based on radii and tile grid [S1, unofficial].
6.  **Radix Bits Calculation**: Calculate the number of radix bits: $\text{bit} = \text{getHigherMsb}(\text{tile\_grid}.x \times \text{tile\_grid}.y \times \text{tile\_grid}.z)$ [S1, unofficial].
7.  **Radix Sort**: Sort the duplicated Gaussian indices by their generated keys using a parallel radix sort over range $[0, 32 + \text{bit})$ [S1, unofficial].
8.  **Initialize Ranges**: Zero-initialize the `ranges` buffer for all tiles in `ImageState` [S1, unofficial].
9.  **Identify Tile Ranges**: If `num_rendered > 0`, launch `identifyTileRanges` kernel with $(\text{num\_rendered} + 255) / 256$ blocks of 256 threads to compute start/end indices per tile from the sorted keys [S1, unofficial].
10. **Render Forward**: Launch `FORWARD::render` kernel with tile_grid, block, ranges, point_list, voxel dimensions, means3D_norm, conic_opacity, n_contrib, and out_volume to blend Gaussians per tile [S1, unofficial].
11. **Backward Pass Reconstruction**: Reconstruct `GeometryState`, `BinningState`, and `ImageState` from provided buffers [S1, unofficial].
12. **Backward Render**: Launch `BACKWARD::render` kernel to compute loss gradients w.r.t. 3D mean position, conic matrix, and opacity [S1, unofficial].
13. **Backward Preprocess**: Select cov3D pointer: use `cov3D_precomp` if not null, otherwise fall back to `geomState.cov3D` [S1, unofficial].
14. **Backward Preprocess Kernel**: Launch `BACKWARD::preprocess` kernel to compute gradients for mean3D, cov3D, scale, and rotation [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class GeometryState:
    def __init__(self, P):
        self.depths = np.zeros(P)
        self.internal_radii_x = np.zeros(P)
        self.internal_radii_y = np.zeros(P)
        self.internal_radii_z = np.zeros(P)
        self.means3D_norm = np.zeros(P)
        self.cov3D = np.zeros(P * 6)
        self.conic_opacity = np.zeros(P * 7)
        self.tiles_touched = np.zeros(P)
        self.point_offsets = np.zeros(P)
        self.scanning_space = None
        self.scan_size = None
        self.cov3D_precomp = None
        self.gradients = None
    @staticmethod
    def from_buffers(buffers):
        return GeometryState(0)

class ImageState:
    def __init__(self, nx, ny, nz):
        self.n = nx * ny * nz
        self.n_contrib = np.zeros(self.n)
        self.ranges = np.zeros((self.n, 2), dtype=np.int32)
    @staticmethod
    def from_buffers(buffers):
        return ImageState(0, 0, 0)

class BinningState:
    def __init__(self, size):
        self.point_list = np.zeros(size, dtype=np.int32)
        self.point_list_unsorted = np.zeros(size, dtype=np.int32)
        self.point_list_keys = np.zeros(size, dtype=np.uint64)
        self.point_list_keys_unsorted = np.zeros(size, dtype=np.uint64)
        self.list_sorting_space = None
        self.sorting_size = None
    @staticmethod
    def from_buffers(buffers):
        return BinningState(0)

def get_higher_msb(x):
    return x.bit_length()

def cuda_voxelizer_pipeline_forward(gaussians, voxel_params, tile_grid, block_size):
    P = gaussians.num_gaussians
    nVoxel_x, nVoxel_y, nVoxel_z = voxel_params.dimensions
    sVoxel_x, sVoxel_y, sVoxel_z = voxel_params.spacing
    center_x, center_y, center_z = voxel_params.center

    # 1. Preprocess
    geometry = GeometryState(P)
    # [G] Launches CUDA kernel: FORWARD::preprocess(gaussians, voxel_params, geometry)
    forward_preprocess(gaussians, voxel_params, geometry)

    # 2. Prefix Sum
    tiles_touched = geometry.tiles_touched
    point_offsets = np.cumsum(tiles_touched)

    # 3. Get total rendered count
    num_rendered = point_offsets[P - 1]

    # 4. Allocate Binning State
    binning = BinningState(num_rendered)

    # 5. Duplicate and Generate Keys
    # [G] Launches CUDA kernel: duplicateWithKeys with (P + 255) // 256 blocks of 256 threads
    duplicate_with_keys(gaussians, geometry, binning, tile_grid)

    # 6. Radix Sort
    total_tiles = tile_grid.x * tile_grid.y * tile_grid.z
    bit = get_higher_msb(total_tiles)
    # [G] Launches CUDA kernel: radix sort over range [0, 32 + bit)
    radix_sort(binning.point_list_keys, binning.point_list_keys_unsorted,
               binning.point_list, binning.point_list_unsorted,
               num_rendered, 32 + bit)

    # 7. Initialize Ranges
    image = ImageState(nVoxel_x, nVoxel_y, nVoxel_z)
    image.ranges = np.zeros_like(image.ranges)

    # 8. Identify Tile Ranges
    if num_rendered > 0:
        blocks = (num_rendered + 255) // 256
        # [G] Launches CUDA kernel: identifyTileRanges with (num_rendered + 255) // 256 blocks of 256 threads
        identify_tile_ranges(binning, image, num_rendered, blocks)

    # 9. Render
    # [G] Launches CUDA kernel: FORWARD::render
    forward_render(tile_grid, block_size, image, binning, geometry, voxel_params)

    return image.rendered_output

def cuda_voxelizer_pipeline_backward(geometry, binning, image, grad_output):
    # 10. Reconstruct States
    geom_state = GeometryState.from_buffers(geometry.buffers)
    bin_state = BinningState.from_buffers(binning.buffers)
    img_state = ImageState.from_buffers(image.buffers)

    # 11. Backward Render
    # [G] Launches CUDA kernel: BACKWARD::render
    backward_render(grad_output, img_state, bin_state, geom_state)

    # 12. Backward Preprocess
    cov3D_ptr = geom_state.cov3D_precomp if geom_state.cov3D_precomp is not None else geom_state.cov3D
    # [G] Launches CUDA kernel: BACKWARD::preprocess
    backward_preprocess(grad_output, geom_state, cov3D_ptr)

    return geom_state.gradients

# Helper stubs representing GPU kernel launches
def forward_preprocess(gaussians, voxel_params, geometry): pass
def duplicate_with_keys(gaussians, geometry, binning, tile_grid): pass
def radix_sort(keys, keys_unsorted, indices, indices_unsorted, n, bits): pass
def identify_tile_ranges(binning, image, num_rendered, blocks): pass
def forward_render(tile_grid, block_size, image, binning, geometry, voxel_params): pass
def backward_render(grad_output, img_state, bin_state, geom_state): pass
def backward_preprocess(grad_output, geom_state, cov3D_ptr): pass
```

### Parameters
*   `P`: Number of 3D Gaussians [S1, unofficial].
*   `nVoxel_x, nVoxel_y, nVoxel_z`: Dimensions of the output voxel grid [S1, unofficial].
*   `sVoxel_x, sVoxel_y, sVoxel_z`: Physical size (spacing) of each voxel dimension [S1, unofficial].
*   `center_x, center_y, center_z`: World-space center coordinates of the voxel grid [S1, unofficial].
*   `scale_modifier`: Multiplicative factor applied to Gaussian scales during preprocessing [S1, unofficial].
*   `prefiltered`: Boolean flag passed to the preprocessing kernel to skip or apply pre-filtering logic [S1, unofficial].
*   `BLOCK3D_X, BLOCK3D_Y, BLOCK3D_Z`: Fixed CUDA block dimensions used to compute the tile grid size [S1, unofficial].

### Edge Cases and Pitfalls
*   **Null Radii**: If `radii_x/y/z` pointers are null, the pipeline falls back to `internal_radii` buffers to avoid segmentation faults during kernel launches [S1, unofficial].
*   **Zero Render Count**: The `identifyTileRanges` kernel is guarded by a `num_rendered > 0` check to prevent launching with zero threads or invalid memory ranges [S1, unofficial].

## Operating characteristics

## Background
The pipeline is implemented in the "Perturbed-Gaussian-Ensemble" repository [S1, unofficial].

## Sources
[S1] yulunwu0108/Perturbed-Gaussian-Ensemble, https://github.com/yulunwu0108/Perturbed-Gaussian-Ensemble, fetched 2026-10-26 (unofficial)
