# Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)


## Overview
Voxel interpolation samples values from a dense 3D volume grid at arbitrary query points using polynomial interpolation of varying orders (nearest, trilinear, triquadratic, tricubic) [S2, unofficial]. It solves the problem of converting discrete voxel data into continuous scalar fields for rendering or physics simulation [S2, unofficial]. It sets itself apart from its parent [Voxel Trilinear Interpolation (SIMD)](2564-voxel-trilinear-interpolation-simd.md) by supporting higher-order interpolation (up to tricubic) and providing a generic interface for multiple orders, rather than being restricted to trilinear [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volume grid (dense 3D array or sparse tree structure like OpenVDB/NanoVDB) and a set of query coordinates (integer `ijk` or floating-point `xyz`) [S2, unofficial].
- Output: Interpolated scalar value(s) at the query points [S2, unofficial].

**Data Structures:**
- The volume is represented as a grid tree (e.g., `TreeT` in NanoVDB) [S2, unofficial].
- Query points are stored as vectors (`Vec3f`, `Vec3d`) or integer coordinates (`CoordT`) [S2, unofficial].
- For PyTorch-style interfaces, the volume is reshaped to `(1, 1, D, H, W)` and the grid to `(1, N, 3)` [S1, unofficial].

**Steps:**
1. **Coordinate Normalization (PyTorch-style):** If using a framework like PyTorch, normalize the query bounding box to the `[-1, 1]` range [S1, unofficial].
   - Calculate center: $center = \frac{bbox_{max} + bbox_{min}}{2}$ [S1, unofficial].
   - Calculate extent: $extent = \frac{bbox_{max} - bbox_{min}}{2}$ [S1, unofficial].
   - Normalize: $bbox_{norm} = \frac{bbox - center}{extent}$ [S1, unofficial].
2. **Grid Generation:** Generate meshgrid coordinates along the normalized axes using linear spacing (e.g., `torch.linspace`) [S1, unofficial].
3. **Axis Mapping:** Reverse axis order to map XZY to ZXY, then stack and reverse again to XYZ to match framework expectations [S1, unofficial].
4. **Sampling:**
   - **Framework (PyTorch):** Call `F.grid_sample(input, grid)` with the specified mode (0=nearest, 1=trilinear, 2=quadratic) [S1, unofficial].
   - **C++ (NanoVDB/OpenVDB):** Create a sampler using a factory function `createSampler<Order, TreeT, UseCache>(acc)` [S3].
   - Call the sampler with the query coordinate: `smp(xyz)` or `smp(ijk)` [S2, unofficial].
5. **Result Extraction:** Return the interpolated value. For PyTorch, squeeze output to remove batch/channel dimensions [S1, unofficial].

**Formulas:**
- **Nearest Neighbor (Order 0):** $V(x,y,z) = V(\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor)$ [S2, unofficial].
- **Trilinear (Order 1):** $V(x,y,z) = \sum_{i,j,k \in \{0,1\}} w_i w_j w_k V(x_0+i, y_0+j, z_0+k)$, where $w_x = x - \lfloor x \rfloor$ and $x_0 = \lfloor x \rfloor$ [G].
- **Triquadratic (Order 2):** Quadratic interpolation in 3D using a 3×3×3 neighborhood [S2, unofficial].
- **Tricubic (Order 3):** Cubic interpolation in 3D using a 4×4×4 neighborhood [S2, unofficial].

**Parameters:**
- `Order`: Interpolation order. 0=Nearest, 1=Trilinear, 2=Triquadratic, 3=Tricubic [S2, unofficial].
- `mode`: Interpolation method in PyTorch. 0=nearest, 1=trilinear, 2=quadratic [S1, unofficial].
- `UseCache`: Boolean flag for caching, defaults to true [S3].
- `TreeT`: The tree type (e.g., OpenVDB/NanoVDB) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Use `Vec3f` for single precision and `Vec3d` for double precision queries [S2, unofficial].
- **Sparse Grids:** For sparse structures, ensure the accessor correctly handles inactive nodes [S3].
- **Boundary Handling:** Not given in the sources. [G] Standard implementations clamp coordinates to grid bounds or return 0.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_volume(volume, query_points, order=1):
    """
    Sample a volume at query points using specified interpolation order.
    Args:
        volume: 3D list of lists of lists (D, H, W)
        query_points: List of (x, y, z) tuples
        order: 0=Nearest, 1=Trilinear, 2=Triquadratic, 3=Tricubic
    Returns:
        List of interpolated values
    """
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    results = []
    for x, y, z in query_points:
        # Clamp to bounds [G]
        x = max(0.0, min(float(W - 1), x))
        y = max(0.0, min(float(H - 1), y))
        z = max(0.0, min(float(D - 1), z))
        ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        fx, fy, fz = x - ix, y - iy, z - iz

        if order == 0:
            results.append(volume[iz][iy][ix])
        elif order == 1:
            v000 = volume[iz][iy][ix]
            v001 = volume[iz][iy][min(ix + 1, W - 1)]
            v010 = volume[iz][min(iy + 1, H - 1)][ix]
            v011 = volume[iz][min(iy + 1, H - 1)][min(ix + 1, W - 1)]
            v100 = volume[min(iz + 1, D - 1)][iy][ix]
            v101 = volume[min(iz + 1, D - 1)][iy][min(ix + 1, W - 1)]
            v110 = volume[min(iz + 1, D - 1)][min(iy + 1, H - 1)][ix]
            v111 = volume[min(iz + 1, D - 1)][min(iy + 1, H - 1)][min(ix + 1, W - 1)]
            v00 = v000 * (1 - fx) + v100 * fx
            v01 = v001 * (1 - fx) + v101 * fx
            v10 = v010 * (1 - fx) + v110 * fx
            v11 = v011 * (1 - fx) + v111 * fx
            v0 = v00 * (1 - fy) + v10 * fy
            v1 = v01 * (1 - fy) + v11 * fy
            results.append(v0 * (1 - fz) + v1 * fz)
        elif order == 2:
            # Triquadratic interpolation using 3x3x3 neighborhood [G]
            def q_basis(f):
                return f * (f - 1) / 2, 1 - f * f, f * (f + 1) / 2
            idx_x = [max(ix - 1, 0), ix, min(ix + 1, W - 1)]
            idx_y = [max(iy - 1, 0), iy, min(iy + 1, H - 1)]
            idx_z = [max(iz - 1, 0), iz, min(iz + 1, D - 1)]
            wx0, wx1, wx2 = q_basis(fx)
            wy0, wy1, wy2 = q_basis(fy)
            wz0, wz1, wz2 = q_basis(fz)
            val = 0.0
            for k in range(3):
                wz = [wz0, wz1, wz2][k]
                for j in range(3):
                    wy = [wy0, wy1, wy2][j]
                    for i in range(3):
                        wx = [wx0, wx1, wx2][i]
                        val += volume[idx_z[k]][idx_y[j]][idx_x[i]] * wx * wy * wz
            results.append(val)
        elif order == 3:
            # Tricubic interpolation using 4x4x4 neighborhood [G]
            def c_basis(f):
                f2 = f * f
                f3 = f2 * f
                return (-f3 + 2*f2 - f)/2, (3*f3 - 5*f2 + 2)/2, (-3*f3 + 4*f2 + f)/2, (f3 - f2)/2
            idx_x = [max(ix - 1, 0), ix, min(ix + 1, W - 1), min(ix + 2, W - 1)]
            idx_y = [max(iy - 1, 0), iy, min(iy + 1, H - 1), min(iy + 2, H - 1)]
            idx_z = [max(iz - 1, 0), iz, min(iz + 1, D - 1), min(iz + 2, D - 1)]
            wx = c_basis(fx)
            wy = c_basis(fy)
            wz = c_basis(fz)
            val = 0.0
            for k in range(4):
                for j in range(4):
                    for i in range(4):
                        val += volume[idx_z[k]][idx_y[j]][idx_x[i]] * wx[i] * wy[j] * wz[k]
            results.append(val)
        else:
            raise ValueError("Unsupported interpolation order")
    return results
```

## Subtopics

### [Tricubic B-Spline Interpolation](8246-tricubic-b-spline-interpolation.md)
Tricubic B-Spline Interpolation is a high-quality method for sampling 3D volume textures using uniform cubic B-splines, providing smoother results than linear or trilinear interpolation by considering a 4x4x4 neighborhood of voxels. It sets itself apart from its parent [Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) by offering superior image quality through better preservation of high-frequency details, while distinguishing itself from [High Order Interpolation (Cubic/B-Spline)](14474-high-order-interpolation-cubic-b-spline.md) by being restricted to uniform B-splines rather than encompassing broader cubic convolution kernels.

### [SDF Grid Sampling](12658-sdf-grid-sampling.md)
SDF Grid Sampling evaluates a Signed Distance Field (SDF) at arbitrary 3D query points by storing SDF values directly in the cells of a discretized volume grid and interpolating between them. It solves the problem of querying continuous geometric surfaces from explicit voxel representations, serving as a baseline for neural implicit surface reconstruction. Unlike [Tricubic B-Spline Interpolation](8246-tricubic-b-spline-interpolation.md) or [Multi-resolution Interpolation](13755-multi-resolution-interpolation.md), which use learned latent codes or hierarchical structures to enforce smoothness, the standard dense SDF grid stores raw SDF values independently per cell, leading to potential noise without additional regularization. It builds on [Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) by applying these interpolation primitives specifically to signed distance values.

### [Bilinear Sampler](12826-bilinear-sampler.md)
The Bilinear Sampler is a differentiable operation that samples values from a dense grid (image or volume) at arbitrary floating-point coordinates using bilinear (2D) or trilinear (3D) interpolation. It bridges continuous coordinate spaces (such as ray-casting outputs or feature point locations) and discrete tensor representations. It differs from its parent [Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) by being a specific, optimized implementation of order-1 interpolation, typically exposed via deep learning frameworks with specific coordinate normalization conventions (`align_corners`) and padding modes.

### [Multi-resolution Interpolation](13755-multi-resolution-interpolation.md)
Multi-resolution interpolation is a technique for sampling volumetric data stored in hierarchical structures (such as Sparse Voxel Octrees) where adjacent blocks may have different resolutions. It solves the problem of interpolating values across block boundaries where simple trilinear interpolation fails due to non-uniform voxel spacing. It sets itself apart from standard [Voxel Interpolation](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) by dynamically adjusting the sampling grid to the finest common resolution among neighbors, ensuring smooth transitions between Level-of-Detail (LoD) boundaries.

### Voxel Sampler Factory
A factory function that creates a voxel sampler of a specific polynomial order [S3]. It allows for compact syntax in C++ code [S3].
- **Parameters:**
  - `Order`: Polynomial order for the sampler [S3].
  - `UseCache`: Boolean flag, defaults to true [S3].
- **Code:**
  ```cpp
  auto acc = grid.getAccessor();
  auto smp = nanovdb::math::createSampler<1>( acc ); [S3]
  ```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths:** Supports multiple interpolation orders, flexible interface for different frameworks (PyTorch, C++), handles sparse and dense grids [S1, unofficial][S2, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The specific implementation details described here are derived from modern libraries like PyTorch (`F.grid_sample`) and OpenVDB/NanoVDB [S1, unofficial][S3]. The factory function for creating samplers is part of the NanoVDB library [S3].

## Sources
[S1] zzilch/Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
[S2] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S3] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
