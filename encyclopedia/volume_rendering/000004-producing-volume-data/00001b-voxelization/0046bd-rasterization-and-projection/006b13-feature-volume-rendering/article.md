# Feature Volume Rendering

Also called: Neural Volume Rendering with Feature Volumes, Volume Rendering to 2D Feature Map, Volumetric Rendering in Feature Space

## Overview
Feature Volume Rendering projects a 3D voxel grid containing high-level semantic or structural feature vectors onto a 2D feature map using volumetric integration, rather than directly rendering RGB colors [S1, S2]. It solves the problem of decoupling scene representation from appearance, allowing a downstream 2D convolutional neural network (CNN) to decode the final image [S1, S2]. It differs from standard NeRF by outputting a feature map instead of an RGB image, relying on an explicit voxel grid for feature storage rather than implicit MLPs [S1].

## How it works
**Inputs:**
*   Camera pose $\kappa$ (origin $o$ and direction $d$) [S1, S2].
*   Voxel grid $V$ containing density $\sigma$ and feature vectors $f$ at voxel centers [S1, S2].

**Outputs:**
*   2D feature map $F_{2D}$ [S1, S2].
*   Expected depth $\hat{\rho}$ [S2].

**Data Structures:**
*   **Voxel Grid $V$**: A 3D array indexed as $V[z][y][x]$. Each voxel stores a scalar density $\sigma$ and a feature vector $f$ of dimension $D$ [S1, S2].
*   **Sampling Points**: Points $r(t)$ along rays [S1].

**Steps:**
1.  **Ray Casting**: For each pixel, define a ray $r(t) = o + td$ [S1].
2.  **Sampling**: Sample $N$ points along the ray within the scene bounds $[t_n, t_f]$ [S1, S2].
3.  **Interpolation**: For each sample point $r(t)$, trilinearly interpolate the density $\sigma(r(t))$ and feature vector $f(r(t))$ from the voxel grid $V$ [S2].
4.  **Accumulation**: Compute transmittance $T(t)$ and accumulated feature vector $F(r)$ and depth $\hat{\rho}$ using volumetric rendering equations [S1, S2].
5.  **Decoding**: Feed the resulting 2D feature map into a CNN decoder to produce the output image $\hat{i}$ [S2].

**Formulas:**
Ray equation:
$$ r(t) = o + td $$
[S1]

Transmittance (probability of light passing through previous points):
$$ T(t) = \exp\left(-\int_{t_n}^{t} \sigma(r(s)) ds\right) $$
[S1]

Accumulated Feature Vector $F(r)$ for a ray:
$$ F(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) f(r(t)) dt $$
Derived from [S1] (color accumulation) and [S2] (feature pooling). The sources describe combining feature vectors and density values via volumetric rendering to form a feature map [S1, S2].

Accumulated Depth $\hat{\rho}$:
$$ \hat{\rho} = \frac{\int_{t_n}^{t_f} T(t) \sigma(r(t)) t dt}{\int_{t_n}^{t_f} T(t) \sigma(r(t)) dt} $$
Derived from [S2] ("get the expected depth $\hat{\rho}$ along each ray from the volume rendering process") and standard volume rendering definitions [G].

**Parameters:**
*   Number of samples $N$: Not given in the sources. [G]
*   Feature vector dimension $D$: Not given in the sources. [G]
*   Integration bounds $[t_n, t_f]$: Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Precision**: Exponential transmittance can underflow for high density or large step sizes; clamp $\sigma \cdot \Delta t$ or use alpha compositing approximations [G].
*   **Boundaries**: Rays missing the voxel grid should be discarded or handled with a default background feature [G].
*   **Degenerate Input**: Zero-direction components or rays parallel to grid axes require careful AABB intersection to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def feature_volume_rendering(voxel_grid, grid_bounds, camera_origin, camera_direction, num_samples):
    # grid_bounds: (min_x, min_y, min_z, max_x, max_y, max_z)
    # voxel_grid: 3D array indexed as grid[z][y][x], each element is (density, feature_vector)
    # Returns feature_vector, depth

    def ray_aabb_intersect(origin, direction, bounds):
        t_min = -math.inf
        t_max = math.inf
        for i in range(3):
            if direction[i] == 0:
                if origin[i] < bounds[i] or origin[i] > bounds[i+3]:
                    return None, None
            else:
                t1 = (bounds[i] - origin[i]) / direction[i]
                t2 = (bounds[i+3] - origin[i]) / direction[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        if t_max < t_min:
            return None, None
        return t_min, t_max

    t_n, t_f = ray_aabb_intersect(camera_origin, camera_direction, grid_bounds)
    if t_n is None:
        return None, None

    step = (t_f - t_n) / num_samples
    feature_dim = len(voxel_grid[0][0][1])
    acc_feat = [0.0] * feature_dim
    acc_depth = 0.0
    acc_weight = 0.0
    transmittance = 1.0

    for i in range(num_samples):
        t = t_n + i * step
        point = [camera_origin[j] + t * camera_direction[j] for j in range(3)]

        sigma, feat = trilinear_interpolate(voxel_grid, point, grid_bounds)

        delta_t = step
        alpha = 1.0 - math.exp(-sigma * delta_t)
        weight = transmittance * alpha

        for k in range(feature_dim):
            acc_feat[k] += weight * feat[k]
        acc_depth += weight * t
        acc_weight += weight
        transmittance *= (1.0 - alpha)

    if acc_weight > 0:
        return [f / acc_weight for f in acc_feat], acc_depth / acc_weight
    else:
        return [0.0] * feature_dim, 0.0

def trilinear_interpolate(grid, point, bounds):
    # Standard trilinear interpolation [G]
    # grid is indexed as grid[z][y][x]
    x = (point[0] - bounds[0]) / (bounds[3] - bounds[0])
    y = (point[1] - bounds[1]) / (bounds[4] - bounds[1])
    z = (point[2] - bounds[2]) / (bounds[5] - bounds[2])
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    z = max(0.0, min(1.0, z))

    nx, ny, nz = len(grid[0][0]), len(grid[0]), len(grid)
    ix = int(x * (nx - 1))
    iy = int(y * (ny - 1))
    iz = int(z * (nz - 1))
    fx = x * (nx - 1) - ix
    fy = y * (ny - 1) - iy
    fz = z * (nz - 1) - iz

    ix = min(ix, nx - 1); iy = min(iy, ny - 1); iz = min(iz, nz - 1)

    def get_val(dx, dy, dz):
        cx, cy, cz = min(ix+dx, nx-1), min(iy+dy, ny-1), min(iz+dz, nz-1)
        return grid[cz][cy][cx]

    d00, f00 = get_val(0, 0, 0)
    d10, f10 = get_val(1, 0, 0)
    d01, f01 = get_val(0, 1, 0)
    d11, f11 = get_val(1, 1, 0)
    d001, f001 = get_val(0, 0, 1)
    d101, f101 = get_val(1, 0, 1)
    d011, f011 = get_val(0, 1, 1)
    d111, f111 = get_val(1, 1, 1)

    d00z = d00*(1-fx) + d10*fx
    f00z = [a*(1-fx)+b*fx for a,b in zip(f00,f10)]
    d01z = d01*(1-fx) + d11*fx
    f01z = [a*(1-fx)+b*fx for a,b in zip(f01,f11)]
    d001z = d001*(1-fx) + d101*fx
    f001z = [a*(1-fx)+b*fx for a,b in zip(f001,f101)]
    d011z = d011*(1-fx) + d111*fx
    f011z = [a*(1-fx)+b*fx for a,b in zip(f011,f111)]

    d0z = d00z*(1-fy) + d01z*fy
    f0z = [a*(1-fy)+b*fy for a,b in zip(f00z,f01z)]
    d1z = d001z*(1-fy) + d011z*fy
    f1z = [a*(1-fy)+b*fy for a,b in zip(f001z,f011z)]

    d = d0z*(1-fz) + d1z*fz
    f = [a*(1-fz)+b*fz for a,b in zip(f0z,f1z)]
    return d, f
```

## Subtopics

### Implicit Surface Voxelization
Defines density implicitly via neural networks; Feature Volume Rendering uses an explicit voxel grid for feature storage [G]. [Link](2379-implicit-surface-voxelization.md)

### Parametric Surface Voxelization
Represents geometry with parametric functions; Feature Volume Rendering uses a dense grid of feature vectors [G]. [Link](6032-parametric-surface-voxelization.md)

### Rasterization and GPU Shaders
Projects geometry directly to pixels via shading; Feature Volume Rendering integrates features along rays volumetrically [G]. [Link](11755-rasterization-and-gpu-shaders.md)

### Multi-Plane Projection Voxelization and Aggregation
Projects features onto 2D planes; Feature Volume Rendering projects onto a 2D feature map via 3D volumetric integration [G]. [Link](12100-multi-plane-projection-voxelization-and-aggregation.md)

### Simplicial Covering Voxelization
Uses tetrahedral meshes for representation; Feature Volume Rendering uses a regular voxel grid [G]. [Link](14628-simplicial-covering-voxelization.md)

### Forward Projection
General term for projecting 3D data to 2D; Feature Volume Rendering is a specific volumetric integration method [G]. [Link](18234-forward-projection.md)

### Scanline Projection (Nearest Neighbor)
Uses nearest voxel sampling; Feature Volume Rendering uses trilinear interpolation [G]. [Link](19549-scanline-projection-nearest-neighbor.md)

### Cylindrical Projection for Volumetric Approximation
Uses cylindrical coordinates for projection; Feature Volume Rendering uses standard Euclidean rays [G]. [Link](22715-cylindrical-projection-for-volumetric-approximation.md)

## Operating characteristics
*   **Time Complexity**: $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels. Trilinear interpolation is $O(1)$ per sample [G].
*   **Memory Complexity**: $O(V)$, where $V$ is the number of voxels, storing both density and feature vectors [G].
*   **Strengths**: Decouples geometry/structure (in the voxel grid) from appearance (in the CNN decoder) [S1, S2]. Allows for efficient decoding of multiple views or styles [G].
*   **Limitations**: Requires explicit storage of feature vectors in voxels, which can be memory-intensive for high-dimensional features [G].
*   **When to use**: When the scene structure is better represented by explicit features and a separate decoder is desired [S1, S2].
*   **When not to use**: When memory is constrained or when implicit representations are sufficient [G].

## Background
Feature Volume Rendering is based on the concept of Neural Radiance Fields (NeRF) [S1]. While standard NeRF outputs RGB colors directly, this variant outputs feature vectors, which are then decoded by a CNN [S1, S2]. The approach allows for the learning of abstract high-level concepts within the scene [S1]. It is used in scene auto-encoding pipelines [S2].

## Sources
[S1] TK-Planes: Tiered K-Planes with High Dimensional Feature Vectors for Dynamic UAV-based Scenes, https://doi.org/10.1109/IROS60139.2025.11246343, fetched 2026-10-27
[S2] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29
