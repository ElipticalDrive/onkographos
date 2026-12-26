# Cached SDF

Also called: CachedSDF, Voxel Grid SDF

## Overview
Cached SDF accelerates Signed Distance Field queries by storing quantized distance values in a voxel grid, falling back to a ground truth SDF for points outside the cache [S1, unofficial]. It differs from standard SDF primitives by trading far-field precision for significant memory savings and query speed, using Int8 quantization to compress the field [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ground truth SDF callable $S_{gt}$ returning $(d, \nabla d)$, a voxel cell size $VOXEL$ (or $resolution$), a bounding box in object frame defined by $range\_per\_dim$ with padding, and an `out_of_bounds_strategy` [S1, unofficial].
*   **Output:** A voxel grid storing quantized signed distances, and a query function returning the signed distance $d$ for any point $p$ [S1, unofficial][S2, unofficial]. The gradient $\nabla d$ is computed via finite differences [G] if required by the parent interface.

**Data Structures:**
The core structure is a 3D voxel grid of type `Int8` (8-bit signed integer) [S2, unofficial]. Grid dimensions $W \times H \times D$ are derived from the object's bounding box divided by $VOXEL$ [S1, unofficial]. A border of $PAD$ voxels (e.g., 2) surrounds the active region to handle boundary conditions [S2, unofficial]. Typical parameters include $VOXEL = 0.25$ meters, $SDF\_SCALE = 32$, $SDF\_MAX = 127$, $CHUNK = 32$ voxels, and $BEDROCK\_SAMPLES = 2$ [S2, unofficial].

**Quantization Formula:**
The signed distance $d$ at a voxel center is quantized to an 8-bit integer $v$ using the scale factor $SDF\_SCALE$ [S2, unofficial]:
$$ v = \text{clamp}\left( \text{round}\left( \frac{d}{VOXEL} \times SDF\_SCALE \right), -128, 127 \right) $$
Decoding back to distance:
$$ d_{decoded} = \frac{v}{SDF\_SCALE} \times VOXEL $$
Precision is approximately $1/32$ of a voxel within $\pm 4$ voxels of the surface [S2, unofficial].

**Query Algorithm:**
1. **Transform:** Convert query point $p$ from world frame to object frame using the inverse transformation matrix [S1, unofficial].
2. **Bounds Check:** Determine if $p$ lies within the cached voxel grid bounds [S1, unofficial].
    * If **inside**:
        * Perform trilinear interpolation of the 8 neighboring `Int8` values to get a floating-point distance $d_{cached}$ [G].
        * Compute the gradient $\nabla d$ via finite differences of the interpolated field [G].
    * If **outside**:
        * Apply the `out_of_bounds_strategy` [S1, unofficial].
        * Default strategy: Compare $p$ against the object's bounding box [S1, unofficial].
        * Alternative strategy (`LOOKUP_GT_SDF`): Query the ground truth SDF $S_{gt}(p)$ directly [S1, unofficial].
3. **Return:** Return $(d, \nabla d)$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class CachedSDF:
    def __init__(self, sdf_gt, voxel_size=0.25, scale=32, padding=2, world_to_object=None):
        self.sdf_gt = sdf_gt
        self.voxel_size = voxel_size
        self.scale = scale
        self.padding = padding
        self.world_to_object = world_to_object if world_to_object is not None else np.eye(4)
        self.grid = None
        self.bounds_min = None
        self.bounds_max = None
        self.dims = None

    def build(self, bounding_box_min, bounding_box_max):
        dims = np.ceil((bounding_box_max - bounding_box_min) / self.voxel_size).astype(int)
        self.dims = dims
        self.bounds_min = bounding_box_min
        self.bounds_max = bounding_box_max
        self.grid = np.zeros(dims, dtype=np.int8)
        for x in range(dims[0]):
            for y in range(dims[1]):
                for z in range(dims[2]):
                    p_world = bounding_box_min + np.array([x, y, z]) * self.voxel_size + self.voxel_size / 2.0
                    p_obj = self.world_to_object[:3, :3] @ p_world + self.world_to_object[:3, 3]
                    d, _ = self.sdf_gt(p_obj)
                    val = int(round(d / self.voxel_size * self.scale))
                    val = np.clip(val, -128, 127)
                    self.grid[x, y, z] = val

    def query(self, p_world):
        p_obj = self.world_to_object[:3, :3] @ p_world + self.world_to_object[:3, 3]
        coords = (p_obj - self.bounds_min) / self.voxel_size
        ix, iy, iz = coords
        if not (0 <= ix < self.dims[0] and 0 <= iy < self.dims[1] and 0 <= iz < self.dims[2]):
            d, grad = self.sdf_gt(p_obj)
            return d, grad
        ix0, iy0, iz0 = np.floor(coords).astype(int)
        ix0 = np.clip(ix0, 0, self.dims[0] - 1)
        iy0 = np.clip(iy0, 0, self.dims[1] - 1)
        iz0 = np.clip(iz0, 0, self.dims[2] - 1)
        ix1 = np.clip(ix0 + 1, 0, self.dims[0] - 1)
        iy1 = np.clip(iy0 + 1, 0, self.dims[1] - 1)
        iz1 = np.clip(iz0 + 1, 0, self.dims[2] - 1)
        fx, fy, fz = coords - np.floor(coords)
        c000 = self.grid[ix0, iy0, iz0]
        c100 = self.grid[ix1, iy0, iz0]
        c010 = self.grid[ix0, iy1, iz0]
        c110 = self.grid[ix1, iy1, iz0]
        c001 = self.grid[ix0, iy0, iz1]
        c101 = self.grid[ix1, iy0, iz1]
        c011 = self.grid[ix0, iy1, iz1]
        c111 = self.grid[ix1, iy1, iz1]
        d00 = c000 * (1 - fx) + c100 * fx
        d01 = c010 * (1 - fx) + c110 * fx
        d10 = c001 * (1 - fx) + c101 * fx
        d11 = c011 * (1 - fx) + c111 * fx
        d0 = d00 * (1 - fy) + d01 * fy
        d1 = d10 * (1 - fy) + d11 * fy
        d_cached = d0 * (1 - fz) + d1 * fz
        d_cached = d_cached / self.scale * self.voxel_size
        eps = self.voxel_size * 0.1
        dx = (self._interpolate(p_obj + np.array([eps, 0, 0])) - d_cached) / eps
        dy = (self._interpolate(p_obj + np.array([0, eps, 0])) - d_cached) / eps
        dz = (self._interpolate(p_obj + np.array([0, 0, eps])) - d_cached) / eps
        grad = np.array([dx, dy, dz])
        return d_cached, grad

    def _interpolate(self, p_obj):
        coords = (p_obj - self.bounds_min) / self.voxel_size
        ix0, iy0, iz0 = np.floor(coords).astype(int)
        ix0 = np.clip(ix0, 0, self.dims[0] - 1)
        iy0 = np.clip(iy0, 0, self.dims[1] - 1)
        iz0 = np.clip(iz0, 0, self.dims[2] - 1)
        ix1 = np.clip(ix0 + 1, 0, self.dims[0] - 1)
        iy1 = np.clip(iy0 + 1, 0, self.dims[1] - 1)
        iz1 = np.clip(iz0 + 1, 0, self.dims[2] - 1)
        fx, fy, fz = coords - np.floor(coords)
        c000 = self.grid[ix0, iy0, iz0]
        c100 = self.grid[ix1, iy0, iz0]
        c010 = self.grid[ix0, iy1, iz0]
        c110 = self.grid[ix1, iy1, iz0]
        c001 = self.grid[ix0, iy0, iz1]
        c101 = self.grid[ix1, iy0, iz1]
        c011 = self.grid[ix0, iy1, iz1]
        c111 = self.grid[ix1, iy1, iz1]
        d00 = c000 * (1 - fx) + c100 * fx
        d01 = c010 * (1 - fx) + c110 * fx
        d10 = c001 * (1 - fx) + c101 * fx
        d11 = c011 * (1 - fx) + c111 * fx
        d0 = d00 * (1 - fy) + d01 * fy
        d1 = d10 * (1 - fy) + d11 * fy
        return d0 * (1 - fz) + d1 * fz
```

**Edge Cases and Pitfalls:**
*   **Precision Loss:** Distances beyond $\pm 4$ voxels from the surface are saturated to $SDF\_MAX$ (127) or -128, losing precision for far-field queries [S2, unofficial].
*   **Out-of-Bounds:** The default bounding box comparison for out-of-bounds points always under-approximates the SDF value, but is empirically sufficient for most applications [S1, unofficial].
*   **Truncation:** Using a Truncated SDF (TSDF) variant reduces grid size significantly (e.g., 150x smaller) by only storing values within `truncation_distance` of the surface, but out-of-bounds points return the truncation value [S1, unofficial].

## Subtopics

### TSDF (Truncated SDF)
A variant where `truncation_distance` creates a smaller voxel grid covering only the near-surface region [S1, unofficial]. Out-of-bounds points return the truncation value [S1, unofficial].

### Ground Truth SDF
The underlying analytic or high-resolution SDF used to sample voxel centers during cache population and to handle out-of-bounds queries via the `LOOKUP_GT_SDF` strategy [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Query time is $O(1)$ for in-bounds points, with out-of-bounds fallback depending on the chosen strategy [S1, unofficial].
*   **Performance:** Dramatically faster than evaluating the ground truth SDF for out-of-bounds queries [S1, unofficial].
*   **Strengths:** Low memory footprint, fast query times, suitable for real-time applications [S1, unofficial][S2, unofficial].
*   **Limitations:** Loss of precision for far-field queries, under-approximation for out-of-bounds points with the default bounding box strategy [S1, unofficial][S2, unofficial].

## Background
Cached SDF was introduced to optimize SDF queries in volumetric representations, particularly in robotics and simulation contexts where frequent distance queries are needed [S1, unofficial]. It leverages spatial coherence to store values in a voxel grid, reducing computational cost of evaluating complex implicit surfaces [S1, unofficial].

## Sources
[S1] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S2] sh1ftmaker/voxel-wars, https://github.com/sh1ftmaker/voxel-wars, fetched 2026-10-28 (unofficial)
