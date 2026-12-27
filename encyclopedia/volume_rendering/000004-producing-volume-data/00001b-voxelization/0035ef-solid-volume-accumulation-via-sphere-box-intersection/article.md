# Solid Volume Accumulation via Sphere-Box Intersection

Also called: Accumulate Clipped Solid Volume (NumPy), Solid Volume Accumulation

## Overview
This method computes the exact volume of the intersection between a sphere (defined by a center point and radius) and an axis-aligned voxel box, accumulating these values into a discrete voxel grid [S1, unofficial].

## How it works
**Inputs:**
- `points`: Array of sphere centers, shape $(N, 3)$.
- `radii`: Array of sphere radii, shape $(N,)$.
- `mins`: Array of minimum bounds of the voxel grid, shape $(3,)$.
- `voxel_size`: Scalar size of a voxel edge.
- `dims`: Array of grid dimensions $(N_x, N_y, N_z)$.
- `unique_linear`: Array of linear indices for occupied voxels.
- `box_min`, `box_max`: Arrays defining the world-space bounds of each occupied voxel, indexed by compact index [S1, unofficial].
- `order`: Integer order for Gaussian quadrature.

**Outputs:**
- `solid_by_voxel`: Dense NumPy array of shape $(M,)$ where $M$ is the number of unique occupied voxels, containing the accumulated intersection volume [S1, unofficial].

**Data Structures:**
- `linear_to_compact`: Dictionary mapping global linear voxel index to compact array index [S1, unofficial].
- `solid_by_voxel`: NumPy array of `float64` [S1, unofficial].

**Algorithm:**
1. **Precompute Quadrature:** Generate Legendre-Gauss nodes and weights for the specified `order` [S1, unofficial].
2. **Map Indices:** Create `linear_to_compact` mapping each linear index in `unique_linear` to its position in the compact output array [S1, unofficial].
3. **Initialize Output:** Create `solid_by_voxel` of zeros with length equal to `len(unique_linear)` [S1, unofficial].
4. **Iterate Points:** For each sphere $i$ with center $c_i$ and radius $r_i$:
    a. **Calculate Bounding Voxels:** Compute the voxel coordinates of the sphere's bounding box:
        $$ \text{low}_d = \lfloor \frac{c_{i,d} - r_i - \text{mins}_d}{\text{voxel\_size}} \rfloor $$
        $$ \text{high}_d = \lfloor \frac{c_{i,d} + r_i - \text{mins}_d}{\text{voxel\_size}} \rfloor $$
        for $d \in \{x, y, z\}$. Clamp $\text{low}_d \ge 0$ and $\text{high}_d \le \text{dims}_d - 1$ [S1, unofficial].
    b. **Iterate Voxels:** For each voxel $(ix, iy, iz)$ in the range $[\text{low}, \text{high}]$:
        i. Compute linear index: $L = ix + N_x(iy + N_z iz)$ [S1, unofficial].
        ii. Look up compact index $k = \text{linear\_to\_compact}.get(L)$ [S1, unofficial]. If $k$ is `None`, skip.
        iii. Retrieve voxel bounds $B_{min}, B_{max}$ for compact index $k$ [S1, unofficial].
        iv. Compute intersection volume $V_{int} = \text{SphereBoxIntersection}(c_i, r_i, B_{min}, B_{max})$ [S1, unofficial].
        v. Accumulate: $\text{solid\_by\_voxel}[k] \leftarrow \text{solid\_by\_voxel}[k] + V_{int}$.
5. **Return:** `solid_by_voxel`.

**Sphere-Box Intersection Formula:**
The volume of intersection between a sphere centered at $(c_x, c_y, c_z)$ with radius $r$ and an axis-aligned box $[x_0, x_1] \times [y_0, y_1] \times [z_0, z_1]$ is computed using 2D Gaussian quadrature on the $xy$-plane [S1, unofficial].

1. **Clipping:**
    $$ \tilde{x}_0 = \max(x_0, c_x - r), \quad \tilde{x}_1 = \min(x_1, c_x + r) $$
    $$ \tilde{y}_0 = \max(y_0, c_y - r), \quad \tilde{y}_1 = \min(y_1, c_y + r) $$
    $$ \tilde{z}_0 = \max(z_0, c_z - r), \quad \tilde{z}_1 = \min(z_1, c_z + r) $$
    If $\tilde{x}_1 \le \tilde{x}_0$ or $\tilde{y}_1 \le \tilde{y}_0$ or $\tilde{z}_1 \le \tilde{z}_0$, return $0.0$ [S1, unofficial].

2. **Full Sphere Check:**
    If $x_0 \le c_x - r$ and $x_1 \ge c_x + r$ and $y_0 \le c_y - r$ and $y_1 \ge c_y + r$ and $z_0 \le c_z - r$ and $z_1 \ge c_z + r$, return $\frac{4}{3}\pi r^3$ [S1, unofficial].

3. **Quadrature Integration:**
    Define local coordinates relative to sphere center:
    $$ x_0' = \tilde{x}_0 - c_x, \quad x_1' = \tilde{x}_1 - c_x $$
    $$ y_0' = \tilde{y}_0 - c_y, \quad y_1' = \tilde{y}_1 - c_y $$
    $$ x_{mid} = \frac{x_0' + x_1'}{2}, \quad x_{half} = \frac{x_1' - x_0'}{2} $$
    $$ y_{mid} = \frac{y_0' + y_1'}{2}, \quad y_{half} = \frac{y_1' - y_0'}{2} $$
    Initialize $total = 0$. For each node $n_x$ and weight $w_x$ in quadrature set:
        For each node $n_y$ and weight $w_y$ in quadrature set:
            $$ x = x_{mid} + x_{half} n_x $$
            $$ y = y_{mid} + y_{half} n_y $$
            $$ \text{rem} = r^2 - x^2 - y^2 $$
            If $\text{rem} \le 0$, continue.
            $$ z_{rad} = \sqrt{\text{rem}} $$
            $$ h = \min(z_1, z_{rad}) - \max(z_0, -z_{rad}) $$
            If $h > 0$:
                $$ total \leftarrow total + w_x w_y h $$
    Return $x_{half} y_{half} total$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def legendre_gauss_plain(order):
    # Standard Legendre-Gauss quadrature implementation not provided in sources. [G]
    pass

def make_sphere_clip_quadrature(order):
    nodes, weights = legendre_gauss_plain(order)
    return nodes, weights

def sphere_box_intersection_volume_numpy(center, radius, box_min, box_max, nodes, weights):
    # 1. Clipping
    clipped_min = [max(box_min[i], center[i] - radius) for i in range(3)]
    clipped_max = [min(box_max[i], center[i] + radius) for i in range(3)]
    
    if any(clipped_max[i] <= clipped_min[i] for i in range(3)):
        return 0.0

    # 2. Full Sphere Check
    if all(box_min[i] <= center[i] - radius and box_max[i] >= center[i] + radius for i in range(3)):
        return (4.0 / 3.0) * math.pi * radius ** 3

    # 3. Quadrature
    x0, y0, z0 = [clipped_min[i] - center[i] for i in range(3)]
    x1, y1, z1 = [clipped_max[i] - center[i] for i in range(3)]
    
    x_mid = 0.5 * (x0 + x1)
    y_mid = 0.5 * (y0 + y1)
    x_half = 0.5 * (x1 - x0)
    y_half = 0.5 * (y1 - y0)
    
    total = 0.0
    for node_x, weight_x in zip(nodes, weights):
        x = x_mid + x_half * node_x
        for node_y, weight_y in zip(nodes, weights):
            y = y_mid + y_half * node_y
            remaining = radius * radius - x * x - y * y
            if remaining <= 0.0:
                continue
            z_radius = math.sqrt(remaining)
            height = min(z1, z_radius) - max(z0, -z_radius)
            if height > 0.0:
                total += weight_x * weight_y * height
                
    return x_half * y_half * total

def accumulate_clipped_solid_numpy(points, radii, mins, voxel_size, dims, unique_linear, box_min, box_max, order):
    nodes, weights = make_sphere_clip_quadrature(order)
    linear_to_compact = {int(linear): i for i, linear in enumerate(unique_linear)}
    solid_by_voxel = np.zeros(len(unique_linear), dtype=np.float64)
    
    for center, radius in zip(points, radii):
        # Calculate bounding voxels
        low = np.floor((center - radius - mins) / voxel_size).astype(np.int64)
        high = np.floor((center + radius - mins) / voxel_size).astype(np.int64)
        low = np.maximum(low, 0)
        high = np.minimum(high, dims - 1)
        
        for ix in range(int(low[0]), int(high[0]) + 1):
            for iy in range(int(low[1]), int(high[1]) + 1):
                for iz in range(int(low[2]), int(high[2]) + 1):
                    linear = ix + dims[0] * (iy + dims[1] * iz)
                    compact = linear_to_compact.get(int(linear))
                    if compact is None:
                        continue
                    solid_by_voxel[compact] += sphere_box_intersection_volume_numpy(
                        center, float(radius), box_min[compact], box_max[compact], nodes, weights
                    )
    return solid_by_voxel
```

**Parameters:**
- `order`: Quadrature order. Typical values: 4-8 [S1, unofficial].

**Edge Cases:**
- **Precision:** Floating point errors in `remaining <= 0.0` checks may cause slight inaccuracies at boundaries. [G]
- **Boundaries:** Clamping `low` and `high` to grid dimensions prevents out-of-bounds access. [S1, unofficial]
- **Degenerate Input:** Zero-radius spheres return 0 volume. [S1, unofficial]

## Subtopics

### [Sphere-Box Intersection Volume via Gaussian Quadrature](8375-sphere-box-intersection-volume-via-gaussian-quadrature.md)
Computes the volume of the intersection between a sphere and an axis-aligned bounding box using numerical integration. It avoids complex analytical clipping logic for edge and corner cases by projecting the intersection onto the $xy$-plane and evaluating the $z$-height via 2D Gaussian quadrature. Choose this when high accuracy for arbitrary sphere-box overlaps is required without implementing complex analytical cases.

### [Truncated Ellipsoid Primitive](17377-truncated-ellipsoid-primitive.md)
Models non-uniform intra-voxel geometry by intersecting a cubic voxel with a fitted bounding ellipsoid. It solves double-counting artifacts (checkerboard patterns) inherent in simple cube voxels when viewing diagonally. Choose this when diagonal aliasing is a concern and ellipsoidal fitting is feasible.

## Operating characteristics
Not given in the sources.

## Background
This method originates from the `SammySuliman/point-cloud-voxelization` repository, which provides implementations for voxelizing point clouds with spherical primitives [S1, unofficial].

## Sources
[S1] SammySuliman/point-cloud-voxelization, https://github.com/SammySuliman/point-cloud-voxelization, fetched 2026-10-27 (unofficial)
