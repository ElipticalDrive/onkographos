# Multiscale Feature Orbit Extraction via Hyper-iso-surface Intersection

Also called: Feature tracking in scale space, Multiscale Feature Tracking via Iso-surface Intersection, Orbit extraction

## Overview
This method extracts the trajectories (orbits) of differential feature curves, such as curvature extrema, across a scale space by computing the intersection of two hyper-iso-surfaces in 4D (3D space plus scale) [S1, unofficial]. It differs from standard isosurface extraction by operating in $(d+1)$ dimensions to track feature evolution, and from the parent [Marching Lines Algorithm](942-marching-lines-algorithm.md) by specifically targeting feature orbits in scale space rather than general curve intersections in 3D [S1, unofficial].

## How it works
**Inputs:**
*   A primal 3D image $I(x, y, z)$ [S1, unofficial].
*   Scale space parameters: initial variance $\varepsilon$, number of scale samples $n$, and variance change factor $\tau$ [S1, unofficial].
*   An intensity constant $I_{\text{const}}$ for the intensity hyper-iso-surface [S1, unofficial].

**Outputs:**
*   A set of feature orbits, represented as sequences of 3D points $(x, y, z)$ indexed by scale level $i$, where each point lies at the intersection of the intensity hyper-iso-surface and the zero-hyper-surface [S1, unofficial].

**Data Structures:**
*   **Multiscale Extension Image:** A 4D array $M[x, y, z, i]$ where $i \in [0, n-1]$ [S1, unofficial]. Each slice $i$ is the primal image convolved with a Gaussian kernel of variance $\sigma_i$ [S1, unofficial].
*   **Scaled Differential Descriptor Image:** A 4D array $D[x, y, z, i]$ where $i \in [0, n-1]$ [S1, unofficial]. Each slice $i$ is the primal image convolved with derivatives of the Gaussian kernel of variance $\sigma_i$ [S1, unofficial].
*   **Scale Axis:** Discrete levels $i=0 \dots n-1$ [S1, unofficial].

**Parameters:**
*   $\varepsilon$: Initial variance (smallest scale) [S1, unofficial].
*   $n$: Number of samples at the scale axis [S1, unofficial].
*   $\tau$: Change of variance factor [S1, unofficial].
*   Variance at level $i$: $\sigma_i = \varepsilon \cdot \tau^i$ [S1, unofficial].

**Steps:**

1.  **Generate Scale Space:**
    For each scale level $i$ from $0$ to $n-1$:
    a. Calculate variance $\sigma_i = \varepsilon \cdot \tau^i$ [S1, unofficial].
    b. Compute the multiscale extension image slice $M[\cdot, \cdot, \cdot, i]$ by convolving the primal image $I$ with a Gaussian kernel $G_{\sigma_i}$ [S1, unofficial].
    c. Compute the scaled differential descriptor image slice $D[\cdot, \cdot, \cdot, i]$ by convolving the primal image $I$ with the appropriate derivatives of the Gaussian kernel $G_{\sigma_i}$ (e.g., second-order derivatives for curvature extrema) [S1, unofficial].

2.  **Extract Hyper-iso-surfaces:**
    a. **Intensity Hyper-iso-surface:** Extract the surface from $M$ where intensity equals a constant $I_{\text{const}}$ [S1, unofficial].
    b. **Zero-hyper-surface:** Extract the surface from $D$ where the differential descriptor equals zero [S1, unofficial].

3.  **Compute Intersection (Orbits):**
    Compute the intersection of the Intensity Hyper-iso-surface and the Zero-hyper-surface to obtain the feature orbits [S1, unofficial].

**Alternative Efficient Method:**
To avoid pre-calculating all scaled images and extensive hyper-surface extraction, use the following approach [S1, unofficial]:
1.  Pre-calculate only the first two levels of scaled images ($i=0, 1$) [S1, unofficial].
2.  Find starting line segments by intersecting hyper-iso-surfaces at these initial levels [S1, unofficial].
3.  Extract the rest of the segments using the orientation of the previous segments, processing only voxels in the reached region [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_feature_orbits(primal_image, epsilon, n, tau, intensity_const):
    # Pre-calculate only the first two levels of scaled images (i=0, 1) [S1, unofficial]
    sigma_0 = epsilon
    sigma_1 = epsilon * tau
    M_0 = convolve_3d(primal_image, gaussian_kernel_3d(sigma_0))
    D_0 = convolve_3d(primal_image, gaussian_derivative_kernel_3d(sigma_0))
    M_1 = convolve_3d(primal_image, gaussian_kernel_3d(sigma_1))
    D_1 = convolve_3d(primal_image, gaussian_derivative_kernel_3d(sigma_1))

    # Find starting line segments by intersecting hyper-iso-surfaces at these initial levels [S1, unofficial]
    segments = find_4d_intersections(M_0, D_0, intensity_const, level=0)

    # Extend to level 1
    segments = propagate_segments(segments, M_1, D_1, intensity_const, level=1)

    # Extract rest of segments using orientation, processing only voxels in a reached region [S1, unofficial]
    for i in range(2, n):
        sigma_i = epsilon * (tau ** i)
        M_i = convolve_3d(primal_image, gaussian_kernel_3d(sigma_i))
        D_i = convolve_3d(primal_image, gaussian_derivative_kernel_3d(sigma_i))
        segments = propagate_segments(segments, M_i, D_i, intensity_const, level=i)

    return segments

def convolve_3d(image, kernel):
    h = len(kernel) // 2
    result = [[[0.0 for _ in range(image.shape[2])] for _ in range(image.shape[1])] for _ in range(image.shape[0])]
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            for z in range(image.shape[2]):
                val = 0.0
                for kx in range(-h, h+1):
                    for ky in range(-h, h+1):
                        for kz in range(-h, h+1):
                            ix, iy, iz = x + kx, y + ky, z + kz
                            if 0 <= ix < image.shape[0] and 0 <= iy < image.shape[1] and 0 <= iz < image.shape[2]:
                                val += image[ix][iy][iz] * kernel[kx+h][ky+h][kz+h]
                result[x][y][z] = val
    return result

def gaussian_kernel_3d(sigma):
    size = int(6 * sigma) + 1
    half = size // 2
    kernel = [[[0.0 for _ in range(size)] for _ in range(size)] for _ in range(size)]
    for x in range(size):
        for y in range(size):
            for z in range(size):
                dx, dy, dz = x - half, y - half, z - half
                kernel[x][y][z] = exp(-(dx**2 + dy**2 + dz**2) / (2 * sigma**2))
    return kernel

def gaussian_derivative_kernel_3d(sigma):
    size = int(6 * sigma) + 1
    half = size // 2
    kernel = [[[0.0 for _ in range(size)] for _ in range(size)] for _ in range(size)]
    for x in range(size):
        for y in range(size):
            for z in range(size):
                dx, dy, dz = x - half, y - half, z - half
                kernel[x][y][z] = ((dx**2 - sigma**2) / (sigma**4)) * exp(-(dx**2 + dy**2 + dz**2) / (2 * sigma**2))
    return kernel

def find_4d_intersections(M, D, I_const, level):
    segments = []
    # Iterate over all 4D cells (x, y, z, scale)
    for x in range(M.shape[0]-1):
        for y in range(M.shape[1]-1):
            for z in range(M.shape[2]-1):
                for s in range(M.shape[3]-1):
                    # Evaluate functions at 8 corners of the 4D cell
                    corners = []
                    for dx in (0, 1):
                        for dy in (0, 1):
                            for dz in (0, 1):
                                for ds in (0, 1):
                                    ix, iy, iz, is_ = x+dx, y+dy, z+dz, level+ds
                                    if is_ < M.shape[3]:
                                        f1 = M[ix][iy][iz][is_] - I_const
                                        f2 = D[ix][iy][iz][is_]
                                        corners.append((f1, f2))
                    # Find edges where both functions change sign
                    for e1 in range(8):
                        for e2 in range(e1+1, 8):
                            if corners[e1][0] * corners[e2][0] < 0 and corners[e1][1] * corners[e2][1] < 0:
                                # Linear interpolation to find intersection point on edge
                                t1 = abs(corners[e1][0]) / (abs(corners[e1][0]) + abs(corners[e2][0]))
                                t2 = abs(corners[e1][1]) / (abs(corners[e1][1]) + abs(corners[e2][1]))
                                t = (t1 + t2) / 2.0
                                # Reconstruct 4D coordinates of the edge endpoints
                                p1 = reconstruct_corner(e1, x, y, z, level)
                                p2 = reconstruct_corner(e2, x, y, z, level)
                                # Interpolate 3D spatial coordinates
                                pt = [p1[j] + t * (p2[j] - p1[j]) for j in range(3)]
                                segments.append([pt])
    return segments

def reconstruct_corner(idx, x, y, z, level):
    dx = (idx >> 2) & 1
    dy = (idx >> 1) & 1
    dz = (idx >> 0) & 1
    return [float(x + dx), float(y + dy), float(z + dz)]

def propagate_segments(segments, M, D, I_const, level):
    extended = []
    for seg in segments:
        if len(seg) == 0:
            continue
        prev_point = seg[-1]
        direction = [0.0, 0.0, 0.0]
        if len(seg) > 1:
            direction = [seg[-1][j] - seg[-2][j] for j in range(3)]
        else:
            direction = [1.0, 0.0, 0.0] # Default forward direction
        next_point = [prev_point[j] + direction[j] for j in range(3)]
        refined = refine_intersection(M, D, next_point, I_const, level)
        extended.append(seg + [refined])
    return extended

def refine_intersection(M, D, point, I_const, level):
    # Search neighbors in 4D grid for valid intersection
    ix, iy, iz = int(round(point[0])), int(round(point[1])), int(round(point[2]))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nx, ny, nz = ix + dx, iy + dy, iz + dz
                if 0 <= nx < M.shape[0] and 0 <= ny < M.shape[1] and 0 <= nz < M.shape[2]:
                    f1 = M[nx][ny][nz][level] - I_const
                    f2 = D[nx][ny][nz][level]
                    if abs(f1) < 1e-4 and abs(f2) < 1e-4:
                        return [float(nx), float(ny), float(nz)]
    return point
```

**Edge Cases and Pitfalls:**
*   **Bifurcations:** As resolution increases (scale decreases), a simple feature can turn into several features [S1, unofficial]. The intersection method must handle branching orbits [S1, unofficial].
*   **Precision:** Intersecting two surfaces in 3D space at each scale level requires precise numerical methods to avoid drift or gaps in orbits [S1, unofficial].
*   **Principal Direction Discontinuity:** Principal directions are not vectors, so both $(t_1, t_2)$ and $(-t_1, -t_2)$ are valid choices, leading to discontinuity issues where $\epsilon_1$ and $\epsilon_2$ need not be continuous, making zero testing difficult [S1, unofficial].

## Subtopics

### [Scale-Space Propagation for Feature Tracking](24073-scale-space-propagation-for-feature-tracking.md)
A technique to track feature curves across scales by processing only 16-cells topologically connected to previously processed cells, using two queues to manage current and next scale levels. It reduces the 4D hyper-iso-surface extraction problem into a 3D voxel-wise traversal that propagates across scale levels. Unlike brute-force 4D extraction, it processes only two adjacent 3D scale levels at a time, leveraging the simplification property of scale space where finer scales contain more detail. Choose it when computational efficiency is prioritized over exhaustive 4D extraction.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial]. The naive approach (pre-calculate all scales, extract all hyper-surfaces, intersect) is expensive [S1, unofficial]. The alternative method reduces complexity by leveraging scale space simplification and only processing reached regions [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. The naive approach requires storing all multiscale images and differential descriptors [S1, unofficial]. The alternative method reduces this by only storing current and previous levels or recomputing as needed [S1, unofficial].
*   **Strengths:** Explicitly tracks feature evolution across scale; handles bifurcations; leverages scale space properties for efficiency [S1, unofficial].
*   **Limitations:** Requires careful parameter tuning ($\varepsilon, \tau, n$); sensitive to noise in differential descriptors; complex implementation of intersection in 3D; zero-testing difficulty due to principal direction discontinuity [S1, unofficial].
*   **When to use:** When analyzing the evolution of specific features (e.g., curvature extrema) across different resolutions is required [S1, unofficial].

## Background
This method was proposed in the context of iso-surface extraction in $n$-dimensions, specifically applied to tracking feature curves across scale [S1, unofficial]. It builds on the concept that iso-surfaces at different scales are equivalent to hyper-iso-surfaces in a multiscale image [S1, unofficial]. The work highlights the limitations of separate computation of multiscale images and hyper-iso-surfaces when only feature orbits are needed, proposing the alternative efficient method to reduce unnecessary effort [S1, unofficial].

## Sources
[S1] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)
