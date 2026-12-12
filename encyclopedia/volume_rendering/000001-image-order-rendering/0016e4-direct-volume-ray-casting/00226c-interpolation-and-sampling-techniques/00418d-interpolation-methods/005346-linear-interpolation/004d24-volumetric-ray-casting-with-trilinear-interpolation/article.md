# Volumetric Ray Casting with Trilinear Interpolation

Also called: Basic Volumetric Ray Casting, Ray-Casting with Interpolation, Voxel Region Interpolation

## Overview
Volumetric Ray Casting with Trilinear Interpolation is a direct volume rendering technique that generates an image by casting rays through a voxel grid and integrating optical properties along the ray path [S1, S2, unofficial]. It solves the problem of visualizing discrete scalar field data by approximating the continuous volume function using trilinear interpolation within each voxel cell [S1, S2, unofficial]. Unlike higher-order methods, it uses only the 8 corner nodes of the enclosing voxel, making it computationally efficient but susceptible to aliasing and rotation-dependent artifacts [S2, unofficial].

## How it works
**Inputs:**
*   Volume data: A 3D array of scalar values $V_{ijk}$ stored in a grid of dimensions $W \times H \times D$ (width, height, depth) [S1, unofficial].
*   Camera parameters: Origin $\mathbf{o}$, direction $\mathbf{d}$, and image plane resolution [S2, unofficial].
*   Ray bounds: $t_{min}$ (default 0.0) and $t_{max}$ (default $\infty$) [S1, unofficial].

**Outputs:**
*   Final image: A 2D array of pixel intensities [S2, unofficial].

**Data Structures:**
*   `Voxel`: Contains `location` (Vector3) and `scalardata` (float) [S1, unofficial].
*   `Ray`: Contains `origin` (Vector3), `direction` (Vector3), `tmin` (float), `tmax` (float) [S1, unofficial].
*   `Bbox`: Contains `bmin` (Vector3) and `bmax` (Vector3) defining the volume extent [S1, unofficial].

**Steps:**

1.  **Prepare Voxel Region:**
    Iterate through all voxels in z, y, x order. For each voxel at index `idx` corresponding to coordinates $(x, y, z)$, store the spatial location and scalar data [S1, unofficial]:
    ```python
    voxels[idx].location = Vector3(x, y, z)
    voxels[idx].scalardata = data[idx]
    ```

2.  **Ray-Box Intersection:**
    For each pixel, construct a ray $R$. Determine if the ray intersects the volume bounding box $[b_{min}, b_{max}]$ [S1, unofficial]:
    ```python
    inv_dir = 1.0 / R.direction
    min_ts = (bmin - R.origin) * inv_dir
    max_ts = (bmax - R.origin) * inv_dir
    
    near_t = max(min(min_ts.x, max_ts.x), min(min_ts.y, max_ts.y), min(min_ts.z, max_ts.z))
    far_t = min(max(min_ts.x, max_ts.x), max(min_ts.y, max_ts.y), max(min_ts.z, max_ts.z))
    
    if near_t > far_t or far_t < R.tmin:
        return background_color # No intersection
    ```
    The valid intersection interval is $[t_{start}, t_{end}] = [\max(near\_t, R.t_{min}), \min(far\_t, R.t_{max})]$ [S1, unofficial].

3.  **Ray Marching and Sampling:**
    Iterate along the ray within the intersection interval. The sampling distance $\Delta s$ is typically set to half the lattice spacing (voxel size) to reduce aliasing [S2, unofficial]. For each sample point $s_k = R(t_k)$:
    
    a. **Find Enclosing Voxel:**
    Calculate integer coordinates for the voxel containing $s_k$ [S1, unofficial]:
    ```python
    x = floor(s_k.x)
    y = floor(s_k.y)
    z = floor(s_k.z)
    ```
    
    b. **Retrieve Corner Indices:**
    Get the 8 corner voxel indices for the cell defined by $(x, y, z)$ to $(x+1, y+1, z+1)$ [S1, unofficial]. Use boundary clamping in `getCell` to handle out-of-bounds access: if coordinate $< 0$, set to $0$; if $> width$ (or height/depth), set to $width$ (or height/depth) [S1, unofficial]. Note: Clamping to `width` may cause out-of-bounds access if the array size is strictly $W \times H \times D$ and indices are 0-based up to $W-1$ [S1, unofficial].
    ```python
    v00 = getCell(x, y, z)
    v01 = getCell(x+1, y, z)
    v02 = getCell(x+1, y+1, z)
    v03 = getCell(x, y+1, z)
    v04 = getCell(x, y, z+1)
    v05 = getCell(x+1, y, z+1)
    v06 = getCell(x+1, y+1, z+1)
    v07 = getCell(x, y+1, z+1)
    ```

    c. **Compute Weights:**
    Calculate weights based on the distance from the sample point to each corner location [S1, unofficial]:
    ```python
    w00 = (s_k - voxels[v00].location).length()
    w01 = (s_k - voxels[v01].location).length()
    # ... compute w02 to w07 similarly
    total_weight = w00 + w01 + w02 + w03 + w04 + w05 + w06 + w07
    ```
    Normalize weights: $w_i = w_i / total\_weight$ [S1, unofficial].
    
    *Note: The source [S1, unofficial] describes this distance-based weighting. Standard trilinear interpolation typically uses linear interpolation along axes. The source [S2, unofficial] provides the standard trilinear polynomial form (Eq. 60). The implementation below follows the explicit algorithmic steps provided in [S1, unofficial] for weight calculation, though it differs from the standard mathematical definition of trilinear interpolation described in [S2, unofficial].*

    d. **Interpolate Scalar Value:**
    Compute the interpolated value $V(s_k)$ [S1, unofficial]:
    ```python
    value = (voxels[v00].scalardata * w00 +
             voxels[v01].scalardata * w01 +
             voxels[v02].scalardata * w02 +
             voxels[v03].scalardata * w03 +
             voxels[v04].scalardata * w04 +
             voxels[v05].scalardata * w05 +
             voxels[v06].scalardata * w06 +
             voxels[v07].scalardata * w07)
    ```

4.  **Integration:**
    Integrate intensity along the ray using the sampled values and optical properties (absorption/emission) [S2, unofficial].

**Formulas:**
*   Standard Trilinear Interpolation (Rectilinear Elements):
    $$f(x, y, z) = a_1 + a_2 x + a_3 y + a_4 z + a_5 xy + a_6 yz + a_7 zx + a_8 xyz$$
    where coefficients $a_i$ are determined from the 8 corner nodes [S2, unofficial].
*   Linear Interpolation (Tetrahedral Elements - Alternative):
    $$f(x, y, z) = a_1 + a_2 x + a_3 y + a_4 z$$
    where coefficients $a_i$ are determined from 4 corner nodes [S2, unofficial].

**Parameters:**
*   $\Delta s$: Sampling distance. Suggested to be half the lattice spacing [S2, unofficial].
*   $t_{min}$: Default 0.0 [S1, unofficial].
*   $t_{max}$: Default FLT_MAX [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The `getCell` function clamps coordinates to $[0, width]$, $[0, height]$, $[0, depth]$ inclusive. Clamping to `width` (one past the last valid 0-based index) may cause out-of-bounds access if not handled carefully [S1, unofficial].
*   **Aliasing:** Aliasing can easily occur as not every voxel is guaranteed to be hit by a viewing ray. Super-sampling (casting multiple rays per pixel) is a traditional solution [S2, unofficial].
*   **Rotation Dependence:** Trilinear interpolation is not invariant under rotations; results depend on voxel orientation relative to coordinate axes [S2, unofficial].
*   **Performance:** Voxel intersection tests must be done for each ray separately, though interpolation constants can be cached [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(P \cdot N)$, where $P$ is the number of pixels and $N$ is the number of samples per ray.
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for storing the voxel grid [S1, unofficial].
*   **Strengths:** Simple to implement; supports GPU rendering and multithreading (e.g., OpenMP) [S1, unofficial].
*   **Limitations:** Susceptible to aliasing; rotation-dependent artifacts; requires careful boundary handling [S2, S1, unofficial].
*   **When to use:** Basic visualization of RAW volumetric data; quick prototyping [S1, unofficial].
*   **When not to use:** High-quality rendering requiring rotation invariance or high-frequency detail preservation without super-sampling [S2, unofficial].

## Background
Volumetric ray casting is a fundamental technique in direct volume rendering. The specific approach using trilinear interpolation for rectilinear volume elements is described in foundational literature on volume rendering mathematical models [S2, unofficial]. The implementation details provided in [S1, unofficial] serve as a basic starter code for visualizing volumetric data in RAW format, utilizing GPU rendering and multithreading.

## Sources
[S1] sriravic/volumeraycast, https://github.com/sriravic/volumeraycast, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
