# Advancing Front Meshing with Curvature Guidance

Also called: Multi-scale Adaptive Refinement Strategy, curvature-adaptive nested refinement method

## Overview
A coarse-to-fine surface extraction strategy that constructs a voxel pyramid from CT data, computes curvature fields, and iteratively refines high-curvature regions to guide adaptive particle sampling, reducing artifacts and topological errors compared to direct threshold-based methods [S1, unofficial]. It generates high-quality triangle meshes using a curvature-based guidance field [S2, unofficial]. It sets itself apart from its sibling [Multi-threaded Advancing Front Isosurface Extraction](963-multi-threaded-advancing-front-isosurface-extraction.md) by explicitly using a multi-scale pyramid and statistical curvature thresholds to drive the refinement process, rather than relying solely on the intrinsic geometry of the implicit function at a single resolution [S1, unofficial].

## How it works
**Inputs:** Original CT data (grayscale volume), threshold value for isosurface detection, adjustable parameter $k$ for curvature thresholding, dilation width $n$ (typically 1 or 2 voxels), and maximum scale level $L$ [S1, unofficial].
**Outputs:** A refined set of voxel units (particles) at the finest scale, ready for surface extraction via an advancing front or particle system method [S1, unofficial].

**Data Structures:**
*   **Voxel Pyramid:** A list of volume levels $l = 0, \dots, L$. Level $L$ is the coarsest (downsampled), Level $0$ is the finest (original or highest resolution) [S1, unofficial]. Each level contains a 3D grid of voxel values [S1, unofficial].
*   **Voxel Unit:** A cube defined by integer coordinates $(i, j, k)$ and its 8 vertices [S1, unofficial].
*   **Response Region:** A set of voxel units at scale $l$ where the isosurface passes through [S1, unofficial].
*   **High-Curvature Region:** A subset of the response region where curvature exceeds a statistical threshold [S1, unofficial].
*   **Candidate Region:** The high-curvature region after morphological dilation, mapped to the next finer scale [S1, unofficial].

**Steps:**

1.  **Construct Voxel Pyramid:** Apply 3D guided filtering (an extension of guided filtering [22] to 3D) to the original CT data to suppress artifacts while preserving edges. Downsample the filtered data to create the pyramid levels $l=L$ down to $l=0$ [S1, unofficial].
2.  **Compute Fields:** For each scale level $l$ in the pyramid, compute the gradient field $\nabla F$ and the curvature field. The gradient at any point is defined as:
    $$ \nabla F = \left( \frac{\partial F}{\partial x}, \frac{\partial F}{\partial y}, \frac{\partial F}{\partial z} \right) $$
    where $F$ is the voxel grayscale value. The gradient is computed using difference methods [S1, unofficial]. The curvature field is derived from the gradient/voxel information to reflect local surface complexity [S1, unofficial].
3.  **Initialize Coarse Scale:** Start at the coarsest scale $l = L$. Identify all **response units**. A voxel unit at $(i, j, k)$ is a response unit if the grayscale values of its 8 vertices contain a sign change relative to the isosurface threshold. This indicates the isosurface passes through the unit. Collect all such units into the **response region** for scale $l$ [S1, unofficial].
4.  **Iterative Refinement (Coarse-to-Fine):**
    While $l > 0$:
    a. **Calculate Curvature Statistics:** For all voxel units in the current response region at scale $l$, compute the mean curvature $\mu$ and standard deviation $\sigma$.
       $$ \mu = \frac{1}{N} \sum_{i=1}^{N} C_i $$
       $$ \sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (C_i - \mu)^2} $$
       where $C_i$ is the curvature of the $i$-th voxel unit and $N$ is the number of units in the response region [S1, unofficial].
    b. **Determine High-Curvature Region:** Compute the statistical threshold $\theta$:
       $$ \theta = \mu + k \cdot \sigma $$
       where $k$ is an adjustable parameter. Mark all voxel units in the response region with curvature $C > \theta$ as the **high-curvature region** [S1, unofficial].
    c. **Morphological Dilation:** Apply morphological dilation to the high-curvature region with a width of $n$ voxels. This expands the region to prevent missing important geometric features and ensure consistent reconstruction across scales. The result is the **candidate region** [S1, unofficial].
    d. **Map to Finer Scale:** Map the candidate region from scale $l$ to the corresponding spatial locations in scale $l-1$. Set $l \leftarrow l - 1$. Repeat steps 4a-4d for the new scale $l$ [S1, unofficial].
5.  **Final Extraction:** Once the finest scale $0$ is reached, the final set of response units (particles) is used for surface extraction. The method decouples repulsive and attractive forces in the particle system to adjust the force mechanism during iteration, further improving mesh quality [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sign_change_in_voxel(grid, i, j, k, threshold):
    vals = [grid[x][y][z] for x in (i, i+1) for y in (j, j+1) for z in (k, k+1)]
    return any(v < threshold for v in vals) and any(v > threshold for v in vals)

def downsample_3d(vol):
    h, w, d = len(vol), len(vol[0]), len(vol[0][0])
    return [[[vol[i][j][k] for k in range(0, d, 2)] for j in range(0, w, 2)] for i in range(0, h, 2)]

def compute_gradient(vol):
    h, w, d = len(vol), len(vol[0]), len(vol[0][0])
    gx = [[[vol[i][j][k] - vol[i-1][j][k] if i > 0 else 0 for k in range(d)] for j in range(w)] for i in range(h)]
    gy = [[[vol[i][j][k] - vol[i][j-1][k] if j > 0 else 0 for k in range(d)] for j in range(w)] for i in range(h)]
    gz = [[[vol[i][j][k] - vol[i][j][k-1] if k > 0 else 0 for k in range(d)] for j in range(w)] for i in range(h)]
    return (gx, gy, gz)

def compute_curvature(vol, grad):
    gx, gy, gz = grad
    h, w, d = len(vol), len(vol[0]), len(vol[0][0])
    curv = [[[ (gx[i][j][k]**2 + gy[i][j][k]**2 + gz[i][j][k]**2)**0.5 for k in range(d)] for j in range(w)] for i in range(h)]
    return curv

def advancing_front_curvature_guidance(ct_data, threshold, k, n, L):
    # 1. Construct voxel pyramid: pyramid[0] is finest, pyramid[L] is coarsest
    pyramid = [ct_data]
    for _ in range(L):
        pyramid.append(downsample_3d(pyramid[-1]))

    # 2. Initialize at coarsest scale (l = L)
    l = L
    response_region = []
    H, W, D = len(pyramid[l]), len(pyramid[l][0]), len(pyramid[l][0][0])
    for i in range(H - 1):
        for j in range(W - 1):
            for idx in range(D - 1):
                if sign_change_in_voxel(pyramid[l], i, j, idx, threshold):
                    response_region.append((i, j, idx))

    while l > 0:
        # 3. Compute fields for current scale
        grad_field = compute_gradient(pyramid[l])
        curv_field = compute_curvature(pyramid[l], grad_field)

        # 4a. Statistics
        curv_values = [curv_field[u[0]][u[1]][u[2]] for u in response_region]
        N = len(curv_values)
        mu = sum(curv_values) / N
        sigma = (sum((c - mu)**2 for c in curv_values) / N)**0.5
        theta = mu + k * sigma

        # 4b. High-curvature region
        high_curv_region = [u for u in response_region if curv_field[u[0]][u[1]][u[2]] > theta]

        # 4c. Dilation (width n)
        candidate_region = set()
        for u in high_curv_region:
            for dx in range(-n, n + 1):
                for dy in range(-n, n + 1):
                    for dz in range(-n, n + 1):
                        nx, ny, nz = u[0] + dx, u[1] + dy, u[2] + dz
                        if 0 <= nx < H and 0 <= ny < W and 0 <= nz < D:
                            candidate_region.add((nx, ny, nz))

        # 4d. Map to finer scale & screen new response units
        l -= 1
        H, W, D = len(pyramid[l]), len(pyramid[l][0]), len(pyramid[l][0][0])
        response_region = []
        for u in candidate_region:
            if sign_change_in_voxel(pyramid[l], u[0], u[1], u[2], threshold):
                response_region.append(u)

    return response_region
```

**Parameters:**
*   $k$: Adjustable parameter for curvature threshold sensitivity. Not given in the sources. [S1, unofficial]
*   $n$: Dilation width in voxels. Typically 1 or 2 [S1, unofficial].
*   $L$: Maximum number of levels in the voxel pyramid. Determined by the downsampling factor of the input data. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Partial Volume Effect:** Traditional filtering may exacerbate partial volume effects, introducing errors. The use of 3D guided filtering helps mitigate this [S1, unofficial].
*   **Aliasing Artifacts:** If the high-curvature region is directly mapped without dilation, important features may be missed, leading to aliasing and inconsistent reconstruction across scales [S1, unofficial].
*   **Topological Errors:** Direct threshold-based methods can produce topological errors. The curvature-guided approach reduces these by ensuring adequate sampling in complex regions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The multi-scale approach adds overhead for pyramid construction and iterative refinement but reduces the total number of samples needed compared to uniform high-resolution sampling [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Requires storage for the voxel pyramid and curvature fields at each level [S1, unofficial].
*   **Strengths:** Reduces artifacts and topological errors; adapts sampling density to surface complexity; handles high-curvature surfaces well [S1, unofficial].
*   **Limitations:** Requires construction of a voxel pyramid; dependent on the choice of parameters $k$ and $n$ [S1, unofficial].
*   **When to use:** When extracting surfaces from CT data with high curvature variations and where topological correctness and mesh quality are critical [S1, unofficial].
*   **When not to use:** For simple, low-curvature surfaces where uniform sampling is sufficient and computational resources are limited [S1, unofficial].

## Background
The method was proposed in the context of surface extraction for industrial CT data, aiming to address topological errors and artifacts common in traditional filtering and direct thresholding methods [S1, unofficial]. It builds on the concept of using a curvature-based guidance field for advancing front meshing, originally proposed by Scheidegger et al. [109] and extended by Schreiner et al. [110] to minimize geometric error and sample count [S2, unofficial]. The specific multi-scale adaptive refinement strategy is detailed in the paper "Surface Extraction for Industrial CT Based On Adaptive Particle System" [S1, unofficial].

## Sources
[S1] Surface Extraction for Industrial CT Based On Adaptive Particle System, https://doi.org/10.21203/rs.3.rs-9502773/v1, fetched 2026-10-26 (unofficial)
[S2] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
