# Initial Occupancy Estimation

Also called: Point Cloud Density Occupancy, SfM-based Occupancy Thresholding

## Overview
Initial Occupancy Estimation converts sparse Structure-from-Motion (SfM) point clouds into a discrete voxel grid occupancy map to serve as a geometric prior for subsequent volume rendering or Gaussian Splatting optimization [S1]. It sets itself apart from its siblings by relying on simple density thresholds of raw SfM points rather than learned priors or complex probabilistic aggregation [S1].

## How it works
**Inputs:**
- A set of 3D points $P = \{p_1, \dots, p_N\}$ from an SfM reconstruction [S1].
- Scene bounds (global maximum bounds) defining the spatial extent of the volume [S1].
- A target voxel grid resolution or cell size [G].
- Scene type classification (indoor or outdoor) [S1].

**Outputs:**
- A binary occupancy grid $V$, where each voxel $v$ is marked as OCCUPIED or FREE [S1].
- An upsampled occupancy grid $V_{up}$ (if upsampling is applied) [S1].

**Data Structures:**
- **Voxel Grid:** A 3D array or hash map mapping integer coordinates $(i, j, k)$ to a boolean occupancy status [G]. The grid dimensions are determined by the scene bounds and voxel size [G].
- **Point Cloud:** List of 3D coordinates [G].

**Parameters:**
- $N_{outdoor}$: Minimum SfM points per voxel for outdoor scenes. Default: 2 [S1].
- $N_{indoor}$: Minimum SfM points per voxel for indoor scenes. Default: 5 [S1].
- $N_{upsample}$: Factor for N-fold upsampling. Not given in the sources.

**Steps:**
1. **Discretization:** Map the continuous scene bounds to a discrete voxel grid [G]. For each SfM point $p \in P$, compute its voxel index $(i, j, k)$ based on its 3D coordinates and the grid resolution [G].
2. **Density Counting:** For each voxel $v$, count the number of SfM points $c_v$ that map to it [S1].
3. **Thresholding:** Mark voxel $v$ as OCCUPIED if $c_v \ge N_{type}$, where $N_{type}$ is $N_{outdoor}$ for outdoor scenes or $N_{indoor}$ for indoor scenes; otherwise mark as FREE [S1].
4. **Upsampling:** Apply N-fold upsampling to the occupied voxels to better represent scene geometry [S1]. The exact subdivision and re-evaluation method is not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initial_occupancy_estimation(points, scene_bounds, voxel_size, scene_type):
    """
    points: list of (x, y, z) tuples
    scene_bounds: (min_x, min_y, min_z, max_x, max_y, max_z)
    voxel_size: float, size of one voxel edge
    scene_type: 'indoor' or 'outdoor'
    """
    min_x, min_y, min_z, max_x, max_y, max_z = scene_bounds
    dim_x = int((max_x - min_x) / voxel_size)
    dim_y = int((max_y - min_y) / voxel_size)
    dim_z = int((max_z - min_z) / voxel_size)
    
    # Initialize count grid
    counts = [[[0 for _ in range(dim_z)] for _ in range(dim_y)] for _ in range(dim_x)]
    
    # Discretization & Density Counting
    for p in points:
        x, y, z = p
        # Boundary check
        if not (min_x <= x < max_x and min_y <= y < max_y and min_z <= z < max_z):
            continue
        ix = int((x - min_x) / voxel_size)
        iy = int((y - min_y) / voxel_size)
        iz = int((z - min_z) / voxel_size)
        # Guard against upper-bound edge cases
        ix = max(0, min(ix, dim_x - 1))
        iy = max(0, min(iy, dim_y - 1))
        iz = max(0, min(iz, dim_z - 1))
        counts[ix][iy][iz] += 1

    # Thresholding
    threshold = 2 if scene_type == 'outdoor' else 5
    grid = [[[False for _ in range(dim_z)] for _ in range(dim_y)] for _ in range(dim_x)]
    for ix in range(dim_x):
        for iy in range(dim_y):
            for iz in range(dim_z):
                if counts[ix][iy][iz] >= threshold:
                    grid[ix][iy][iz] = True

    # Upsampling: Not given in the sources.
    return grid
```

**Edge Cases and Pitfalls:**
- **Boundary Precision:** Floating-point to integer conversion for voxel indices must handle edge cases where points lie exactly on grid boundaries. Using `int()` truncation may cause points on the upper bound to be excluded if not handled carefully [G].
- **Sparse Regions:** In very sparse outdoor scenes, the threshold of 2 may still result in fragmented occupancy [G].
- **Upsampling Details:** The exact method of N-fold upsampling is not specified in the sources [S1].

## Subtopics

### Observed Region Calculation
This variant focuses on defining the observed surface region by mapping SA-Points to their nearest voxels [S1]. It applies a 3D dilation operation to the occupied voxels with a radius of 2 to account for possible triangulation errors and improve spatial robustness [S1].

### Numerical Intersection Metric Approximation
This variant approximates the normal-wise offset $\delta_{ij}$ between elliptic occupancy regions via boundary sampling and interpolation to avoid analytical complexity [S2]. It maps $\Omega_i$ to a unit disk in local coordinates $Z=0$: $\Omega'_i = \{ (X, Y, Z) \mid X^2 + Y^2 \le 1, Z = 0 \}$ [S2]. It uniformly samples points on the boundary of $\Omega_j$ using its ellipse parameterization in terms of $r_{j,1}, r_{j,2}$ [S2]. It evaluates $X(x), Y(x), Z(x)$ for each sample and keeps only those satisfying $X(x)^2 + Y(x)^2 \le 1$ (projection inside unit disk) [S2]. It samples points on the unit circle $X^2 + Y^2 = 1$, restricts them to the region covered by $\Omega'_j$'s projection, and obtains their $Z$-values by interpolation from nearby samples [S2]. The offset is calculated as $\delta_{ij} = \inf \{ |Z(x)| \mid X(x)^2 + Y(x)^2 \le 1, x \in \Omega_j \}$ where $X(x) = \frac{\langle x - p_i, r_1 \rangle}{a_i}$, $Y(x) = \frac{\langle x - p_i, r_2 \rangle}{b_i}$, and $Z(x) = \langle x - p_i, n_i \rangle$ [S2]. The numerical estimate is $\hat{\delta}_{ij} = \min_k |Z_k|$ where $\{|Z_k|\}$ are the collected candidate heights [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources for the core method. The intersection metric variant uses a fixed-radius search to reduce all-pairs comparison complexity to approximately linear [S2].
- **Memory Complexity:** $O(V)$ for the voxel grid, where $V$ is the number of voxels [G].
- **Performance:** Fast and deterministic initialization [G].
- **Strengths:** Simple to implement, provides a clear geometric prior from sparse SfM data [S1].
- **Limitations:** Sensitive to SfM point density and distribution; may produce fragmented occupancy in sparse regions [G].
- **When to use:** When a quick, geometry-based initialization is needed for Gaussian Splatting or volume rendering, especially when SfM points are available [S1].
- **When not to use:** When high precision is required in sparse regions or when SfM data is unreliable [G].

## Background
Initial Occupancy Estimation is a foundational step in modern 3D Gaussian Splatting frameworks that utilize sparse SfM data [S1]. It was introduced in the context of SA-ResGS (Self-augmented Residual 3D Gaussian Splatting) for Next Best View Selection [S1]. The method leverages the geometric information from SfM to initialize the voxel grid, which is then used for view selection and occupancy estimation [S1]. The numerical intersection metric approximation variant is described in the context of Proxy-Free Gaussian Splats Deformation [S2], highlighting the importance of efficient intersection calculations in large-scale scenes [S2].

## Sources
[S1] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
[S2] Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation, https://doi.org/10.1109/3DV69130.2026.00155, fetched 2026-10-30
