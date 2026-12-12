# Siddon's Algorithm

Also called: Siddon Method, Siddon Algorithm, Siddon ray tracing

## Overview
Siddon's Algorithm is a ray-tracing method that analytically computes the exact intersection lengths of a ray with each voxel in a 3D grid by tracking parametric alpha values at which the ray crosses parallel CT planes [S4]. It is primarily used to calculate the line-integral of a discrete volume (such as the Beer-Lambert law for X-ray attenuation) by summing the values of intersected voxels weighted by their intersection lengths [S5, S6, unofficial]. Unlike Bresenham's algorithm, which only identifies the voxels on the path, Siddon's algorithm provides the specific geometric intersection lengths required for accurate dose calculation or projection synthesis [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray defined by source position $\mathbf{s}$ and target/detector position $\mathbf{p}$; 3D voxel grid $\hat{\mu}$ (or $\mathbf{V}$) of linear attenuation coefficients (LAC) or densities; voxel grid parameters (resolution $\Delta X, \Delta Y, \Delta Z$ and origin/shift).
*   **Outputs:** The rendered intensity (line integral) $I_{\hat{\mu}}(\vec{r})$ or energy attenuation $E(R)$; optionally, the sequence of intersected voxel indices, intersection lengths, and parametric alpha values [S4].

**Data Structures:**
The voxel grid is typically stored as a 3D array. The algorithm requires the geometric parameters of the grid:
*   $\Delta X, \Delta Y, \Delta Z$: Voxel sizes in mm/voxel [S4].
*   $b_x, b_y, b_z$: The location of the 0-th plane (origin) for each axis [S8].
*   $\mathbf{s}, \mathbf{p}$: 3D vectors for source and detector pixel [S6, unofficial][S8].

**Numbered Steps:**
1.  **Define the Ray:** Parameterize the ray as $\vec{r}(\alpha) = \mathbf{s} + \alpha(\mathbf{p} - \mathbf{s})$ for $\alpha \in [0, 1]$, where $\alpha=0$ is the source and $\alpha=1$ is the detector [S6, unofficial][S8].
2.  **Compute Plane Intersections:** Calculate the parametric $\alpha$ values where the ray intersects the orthogonal planes of the voxel grid.
    *   For the x-direction planes: $\alpha_x(i) = \frac{b_x + i \Delta X - \mathbf{s}_x}{\mathbf{p}_x - \mathbf{s}_x}$ for all integer $i$ such that the intersection lies within the ray segment [S8].
    *   Similarly compute $\alpha_y(j)$ and $\alpha_z(k)$ for y and z directions [S8].
3.  **Sort Intersections:** Collect all computed $\alpha$ values into a single set $\mathbf{\alpha} = \text{sort}(\{\alpha_x(i)\} \cup \{\alpha_y(j)\} \cup \{\alpha_z(k)\})$ [S8]. Let $M$ be the number of unique sorted intersection parameters $\{\alpha_1, \dots, \alpha_M\}$ [S6, unofficial].
4.  **Iterate Segments:** For each segment $m$ from $1$ to $M-1$:
    *   Calculate the midpoint parameter: $\alpha_{mid} = \frac{\alpha_{m+1} + \alpha_m}{2}$ [S6, unofficial].
    *   Evaluate the voxel value at the midpoint: $v_m = \hat{\mu}[\mathbf{s} + \alpha_{mid}(\mathbf{p} - \mathbf{s})]$ [S6, unofficial]. Note: $\hat{\mu}[\cdot]$ is an indexing operation returning the LAC of the intersected voxel [S6, unofficial].
    *   Calculate the segment length parameter difference: $\Delta \alpha_m = \alpha_{m+1} - \alpha_m$ [S6, unofficial].
5.  **Sum and Scale:** Sum the products of the voxel values and segment lengths, then multiply by the total ray length:
    $$ I_{\hat{\mu}}(\vec{r}) = \| \mathbf{p} - \mathbf{s} \| \sum_{m=1}^{M-1} v_m \Delta \alpha_m $$
    [S6, unofficial]. This computes the discretized Beer-Lambert law [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def siddons_algorithm(s, p, voxel_grid, voxel_size, origin):
    """
    s: 3D vector, source position
    p: 3D vector, detector pixel position
    voxel_grid: 3D array of LACs
    voxel_size: tuple (dx, dy, dz)
    origin: tuple (bx, by, bz), location of 0-th plane
    """
    # 1. Define ray direction and length
    ray_dir = p - s
    ray_len = norm(ray_dir)
    
    # 2. Compute intersection parameters with grid planes
    # We need to find all i, j, k such that the plane is between s and p
    # Plane equations: x = bx + i*dx, y = by + j*dy, z = bz + k*dz
    
    alphas = []
    
    # X-direction planes
    # bx + i*dx = sx + alpha * dx_ray => alpha = (bx + i*dx - sx) / dx_ray
    # Determine range of i
    if abs(ray_dir[0]) > 1e-9:
        # Calculate min and max i
        # alpha must be in [0, 1]
        # 0 <= (bx + i*dx - sx) / dx_ray <= 1
        # This implies bounds on i. We iterate valid i.
        # To avoid floating point issues, we can compute start_i and end_i
        # However, for exact implementation, we generate all valid alphas.
        
        # Simplified generation: find first and last plane index
        # alpha_x(i) = (bx + i*dx - sx) / dx_ray
        # We need 0 <= alpha_x(i) <= 1
        # If dx_ray > 0: 0 <= bx + i*dx - sx <= dx_ray
        # => (sx - bx)/dx <= i <= (sx - bx + dx_ray)/dx
        # If dx_ray < 0: inequality flips.
        
        # Robust way: compute alpha for boundary planes and iterate
        # But Siddon's method relies on the exact set of intersections.
        
        # Let's compute the alpha values for all planes crossed.
        # The number of planes is proportional to the ray length.
        
        # Calculate alpha for the first plane >= min(sx, px)
        # and last plane <= max(sx, px)
        
        # Using the formula from [S8]: alpha_x(i) = (bx + i*dx - sx) / dx_ray
        
        # Determine i_min and i_max
        # We want bx + i*dx to be between min(sx, px) and max(sx, px)
        x_min = min(s[0], p[0])
        x_max = max(s[0], p[0])
        
        # i such that bx + i*dx >= x_min => i >= (x_min - bx)/dx
        # i such that bx + i*dx <= x_max => i <= (x_max - bx)/dx
        
        i_start = ceil((x_min - origin[0]) / voxel_size[0])
        i_end = floor((x_max - origin[0]) / voxel_size[0])
        
        for i in range(i_start, i_end + 1):
            alpha = (origin[0] + i * voxel_size[0] - s[0]) / ray_dir[0]
            if 0.0 <= alpha <= 1.0:
                alphas.append(alpha)
                
    # Y-direction planes
    if abs(ray_dir[1]) > 1e-9:
        y_min = min(s[1], p[1])
        y_max = max(s[1], p[1])
        j_start = ceil((y_min - origin[1]) / voxel_size[1])
        j_end = floor((y_max - origin[1]) / voxel_size[1])
        
        for j in range(j_start, j_end + 1):
            alpha = (origin[1] + j * voxel_size[1] - s[1]) / ray_dir[1]
            if 0.0 <= alpha <= 1.0:
                alphas.append(alpha)

    # Z-direction planes
    if abs(ray_dir[2]) > 1e-9:
        z_min = min(s[2], p[2])
        z_max = max(s[2], p[2])
        k_start = ceil((z_min - origin[2]) / voxel_size[2])
        k_end = floor((z_max - origin[2]) / voxel_size[2])
        
        for k in range(k_start, k_end + 1):
            alpha = (origin[2] + k * voxel_size[2] - s[2]) / ray_dir[2]
            if 0.0 <= alpha <= 1.0:
                alphas.append(alpha)

    # 3. Sort and deduplicate alphas
    alphas.sort()
    # Remove duplicates if any (e.g. hitting a corner/edge exactly)
    # Using a small epsilon for float comparison
    unique_alphas = []
    if alphas:
        unique_alphas.append(alphas[0])
        for a in alphas[1:]:
            if a - unique_alphas[-1] > 1e-9:
                unique_alphas.append(a)
    
    alphas = unique_alphas
    M = len(alphas)
    
    if M < 2:
        return 0.0

    # 4. Iterate segments and sum
    integral_sum = 0.0
    for m in range(M - 1):
        alpha_m = alphas[m]
        alpha_m1 = alphas[m+1]
        
        # Midpoint parameter
        alpha_mid = (alpha_m1 + alpha_m) / 2.0
        
        # Midpoint position
        mid_pos = s + alpha_mid * ray_dir
        
        # Get voxel value at midpoint
        # Note: In a real implementation, mid_pos must be mapped to voxel indices
        # and clamped to grid bounds.
        voxel_val = get_voxel_value(voxel_grid, mid_pos, origin, voxel_size)
        
        # Segment length parameter difference
        delta_alpha = alpha_m1 - alpha_m
        
        integral_sum += voxel_val * delta_alpha

    # 5. Scale by ray length
    intensity = ray_len * integral_sum
    
    return intensity

def get_voxel_value(grid, pos, origin, voxel_size):
    # Map continuous position to voxel index
    # Index = floor((pos - origin) / voxel_size)
    # Handle boundaries
    idx = [floor((pos[i] - origin[i]) / voxel_size[i]) for i in range(3)]
    
    # Clamp to grid bounds
    # Assuming grid shape is known or passed, here we assume valid indices
    # [G] In a complete implementation, bounds checking and interpolation mode 
    # (nearest vs trilinear) would be applied here. Siddon's typically uses 
    # nearest neighbor (box function) for the exact line integral [S5, unofficial].
    return grid[idx[0], idx[1], idx[2]]
```

**Parameters:**
*   `voxel_shift`: Float, default 0.5. Determines if the voxel is at the top-left corner (0) or the center (0.5) [S8].
*   `mode`: String, default 'nearest'. Interpolation mode for grid sampling [S8].
*   `filter_intersections_outside_volume`: Boolean, default False. If True, uses alpha min/max to filter intersections [S8].
*   `eps`: Float, default 1e-08. Small constant to avoid division by zero [S8].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors in sorting $\alpha$ values can lead to duplicate or out-of-order intersections. Deduplication with a tolerance is required [S8].
*   **Boundaries:** Rays starting or ending outside the volume must be handled by filtering $\alpha$ values to $[0, 1]$ [S8].
*   **Degenerate Input:** Rays parallel to a grid axis (e.g., $\mathbf{p}_x = \mathbf{s}_x$) result in division by zero in the $\alpha$ calculation for that axis. These cases must be skipped or handled separately [S8].
*   **Overfitting:** In sparse-view settings, Siddon's method suffers from overfitting because it does not allow ground truth pixels to provide self-supervision to voxels not directly intersected by the ray [S6, unofficial].

## Subtopics

### Refinement to Siddon's algorithm
A refinement replaces the three multiplications used in Siddon's method for computing voxel indices with an increment or decrement operation, and eliminates the fourth multiplication for computing voxel intersecting lengths by carefully selecting a factor to parameterize the rays [S2, abstract only]. Simulation studies on voxel arrays of $N=21$ to $512$ showed a decrease of approximately 2/3 in total computing time [S2, abstract only].

## Operating characteristics
**Time and Memory Complexity:**
*   Computing time scales with $3N$, where $N$ is the number of voxels intersected by the ray, rather than the array size $N^3$ [S2, abstract only].
*   Computation scales cubically with the resolution of the voxelgrid if every plane intersection is computed explicitly [S6, unofficial].
*   The four multiplications in the standard implementation consume 53% of the total computing time for a typical tomographic study involving an array of $21^3$ points [S2, abstract only].

**Measured Performance:**
*   On 40 test walnuts with 15 input views, Siddon's method achieved SSIM 0.923, PSNR 37.69, MSE $1.28 \times 10^{-5}$, PCC 0.96, and runtime 11.3 minutes on a single NVIDIA RTX A6000 GPU [S6, unofficial].
*   Batch size is limited by memory constraints; e.g., $|\mathcal{R}| = 5.5 \times 10^5$ rays per batch [S6, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Exactly computes the discretized Beer-Lambert law, leading to higher fidelity novel views compared to interpolation methods [S6, unofficial]. It is widely used in slice-to-volume registration [S8].
*   **Limitations:** Inferior in accuracy to Joseph's and Köhler's methods when compared against ideal analytical values [S5, unofficial]. Nearest-neighbour interpolation (standard for Siddon) is too simplified for most applications; the input voxel volume must be at least double the resolution in each dimension compared to the desired reconstruction resolution to maintain accuracy [S5, unofficial]. The model does not account for patterns of reflection and scattering present in real X-ray systems [S8].

**When to Use:**
*   Use when exact geometric intersection lengths are required for dose calculation or differentiable rendering where high fidelity is prioritized over speed [S3, S6, unofficial].
*   Do not use when scatter/reflection modeling is needed or when computational resources are extremely limited and approximate interpolation is acceptable [S8].

## Background
Siddon's Algorithm was introduced by R.L. Siddon in 1985 in the paper "Fast calculation of the exact radiological path for a three-dimensional CT array", published in *Medical Physics* 12(2):252-5 [S4][S6, unofficial]. It was developed to address the enormous number of voxels on each ray and the enormous number of rays involved in tomographic studies, where straightforward ray-tracing would require time scaling with $N^3$ [S2, abstract only]. It is implemented in the LEAP software package for CPU (C/C++) and GPU (CUDA) forward and back projections [S7, unofficial].

## Sources
[S1] High performance volume ray casting: A branchless generalized Joseph projector, https://arxiv.org/abs/1609.00958v2, fetched 2026-10-24 (unofficial)
[S2] A fast ray-tracing technique for TCT and ECT studies, https://doi.org/10.1109/nssmic.1999.842846, fetched 2026-10-24 (abstract only)
[S3] Ray tracing: Bresenham's vs Siddon's algorithm, https://stackoverflow.com/questions/26713207/ray-tracing-bresenhams-vs-siddons-algorithm, fetched 2026-10-24 (unofficial)
[S4] rayTracing — matRad 3.2.3 documentation, https://matrad.readthedocs.io/en/stable/api/raytracing.html, fetched 2026-10-25
[S5] 5 Forward Projection through Voxel Volumes, https://www.cvl.isy.liu.se/education/undergraduate/tsbb31/download/TurbellPhDCh5.pdf, fetched 2026-10-25 (unofficial)
[S6] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S7] Differentiable Forward Projector for X-ray Computed ..., https://openreview.net/forum?id=dX8khDFGHv, fetched 2026-11-06 (unofficial)
[S8] renderers – diffdrr, https://vivekg.dev/DiffDRR/api/renderers.html, fetched 2026-10-29
