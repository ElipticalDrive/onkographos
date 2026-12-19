# Progressive Sparse Voxels Optimization

Also called: Progressive Sparse Voxels, Progressive Voxel Allocation

## Overview
Progressive Sparse Voxels Optimization is a coarse-to-fine reconstruction strategy for explicit voxel representations that gradually refines a 3D scene by alternating between field optimization and structural modification of a Sparse Voxel Octree (SVO) [S1][S2, unofficial]. It distinguishes itself from static grid methods by dynamically pruning voxels and subdividing occupied regions to balance memory efficiency and geometric detail [S1][S2, unofficial]. It builds on [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md) by introducing specific heuristics for voxel sampling rates and priority-based subdivision [S1].

## How it works
**Inputs:** A set of input frames with known camera parameters (positions, orientations, intrinsics including horizontal FOV $\theta_{\text{fov-x}}$ and image width $W$) [S1].
**Outputs:** An optimized Sparse Voxel Octree (SVO) containing Spherical Harmonic (SH) coefficients for color and grid point densities for volume opacity [S1].

**Data Structures:**
*   **Sparse Voxel Octree (SVO):** A hierarchical grid where each node represents a voxel [S1].
    *   **Voxel Attributes:**
        *   `SH`: Spherical Harmonic coefficients (view-dependent color).
        *   `Density`: Volume density value (or raw density parameter).
        *   `Priority`: Float value used for subdivision ranking.
        *   `Sampling Rate` ($v_{\text{rate}}$): Float value indicating observation frequency.
    *   **Grid Points:** Shared vertices at voxel corners storing density values [S1].
*   **Camera Parameters:** For each camera $i$:
    *   $\mathbf{r}_o^{(i)}$: Origin position.
    *   $\ell^{(i)}$: Look-at vector.
    *   $\theta_{\text{fov-x}}^{(i)}$: Horizontal field of view.
    *   $W^{(i)}$: Image width.

**Parameters:**
*   $h_{\text{lv}}$: Number of levels for dense grid initialization in bounded scenes and main region of unbounded scenes [S1].
*   $h_{\text{out}}$: Number of background shell levels in unbounded scenes [S1].
*   $h_{\text{ratio}}$: Ratio of number of voxels in background to main regions after initialization [S1].
*   $h_{\text{geo}}$: Negative number for initial raw density to ensure near-zero activated density ($\exp(h_{\text{geo}}) \approx 0$) [S1].
*   $h_{\text{prune}}$: Threshold for maximum blending weight to prune voxels [S1].
*   $h_{\text{every}}$: Number of training iterations between adaptive pruning and subdivision operations [S1].
*   $h_{\text{rate}}$: Threshold for sampling rate ($v_{\text{rate}} < 2h_{\text{rate}}$) to set subdivision priority to zero [S1].
*   $h_{\text{percent}}$: Percentage of voxels with highest priority to subdivide [S1].
*   $\lambda_{\text{ssim}}, \lambda_{\text{T}}, \lambda_{\text{dist}}, \lambda_{\text{R}}, \lambda_{\text{tv}}$: Weights for SSIM, Total Variation, Distortion, Regularization, and TV losses in the optimization objective [S1].
*   $h_L$: Minimum voxel size in the scene resolution $2^L$ (used in S2 for learning thickness) [S2, unofficial].
*   $q$: Fraction of highest-loss voxels to refine when capping memory growth (S2) [S2, unofficial].

**Steps:**

1.  **Scene Initialization:**
    *   **Bounded Scenes:** Initialize layout as a dense grid with $h_{\text{lv}}$ levels [S1]. Remove voxels unobserved by any training images [S1]. The number of voxels is $\le (2^{h_{\text{lv}}})^3$ [S1].
    *   **Unbounded Scenes:**
        1.  Split space into main and unbounded background regions [S1].
        2.  **Main Region:** Define a cuboid centered at the average camera position with radius equal to the median distance between the center and the cameras [S1]. Initialize a dense grid with $h_{\text{lv}}$ levels [S1].
        3.  **Background Region:** Allocate $h_{\text{out}}$ levels of background shells enclosing the main region (radius $2^{h_{\text{out}}}$ of the main region) [S1]. Start with the coarsest voxel size (56 voxels per shell level, derived from $4^3 - 2^3$) [S1].
        4.  Iteratively subdivide shell voxels with the highest sampling rate and remove unobserved voxels until the ratio of background to main voxels is $h_{\text{ratio}}$ [S1]. Total voxels $\le (1 + h_{\text{ratio}})(2^{h_{\text{lv}}})^3$ [S1].
    *   **Parameter Initialization:** Set voxel raw density to $h_{\text{geo}}$ (negative) so initial activated density is near zero [S1]. Set SH coefficients to zero for non-zero degrees; set view-independent zero-degree component to yield gray color (intensity 0.5) [S1].

2.  **Compute Voxel Sampling Rate:**
    For each voxel, compute the maximum sampling rate $v_{\text{rate}}$ across all $N_{\text{cam}}$ training cameras to estimate the number of rays hitting the voxel along the image's horizontal axis [S1]:
    $$
    v_{\text{rate}} = \max_{i}^{N_{\text{cam}}} \frac{v_s}{v_{\text{interval}}^i}
    $$
    $$
    v_{\text{interval}}^{(i)} = (\mathbf{v}_c - \mathbf{r}_o^{(i)}) \mathbf{T} \ell^{(i)} \cdot \tan\left(0.5 \cdot \theta_{\text{fov-x}}^{(i)}\right)
    $$
    Where $\mathbf{v}_c$ is the voxel center, $\mathbf{r}_o^{(i)}$ is the camera origin, $\ell^{(i)}$ is the camera look-at vector, and $\theta_{\text{fov-x}}^{(i)}$ is the horizontal FOV. $v_s$ is the voxel size. $\mathbf{T}$ denotes the transpose operation, making the term a dot product [S1].

3.  **Optimization Loop:**
    Iterate through training steps. The overall loss function is [S1]:
    $$
    \mathcal{L} = \mathcal{L}_{\text{mse}} + \lambda_{\text{ssim}} \mathcal{L}_{\text{ssim}} + \lambda_{\text{T}} \mathcal{L}_{\text{T}} + \lambda_{\text{dist}} \mathcal{L}_{\text{dist}} + \lambda_{\text{R}} \mathcal{L}_{\text{R}} + \lambda_{\text{tv}} \mathcal{L}_{\text{tv}}
    $$
    Every $h_{\text{every}}$ iterations, perform Pruning and Subdivision [S1]. S2 modifies intervals to fixed 1000 iterations for pruning and 250 for subdivision [S2, unofficial].

4.  **Adaptive Pruning:**
    *   **Method 1 (S1):** Compute the maximum blending weight ($T_i \alpha_i$) of each voxel using all training cameras [S1]. Remove voxels where the maximum blending weight is lower than $h_{\text{prune}}$ [S1].
    *   **Method 2 (S2):** Every 1000 iterations, prune voxels unlikely to contribute to the surface [S2, unofficial]. A voxel $v$ is removed if: (1) all eight corner SDF values ($\text{geo}_v$) share the same sign (no zero-crossing), and (2) all corner SDF magnitudes lie outside the current learning thickness band $\ell(s)$ [S2, unofficial]. The learning thickness $\ell(s)$ captures 99% of weight, approximated as $\ell(s) \approx \frac{2 \ln(199)}{s}$, normalized by minimum voxel size $h_L$ to $\tilde{\ell}(s) = \ell(s) / h_L$ [S2, unofficial]. As training progresses ($s$ increases), the band narrows, making pruning more aggressive [S2, unofficial]. A safety margin tied to current voxel size $h_v$ is kept to avoid over-pruning at coarse stages [S2, unofficial].

5.  **Subdivision:**
    *   **Priority Calculation (S1):** Accumulate subdivision priority for each voxel:
        $$
        v_{\text{priority}} = \sum_{r \in R} \left\| \alpha(r) \cdot \frac{\partial \mathcal{L}(r)}{\partial \alpha(r)} \right\|
        $$
        Where $R$ is the set of all training pixel rays over the last $h_{\text{every}}$ iterations, $\mathcal{L}(r)$ is the training loss of ray $r$, and $\alpha(r)$ is the alpha contribution [S1].
    *   **Overfitting Guard (S1):** If a voxel's maximum sampling rate $v_{\text{rate}} < 2h_{\text{rate}}$, set its priority to zero to prevent overfitting to few pixels [S1].
    *   **Selection:** Select voxels with priority above the top $h_{\text{percent}}$ percent to subdivide [S1]. This increases the total voxel count by $h_{\text{percent}} \cdot (8-1)$ percent [S1].
    *   **Constraints (S2):** Only split voxels that: (1) are likely on the surface (mixed corner signs or corners within the learning thickness band), and (2) are not yet at the finest allowed level [S2, unofficial].
    *   **Memory Capping (S2):** When refining from level $L=9$ to $L=10$, instead of splitting all eligible voxels, select only the highest-loss fraction (top $q\%$) to refine [S2, unofficial].
    *   **Execution:** Subdivide selected voxels every 250 iterations (S2) or every $h_{\text{every}}$ iterations (S1) [S1][S2, unofficial]. Remove source voxels once subdivided, keeping only leaf nodes in the Octree [S1][S2, unofficial].

6.  **Update Attributes on Prune/Subdivide:**
    *   **SH Coefficients:** Pruned SH coefficients are removed with their voxels [S1]. Duplicated to subdivided children voxels [S1].
    *   **Grid Point Densities:** Pruning: Remove a grid point only if it does not belong to any remaining voxel corners [S1]. Subdivision: Use trilinear interpolation to compute densities of new grid points [S1]. Duplicated grid points (shared by children) are merged and their densities averaged [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_scene(cameras, is_unbounded, h_lv, h_out, h_ratio):
    if not is_unbounded:
        grid = DenseGrid(levels=h_lv)
        grid.remove_unobserved(cameras)
        return grid
    
    center = sum(cam.pos for cam in cameras) / len(cameras)
    radii = sorted(distance(center, cam.pos) for cam in cameras)
    radius = radii[len(cameras)//2]
    main_grid = DenseGrid(levels=h_lv, center=center, radius=radius)
    
    background_shells = []
    for level in range(h_out):
        shell_radius = radius * (2 ** level)
        # Start with coarsest voxel size: 4^3 - 2^3 = 56 voxels per shell level
        shell_voxels = [Voxel.create_shell_voxel(shell_radius, level) for _ in range(56)]
        background_shells.append(shell_voxels)
        
    main_voxel_count = len(main_grid.voxels)
    while sum(len(shell) for shell in background_shells) / main_voxel_count < h_ratio:
        for shell in background_shells:
            candidates = sorted(shell, key=lambda v: compute_sampling_rate(v, cameras), reverse=True)
            for v in candidates:
                if v.is_observed(cameras):
                    v.subdivide()
                else:
                    v.remove()
            shell.prune_empty()
            
    return HierarchicalGrid(main=main_grid, background=background_shells)

def compute_sampling_rate(voxel, cameras):
    max_rate = 0.0
    for cam in cameras:
        z_dist = dot(voxel.center - cam.origin, cam.lookat)
        unit_pixel_size = tan(0.5 * cam.h_fov)
        v_interval = z_dist * unit_pixel_size
        rate = voxel.size / v_interval
        if rate > max_rate:
            max_rate = rate
    return max_rate

def optimize_scene(scene, cameras, ground_truth, iterations, h_every):
    for voxel in scene.all_voxels():
        voxel.raw_density = h_geo
        voxel.sh_coeffs = [0.0] * 16
        voxel.sh_coeffs[0] = 0.5  # Zero-degree component
        
    recent_rays = []
    for iter in range(iterations):
        render_images = scene.render(cameras)
        loss = compute_loss(render_images, ground_truth)
        apply_gradients(loss)
        
        # Track rays for priority calculation
        if iter % h_every == 0:
            recent_rays = scene.get_rays_from_last_h_every_iters()
            
        if iter % h_every == 0:
            perform_pruning_s1(scene, cameras)
            perform_subdivision_s1(scene, cameras, recent_rays)
            
        if iter % 1000 == 0:
            perform_pruning_s2(scene)

def perform_pruning_s1(scene, cameras):
    for voxel in scene.all_voxels():
        max_blending = max(transmittance * alpha for cam in cameras for transmittance, alpha in voxel.get_blending_weights(cam))
        if max_blending < h_prune:
            voxel.mark_for_removal()
    scene.remove_marked_voxels()
    scene.update_grid_points()

def perform_pruning_s2(scene):
    learning_thickness = 2 * log(199) / current_s
    normalized_thickness = learning_thickness / h_L
    safety_margin = current_voxel_size * 0.1  # [G] Small margin to avoid over-pruning
    for voxel in scene.all_voxels():
        corners = voxel.get_corner_sdf_values()
        signs = [1 if c > 0 else -1 for c in corners]
        magnitudes = [abs(c) for c in corners]
        
        if all(s == signs[0] for s in signs):
            if all(m > normalized_thickness + safety_margin for m in magnitudes):
                voxel.mark_for_removal()
    scene.remove_marked_voxels()
    scene.update_grid_points()

def perform_subdivision_s1(scene, cameras, recent_rays):
    priorities = {}
    for voxel in scene.all_voxels():
        v_rate = compute_sampling_rate(voxel, cameras)
        if v_rate < 2 * h_rate:
            priorities[voxel] = 0
            continue
            
        priority = 0.0
        for ray in recent_rays:
            alpha = ray.alpha_contribution(voxel)
            grad = ray.loss_gradient(voxel)
            priority += norm(alpha * grad)
        priorities[voxel] = priority
        
    eligible = []
    for voxel, p in priorities.items():
        if p > 0:
            corners = voxel.get_corner_sdf_values()
            signs = [1 if c > 0 else -1 for c in corners]
            magnitudes = [abs(c) for c in corners]
            learning_thickness = 2 * log(199) / current_s
            normalized_thickness = learning_thickness / h_L
            
            is_surface = (len(set(signs)) > 1) or any(m <= normalized_thickness for m in magnitudes)
            if is_surface and not voxel.is_finest_level():
                eligible.append((voxel, p))
                
    if current_level == 9:
        eligible = sorted(eligible, key=lambda x: x[1], reverse=True)[:int(len(eligible) * q / 100)]
    else:
        threshold = sorted([p for _, p in eligible], reverse=True)[int(len(eligible) * (1 - h_percent / 100))]
        eligible = [(v, p) for v, p in eligible if p >= threshold]
        
    for voxel, _ in eligible:
        voxel.subdivide()
        for child in voxel.children:
            child.sh_coeffs = voxel.sh_coeffs.copy()
            
    scene.remove_source_voxels()
    scene.update_grid_points()

def update_grid_points(scene):
    orphaned_points = [p for p in scene.grid_points if not p.belongs_to_any_active_voxel_corner()]
    for p in orphaned_points:
        scene.remove_grid_point(p)
        
    for voxel in scene.subdivided_voxels():
        for point in voxel.new_grid_points:
            if point.is_duplicate():
                point.density = sum(d.density for d in point.duplicates) / len(point.duplicates)
            else:
                point.density = trilinear_interpolate(point.position, scene.grid_points)
```

## Subtopics

### [Progressive Sparse Voxel Optimization](23430-progressive-sparse-voxel-optimization.md)
A variant that emphasizes the dynamic adaptation loop. It distinguishes itself by using SDF-based pruning conditions and explicit learning thickness bands, offering a more aggressive memory management strategy for surface reconstruction compared to the blending-weight-based pruning in the base method.

## Operating characteristics
*   **Time Complexity:** Depends on the number of voxels and rays [G]. Subdivision and pruning occur every $h_{\text{every}}$ iterations, adding overhead to the optimization loop [S1]. Priority calculation requires aggregating gradients over $h_{\text{every}}$ iterations [S1].
*   **Memory Complexity:** Bounded by $(1 + h_{\text{ratio}})(2^{h_{\text{lv}}})^3$ initially, growing dynamically with subdivision [S1]. The SVO structure ensures memory is only allocated for observed and relevant regions [G].
*   **Strengths:** High memory efficiency for large scenes by ignoring free space [G]. Adaptive resolution captures fine details where needed without global refinement [G].
*   **Limitations:** Requires careful tuning of parameters ($h_{\text{prune}}, h_{\text{rate}}, h_{\text{percent}}$) [G]. Risk of over-pruning if thresholds are too aggressive or under-pruning if too loose [G]. SDF-based pruning (S2) requires a signed distance field representation, which may not be available in pure radiance field settings without modification [S2, unofficial].
*   **When to use:** Large-scale scene reconstruction where memory is a constraint and camera coverage is sufficient to define a bounded or semi-bounded region [G].
*   **When not to use:** Scenes with very sparse camera views where sampling rate estimation is unreliable, or scenes where the background is complex and cannot be approximated by simple shells [G].

## Background
Progressive Sparse Voxels Optimization was introduced in the context of real-time high-fidelity radiance field rendering [S1]. The method was developed to address the memory limitations of dense voxel grids and the slow convergence of implicit representations [S1]. It leverages the efficiency of rasterization-based rendering (SVRaster) combined with the adaptability of octree structures [S1]. The approach has been further adapted for surface reconstruction tasks (SVRecon) to incorporate SDF-based priors [S2, unofficial].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26
[S2] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
