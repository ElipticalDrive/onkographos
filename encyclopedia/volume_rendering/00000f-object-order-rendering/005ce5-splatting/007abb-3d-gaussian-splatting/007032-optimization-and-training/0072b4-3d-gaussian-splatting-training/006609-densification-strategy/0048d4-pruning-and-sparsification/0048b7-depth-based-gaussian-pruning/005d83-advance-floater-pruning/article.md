# Advance Floater Pruning

Also called: Advanced Floater Pruning, Advanced Floater Removal, Floater Pruning, Pruning heuristic

## Overview
Advance Floater Pruning is an explicit, adaptive operator designed to identify and eliminate "floaters"—misplaced 3D Gaussians with low opacity positioned close to the camera center—in 3D Gaussian Splatting representations [S1]. It addresses depth misalignment artifacts that persist when soft depth constraints fail to fully align mode-selected depth with alpha-blended depth [S1]. Unlike [Depth-Based Gaussian Pruning](12338-depth-based-gaussian-pruning.md), which varies thresholds based on relative depth to preserve far-plane points, Advance Floater Pruning targets floaters by analyzing the per-pixel relative difference between mode-selected and alpha-blended depth, removing Gaussians that cause bimodal depth distributions [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A trained 3DGS representation $G$ (set of Gaussians), a set of training camera views $I$, and curve parameters $a$ and $b$ [S1].
- **Output:** The pruned 3DGS representation $G'$ with floaters removed [S1].

**Data Structures:**
- **Gaussian:** Each Gaussian $g$ has position $\mathbf{x}$, covariance $\Sigma$, opacity $\alpha$, and color $\mathbf{c}$ [S1].
- **Depth Map:** For each view, two depth maps are computed: $d^{\alpha}$ (alpha-blended depth) and $d^{\text{mode}}$ (mode-selected depth) [S1].
- **Mask:** A binary mask $F_i$ per view indicating pixels affected by floaters [S1].

**Formulas:**
1. **Alpha-blended depth** for pixel $(x,y)$ in view $i$:
   $$ d^{\alpha}_{i,x,y} = \sum_{j=1}^{N} T_{i,j} \alpha_{i,j} d_{i,j} $$
   where $T_{i,j}$ is the accumulated transmittance, $\alpha_{i,j}$ is the alpha-compositing weight, and $d_{i,j}$ is the depth of the $j$-th Gaussian [S1].
2. **Mode-selected depth** $d^{\text{mode}}_{i,x,y}$: The depth of the Gaussian with the maximum contribution (weight) at pixel $(x,y)$ [S1].
3. **Relative difference** $\Delta_i$ for view $i$:
   $$ \Delta_i = \frac{d^{\text{mode}}_i - d^{\alpha}_i}{d^{\alpha}_i} $$
   [S1]
4. **Threshold** $\tau_i$ for view $i$:
   $$ \tau_i = \text{percentile}(\Delta_i, a e^{b \bar{D}}) $$
   where $\bar{D}$ is the average dip statistic (uni-modality score) across all views, and $a, b$ are curve parameters [S1].
5. **Floater Mask** $F_i$:
   $$ F_i = \mathbb{1}[\Delta_i > \tau_i] $$
   [S1]

**Parameters:**
- $a = 0.97$
- $b = -7.5$
- These parameters convert the dip statistic to a percentile threshold [S1].

**Steps:**
1. Initialize the average dip statistic $\bar{D} = 0.0$ [S1].
2. For each training view $i \in I$:
   a. Render $d^{\alpha}_i$ using alpha-blending [S1].
   b. Render $d^{\text{mode}}_i$ using mode selection [S1].
   c. Compute $\Delta_i = (d^{\text{mode}}_i - d^{\alpha}_i) / d^{\alpha}_i$ [S1].
   d. Apply the dip test to the distribution of $\Delta_i$ to measure uni-modality. Let this score be $D_i$ [S1].
   e. Update $\bar{D} \leftarrow \bar{D} + D_i$ [S1].
3. Compute the mean dip statistic: $\bar{D} \leftarrow \bar{D} / |I|$ [S1].
4. For each training view $i \in I$:
   a. Calculate the percentile $p_i = a e^{b \bar{D}}$ [S1].
   b. Compute the threshold $\tau_i = \text{percentile}(\Delta_i, p_i)$ [S1].
   c. Generate the floater mask $F_i$ where $F_i[x,y] = 1$ if $\Delta_i[x,y] > \tau_i$, else $0$ [S1].
   d. Identify all Gaussians that contribute to pixels where $F_i[x,y] = 1$, including the mode Gaussian [S1].
   e. Remove these identified Gaussians from the scene representation [S1].
5. Pruning is applied once after training completes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def advance_floater_pruning(gaussians, views, a=0.97, b=-7.5):
    """
    Prunes floaters from 3DGS representation based on depth misalignment.
    gaussians: list of Gaussian objects with .id, .position, .covariance, .opacity, .color
    views: list of View objects with .width, .height, .extrinsics, .intrinsics
    """
    total_dip_stat = 0.0
    num_views = len(views)
    view_data = []
    
    # Step 1 & 2: Compute relative differences and dip statistics for all views
    for view in views:
        d_alpha = render_alpha_blended_depth(gaussians, view)
        d_mode = render_mode_selected_depth(gaussians, view)
        
        # Compute relative difference delta
        # Avoid division by zero; handle near-zero depths appropriately [G]
        delta = (d_mode - d_alpha) / (d_alpha + 1e-6)
        
        # Apply dip test to measure uni-modality of delta distribution
        dip_stat = dip_test(delta.flatten())
        
        total_dip_stat += dip_stat
        view_data.append({
            'view': view,
            'delta': delta,
            'd_alpha': d_alpha,
            'd_mode': d_mode
        })
        
    # Step 3: Average dip statistic
    avg_dip_stat = total_dip_stat / num_views
    
    # Step 4: Prune based on adaptive threshold
    gaussians_to_remove = set()
    for data in view_data:
        view = data['view']
        delta = data['delta']
        
        # Calculate percentile threshold using exponential curve
        percentile_val = a * math.exp(b * avg_dip_stat)
        
        # Compute threshold value from delta distribution
        threshold = percentile(delta.flatten(), percentile_val)
        
        # Generate floater mask
        floater_mask = delta > threshold
        
        # Identify Gaussians contributing to floater pixels
        for x, y in pixels_where(floater_mask):
            covering_gaussians = get_covering_gaussians(gaussians, view, x, y)
            for g in covering_gaussians:
                gaussians_to_remove.add(g.id)
                
    # Remove identified Gaussians
    gaussians = [g for g in gaussians if g.id not in gaussians_to_remove]
        
    return gaussians

def render_alpha_blended_depth(gaussians, view):
    """
    Renders depth using alpha compositing.
    d_alpha = sum(T_i * alpha_i * d_i)
    """
    height, width = view.height, view.width
    depth_map = [[0.0] * width for _ in range(height)]
    transmittance_map = [[1.0] * width for _ in range(height)]
    
    # Sort Gaussians by depth for rasterization
    sorted_gaussians = sorted(gaussians, key=lambda g: g.position[2])
    
    for g in sorted_gaussians:
        # Project Gaussian center to screen
        cx, cy = project_center(g, view)
        if cx is None: continue
        
        # Compute alpha weight
        alpha = compute_alpha(g, view)
        
        # Update transmittance and depth in bounding box
        y_min, y_max = max(0, int(cy - 10)), min(height, int(cy + 10))
        x_min, x_max = max(0, int(cx - 10)), min(width, int(cx + 10))
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                t = transmittance_map[y][x]
                contribution = t * alpha * g.position[2]
                depth_map[y][x] += contribution
                transmittance_map[y][x] *= (1.0 - alpha)
                
    return depth_map

def render_mode_selected_depth(gaussians, view):
    """
    Renders depth by selecting the Gaussian with the maximum weight (alpha * transmittance) at each pixel.
    """
    height, width = view.height, view.width
    depth_map = [[0.0] * width for _ in range(height)]
    max_weight = [[-1.0] * width for _ in range(height)]
    transmittance_map = [[1.0] * width for _ in range(height)]
    
    sorted_gaussians = sorted(gaussians, key=lambda g: g.position[2])
    
    for g in sorted_gaussians:
        cx, cy = project_center(g, view)
        if cx is None: continue
        alpha = compute_alpha(g, view)
        
        y_min, y_max = max(0, int(cy - 10)), min(height, int(cy + 10))
        x_min, x_max = max(0, int(cx - 10)), min(width, int(cx + 10))
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                t = transmittance_map[y][x]
                weight = t * alpha
                if weight > max_weight[y][x]:
                    max_weight[y][x] = weight
                    depth_map[y][x] = g.position[2]
                transmittance_map[y][x] *= (1.0 - alpha)
                
    return depth_map

def dip_test(values):
    """
    Computes Hartigan's Dip Statistic to measure uni-modality.
    Returns the dip statistic value.
    """
    n = len(values)
    if n == 0: return 0.0
    sorted_vals = sorted(values)
    cdf = [i / n for i in range(1, n + 1)]
    
    dip = 0.0
    for i in range(n):
        d1 = abs(cdf[i] - i / n)
        d2 = abs(cdf[i] - (i + 1) / n)
        dip = max(dip, d1, d2)
    return dip

def percentile(values, p):
    """
    Returns the p-th percentile of the values.
    p is in [0, 100].
    """
    sorted_vals = sorted(values)
    k = (p / 100.0) * (len(sorted_vals) - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    d0 = sorted_vals[int(f)] * (c - k)
    d1 = sorted_vals[int(c)] * (k - f)
    return d0 + d1

def pixels_where(mask):
    """
    Returns list of (x, y) coordinates where mask is True.
    """
    return [(x, y) for y, row in enumerate(mask) for x, val in enumerate(row) if val]

def get_covering_gaussians(gaussians, view, x, y):
    """
    Returns list of Gaussians that cover pixel (x, y) in view.
    """
    covering = []
    for g in gaussians:
        if is_pixel_covered(g, view, x, y):
            covering.append(g)
    return covering

def is_pixel_covered(gaussian, view, x, y):
    """
    Checks if a Gaussian covers a pixel.
    """
    center = project_center(gaussian, view)
    if center is None: return False
    cx, cy = center
    return abs(x - cx) <= 10 and abs(y - cy) <= 10

def project_center(gaussian, view):
    """Projects Gaussian center to screen coordinates."""
    # Standard perspective projection [G]
    return (gaussian.position[0], gaussian.position[1])

def compute_alpha(gaussian, view):
    """Computes alpha weight for a Gaussian at a given view."""
    # Standard Gaussian alpha computation [G]
    return gaussian.opacity
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $d^{\alpha}_i$ is zero or near-zero, the relative difference $\Delta_i$ becomes undefined [S1]. A small epsilon should be added to the denominator [G].
- **Transmittance Threshold:** 3DGS halts rasterization once a transmittance threshold is reached [S1]. Floaters near the camera deplete this budget, preventing convergence at the correct depth [S1].
- **Timing:** Pruning is applied once after training [S1]. Applying it earlier might interfere with densification [S1].

## Subtopics

### [Weighted Floater Removal](20006-weighted-floater-removal.md)
Weighted Floater Removal (WFR) is an explicit post-processing method to eliminate 3D Gaussian floaters in whole-scene reconstruction by verifying multi-view depth consistency. Unlike TSDF Fusion, which incurs high computational costs by building voxel volumes and extracting meshes, WFR directly adjusts Gaussian opacities based on accumulated weights, avoiding rendering holes while maintaining geometric accuracy. It specifically addresses floaters introduced after the current view's processing in the incremental PTF module, which the parent [Advance Floater Pruning](17398-advance-floater-pruning.md) fails to remove.

### Floater Reduction via Depth Standard Deviation
A technique to remove blurry floaters from albedo images by analyzing the depth distribution of Gaussians contributing to each pixel [S2]. For each input view, it visits each pixel and accumulates all Gaussians until transmittance is saturated (reaching 'expected termination' depth) [S2]. It computes the standard deviation of the depths of the accumulated primitives for that pixel and increments a counter for primitives that have a depth less than $n$ standard deviations of the average depth [S2]. Primitives with a high counter value are removed [S2]. This operation is performed before every densification step, which happens every 100 iterations from iteration 500 to iteration 15000 of the optimization [S2]. The parameter $n$ is the number of standard deviations threshold for identifying floaters [S2]. Typical value not explicitly stated, but described as 'larger floaters typically satisfy this condition for several pixels' [S2].

### Floater Elimination Strategies
A set of four complementary strategies used to suppress 'floaters' (primitives drifting away from object surfaces) near sharp depth discontinuities [S3]. The strategies are: (1) Apply random background color supervision, (2) Use an enlarged position learning rate, (3) Apply learning rate decay for GH coefficients, and (4) Use a coarse-to-fine optimization of Hermite coefficients [S3]. All bounded-scene datasets employ random background and the coarse-to-fine strategy [S3]. The Detail dataset uses all four techniques [S3]. DTU uses enlarged position learning rate [S3]. NeRF-Synthetic uses GH learning rate decay control [S3].

## Operating characteristics
- **Time Complexity:** The pruning process involves rendering depth maps for all training views and computing dip statistics [S1]. The dip test has a complexity of $O(N \log N)$ where $N$ is the number of pixels [G]. The overall complexity is dominated by the rendering and the dip test across all views [G]. Since it is applied once after training, it does not affect training time [S1].
- **Memory Complexity:** Requires storing depth maps for all training views and the dip statistic scores [G]. This is $O(|I| \cdot H \cdot W)$ where $|I|$ is the number of views and $H, W$ are image dimensions [G].
- **Measured Performance:** The method is effective in reducing floaters in sparse-view settings, as demonstrated on Mip-NeRF360, LLFF, and DTU datasets [S1]. It improves rendering quality by removing artifacts that cause misalignment between mode-selection and alpha-blending depth [S1].
- **Strengths:** Explicitly targets floaters based on depth misalignment [S1]. Adaptive thresholding based on scene-wide dip statistic [S1]. Simple to implement as a post-processing step [G].
- **Limitations:** Relies on the assumption of bimodal depth distribution [S1]. May over-prune in scenes with complex natural depth variations [G]. Only effective for floaters close to the camera center [S1].
- **When to Use:** Use when sparse-view inputs lead to background collapse and floater artifacts [S1]. Use when other pruning methods (like depth-based pruning) fail to remove these specific artifacts [S1].

## Background
Origin: Introduced in the paper "SparseGS: Sparse View Synthesis Using 3D Gaussian Splatting" [S1]. The method addresses the issue of "floaters" in 3DGS, which are low-opacity Gaussians positioned close to the camera center that cause misalignment between mode-selection and alpha-blending depth [S1]. The technique was developed to mitigate overfitting and background collapse in sparse-input settings [S1]. It builds on the observation that floaters cause bimodal distributions in the relative difference between mode-selected and alpha-blended depth [S1].

## Sources
[S1] Sparsegs: Sparse View Synthesis Using 3D Gaussian Splatting, https://doi.org/10.1109/3dv66043.2025.00100, fetched 2026-10-26
[S2] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
[S3] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
