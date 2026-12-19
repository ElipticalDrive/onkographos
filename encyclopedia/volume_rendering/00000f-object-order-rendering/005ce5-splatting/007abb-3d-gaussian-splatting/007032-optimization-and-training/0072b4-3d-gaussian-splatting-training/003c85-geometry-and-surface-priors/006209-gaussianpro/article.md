# GaussianPro

Also called: 3D Gaussian Splatting with Progressive Propagation

## Overview
GaussianPro is a training optimization method for 3D Gaussian Splatting that improves geometric fidelity by introducing a progressive propagation strategy [S1, S2]. Unlike standard densification which relies solely on position gradients, GaussianPro utilizes propagated depth and normal maps from neighboring views to guide the growth and adjustment of Gaussians [S2]. It sets itself apart by explicitly enforcing normal consistency between neighboring views and introducing planar constraints, ensuring that the discrete Gaussian representation aligns more closely with surface geometry [S1, S2].

## How it works
GaussianPro integrates geometric priors into the densification and optimization pipeline [S2]. It generates initial depth and normal maps, propagates these values across neighboring pixels using patch matching, and uses the propagated information to identify regions requiring new Gaussians [S2].

### Inputs and Outputs
*   **Inputs:** Set of 3D Gaussians $\mathcal{G}$, input images from multiple views, and initial depth and normal estimates [S2].
*   **Outputs:** Optimized set of 3D Gaussians $\mathcal{G}'$ with improved geometric alignment [S2].

### Data Structures
The method relies on standard 3D Gaussian Splatting data structures augmented with geometric filters [G].
*   **Gaussian Attributes:** Standard fields: $\mathbf{c} \in \mathbb{R}^3$, $\mathbf{q} \in \mathbb{R}^4$ (quaternion), $\mathbf{s} \in \mathbb{R}^3$ (scale), $\alpha \in \mathbb{R}$, $\mathbf{c}_{sh} \in \mathbb{R}^{K \times 3}$ (SH coefficients) [G].
*   **Geometric Maps:** Depth map $D \in \mathbb{R}^{H \times W}$ and Normal map $N \in \mathbb{R}^{H \times W \times 3}$ for each view [S2].
*   **Propagated Maps:** $D_{prop}$ and $N_{prop}$, generated via patch matching [S2].

### Numbered Steps
1.  **Generate Initial Geometric Priors:** Compute initial depth $D$ and normal $N$ maps for each input view [S2].
2.  **Patch Matching Propagation:** Propagate depth and normal information from neighboring pixels in adjacent views to generate $D_{prop}$ and $N_{prop}$ [S2].
3.  **Geometric Filtering and Selection:** Identify pixels requiring additional Gaussians by comparing rendered and propagated maps [S2].
4.  **Gaussian Initialization:** Initialize new Gaussians at selected pixels using the propagated depth and normal information [S2].
5.  **Optimization with Geometric Losses:** Minimize the combined photometric, planar, and normal consistency losses during training [S2].

### Formulas and Definitions
*   **Normal Consistency Loss ($\mathcal{L}_{norm}$):** Enforces consistency between the Gaussian's rendered normal $\mathbf{n}_{rendered}$ and the propagated normal $\mathbf{n}_{prop}$ [S2].
    $$ \mathcal{L}_{norm} = \|\mathbf{n}_{rendered} - \mathbf{n}_{prop}\|_1 + (1 - \mathbf{n}_{rendered} \cdot \mathbf{n}_{prop}) $$
*   **Planar Loss ($\mathcal{L}_{planar}$):** Encourages Gaussians to conform to planar structures by minimizing the distance of Gaussian centers to fitted planes or penalizing deviations from local planarity [S2].
*   **Progressive Propagation:** The strategy updates Gaussians iteratively during training by considering normal consistency between neighboring views [S1, S2].

### Parameters
*   $\lambda_{planar}$: Weight for the planar loss [G].
*   $\lambda_{norm}$: Weight for the normal consistency loss [G].
*   Patch matching window size: Not given in the sources [S2].

### Edge Cases and Pitfalls
*   **Popping Artifacts:** Standard 3DGS can suffer from popping Gaussians due to discrete depth sorting, which GaussianPro mitigates through consistent geometric alignment [S1].
*   **Degenerate Input:** In textureless or reflective regions, depth and normal estimation may fail, requiring robust patch matching and geometric filtering [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_pro_step(gaussians, views, cameras, initial_depth, initial_normal):
    rendered_image, rendered_depth, rendered_normal = render_gaussians(gaussians, cameras)
    propagated_depth, propagated_normal = patch_match_propagation(initial_depth, initial_normal, cameras)
    loss_rgb = mean(abs(rendered_image - views[0].target))
    loss_norm = mean(abs(rendered_normal - propagated_normal)) + mean(1 - dot(normalize(rendered_normal), normalize(propagated_normal)))
    loss_planar = planar_loss(gaussians)
    total_loss = loss_rgb + lambda_norm * loss_norm + lambda_planar * loss_planar
    gaussians.backward(total_loss)
    pixels_to_densify = geometric_filter(rendered_depth, propagated_depth, rendered_normal, propagated_normal)
    for p in pixels_to_densify:
        new_g = initialize_gaussian(p, propagated_depth[p], propagated_normal[p], cameras)
        gaussians.add(new_g)
    return total_loss

def render_gaussians(gaussians, cameras):
    H, W = cameras.height, cameras.width
    img = zeros((H, W, 3))
    dep = zeros((H, W))
    nor = zeros((H, W, 3))
    for g in gaussians:
        center_2d, cov_2d, depth = project_to_screen(g.c, g.q, g.s, cameras)
        weight = compute_splat_weight(cov_2d, center_2d)
        img += weight * g.alpha * sample_sh(g.c_sh, center_2d)
        dep += weight * depth
        nor += weight * g.normal
    return img, dep, nor

def patch_match_propagation(depth, normal, cameras):
    H, W = depth.shape
    prop_depth = depth.copy()
    prop_normal = normal.copy()
    for view in cameras.neighboring_views:
        for y in range(H):
            for x in range(W):
                best_uv = find_best_patch(depth, view.depth, view.normal, (x, y))
                prop_depth[y, x] = view.depth[best_uv]
                prop_normal[y, x] = view.normal[best_uv]
    return prop_depth, prop_normal

def geometric_filter(rendered_depth, propagated_depth, rendered_normal, propagated_normal):
    depth_diff = abs(rendered_depth - propagated_depth)
    normal_diff = 1 - dot(normalize(rendered_normal), normalize(propagated_normal))
    threshold = 0.05
    return where((depth_diff > threshold) | (normal_diff > threshold))

def initialize_gaussian(p, depth, normal, cameras):
    c = unproject_pixel(p, depth, cameras)
    q = normal_to_quaternion(normal)
    s = ones(3) * 0.1
    alpha = 0.8
    c_sh = zeros((3, 3))
    return Gaussian(c=c, q=q, s=s, alpha=alpha, c_sh=c_sh)

def planar_loss(gaussians):
    loss = 0.0
    for g in gaussians:
        plane_normal, plane_origin = fit_local_plane(g.neighbors)
        loss += abs(dot(g.c - plane_origin, plane_normal))
    return loss

def project_to_screen(c, q, s, camera):
    c_cam = camera.R @ c + camera.t
    cov_cam = camera.R @ (q @ diag(s) @ q.T) @ camera.R.T
    proj_cov = camera.K @ cov_cam @ camera.K.T
    return c_cam[:2], proj_cov[:2, :2], c_cam[2]

def compute_splat_weight(cov_2d, center_2d):
    inv_cov = inv(cov_2d)
    dist = (center_2d - center_2d) @ inv_cov @ (center_2d - center_2d)
    return exp(-0.5 * dist)

def find_best_patch(ref_depth, target_depth, target_normal, uv, window=3):
    best_uv = uv
    min_dist = inf
    for dy in range(-window, window + 1):
        for dx in range(-window, window + 1):
            cand = (uv[0] + dx, uv[1] + dy)
            if 0 <= cand[0] < target_depth.shape[1] and 0 <= cand[1] < target_depth.shape[0]:
                dist = mean((ref_depth - target_depth[cand])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_uv = cand
    return best_uv

def fit_local_plane(points):
    mean_p = mean(points, axis=0)
    cov = cov(points)
    eigenvalues, eigenvectors = eig(cov)
    return eigenvectors[:, argmin(eigenvalues)], mean_p

def unproject_pixel(uv, depth, camera):
    x = (uv[0] - camera.cx) * depth / camera.fx
    y = (uv[1] - camera.cy) * depth / camera.fy
    z = depth
    return camera.R.T @ (array([x, y, z]) - camera.t)

def normal_to_quaternion(normal):
    return normalize(array([normal[1], normal[2], normal[0], 1.0]))

def sample_sh(c_sh, uv):
    return c_sh[0] + c_sh[1] * uv[0] + c_sh[2] * uv[1]
```

## Subtopics

### Surface and Geometry Alignment
Aligns discrete Gaussians with surface geometry using normal consistency and plane constraints [S1]. Choose when standard photometric optimization yields geometrically inconsistent surfaces [G]. [9267-surface-and-geometry-alignment.md]

### NeuSG
Uses neural implicit surfaces to guide Gaussian placement [G]. Choose when implicit representations better capture complex topology [G]. [9172-neusg.md]

### GSDF
Uses a signed distance function to guide densification [G]. Choose when explicit SDF supervision is available [G]. [9205-gsdf.md]

## Operating characteristics
*   **Time Complexity:** Increased per-step time due to patch matching propagation and additional loss computations [S2].
*   **Memory Complexity:** Standard 3DGS memory overhead, plus storage for depth/normal maps and propagated values [S2].
*   **Strengths:** Reduces popping artifacts, improves geometric accuracy, and handles complex surfaces better than standard 3DGS [S1, S2].
*   **Limitations:** Relies on the quality of initial depth/normal estimates; patch matching can be computationally expensive [S2].
*   **When to Use:** When high geometric fidelity is required, or when standard 3DGS produces artifacts like popping or poor surface reconstruction [S1, S2].

## Background
GaussianPro was introduced to improve the reconstruction quality of 3D Gaussian Splatting by addressing geometric inconsistencies in discrete representations [S1]. It builds on the observation that physical-based constraints and geometric priors can mitigate artifacts [S1]. The method was cited in surveys of recent advances in 3D Gaussian Splatting [S1] and compression methods [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
