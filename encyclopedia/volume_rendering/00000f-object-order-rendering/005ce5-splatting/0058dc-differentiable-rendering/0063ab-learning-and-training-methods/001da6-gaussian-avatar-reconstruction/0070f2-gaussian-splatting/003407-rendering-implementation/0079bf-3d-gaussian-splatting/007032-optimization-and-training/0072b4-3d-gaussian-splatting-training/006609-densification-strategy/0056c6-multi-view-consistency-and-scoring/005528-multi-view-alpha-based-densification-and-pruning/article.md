# Multi-view Alpha-based Densification and Pruning

Also called: Multi-view Alphabased Densification and Pruning strategy, Multi-view Consistency-Guided Densification, Stratified Camera Sampling, Stratified Multi-view Alpha-Error Accumulation

## Overview
Multi-view Alpha-based Densification and Pruning is a training strategy for 3D Gaussian Splatting that replaces single-view gradient-based densification criteria with multi-view consistency guidance to suppress redundant primitives and prevent overfitting [S1][S2, unofficial]. It addresses the excessive Gaussian production and inflated point counts inherent in standard single-view gradient-based densification by leveraging alpha-weighted error accumulation across multiple viewpoints [S1][S2, unofficial]. Unlike its sibling [Multi-View Consistency Scoring for Densification](15464-multi-view-consistency-scoring-for-densification.md), which may use different scoring metrics, this method specifically utilizes alpha contributions and photometric loss thresholds to guide cloning, splitting, and pruning [S1][S2, unofficial].

## How it works
The method operates in three phases: Stratified Camera Sampling, Multi-view Alpha-Weighted Error Accumulation, and Consistency-Guided Densification/Pruning [S1][S2, unofficial].

### Inputs and Outputs
**Inputs:** Current set of 3D Gaussians $\mathcal{G}$, training camera set $\mathcal{C}_{all}$ with positions $\{t_i\}$ and viewing directions $\{v_i\}$, ground truth images $\{C_{gt}\}$, and hyperparameters $\lambda$, $\tau^+$, $\tau^-$, $Q_\tau^+$, $Q_\tau^-$, $o_{min}$, $N_{cam}$ (default 6), and $K$ [S1][S2, unofficial].
**Outputs:** Updated set of 3D Gaussians $\mathcal{G}'$ with modified parameters based on the computed masks $\mathcal{M}_{clone}$, $\mathcal{M}_{split}$, and $\mathcal{M}_{prune}$ [S1][S2, unofficial].

### Data Structures
*   **Gaussian $i$**: Contains position $\mu_i$, covariance $\Sigma_i$ (or scale $s_i$ and rotation $r_i$), opacity $o_i$, and spherical harmonic coefficients [S1][S2, unofficial].
*   **Metric Map $M$**: Binary map $M \in \{0, 1\}^{H \times W}$ per view [S1][S2, unofficial].
*   **Scores**: $S_i^+$ (importance score) and $S_i^-$ (pruning score) per Gaussian [S1][S2, unofficial].

### Steps

1.  **Estimate Scene Center and Stratified Camera Sampling**
    To ensure comprehensive geometric coverage and alleviate view redundancy, stratified sampling is employed [S1][S2, unofficial].
    
    1.1. Estimate the scene center $x^*$ by solving the linear least-squares system:
    $$ \sum_{i=1}^{N_{cam}} P_i x^* = \sum_{i=1}^{N_{cam}} P_i t_i $$
    where $P_i = I - v_i v_i^T$ is the projection matrix onto the subspace orthogonal to the $i$-th ray, and $I$ is the identity matrix [S2, unofficial].
    
    1.2. Transform camera positions $r_i = t_i - x^*$ into spherical coordinates $(\theta, \phi, \rho)$:
    $$ \theta = \text{arctan2}(r_y, r_x), \quad \phi = \arcsin\left(\frac{r_z}{\|r_i\|}\right), \quad \rho = \|r_i\| $$
    where $r_i = (r_x, r_y, r_z)$ [S2, unofficial].
    
    1.3. Discretize the angular space into $M_\theta$ azimuth bins and $M_\phi$ elevation bins. Group cameras by their bin indices [S2, unofficial].
    
    1.4. Uniformly sample one representative camera from each non-empty bin. Shuffle the selected candidates and truncate to a computational budget $K$ to yield the final camera subset $\mathcal{C}$ [S2, unofficial]. The default number of cameras sampled for the strategy is $N_{cam}=6$ [S1].

2.  **Render and Compute Photometric Loss**
    For each camera $c \in \mathcal{C}$, render the current Gaussian primitives to obtain image $C^c$ [S1][S2, unofficial]. Compute the pixel-wise photometric loss $\mathcal{L}$ using a hybrid objective [S1][S2, unofficial]:
    $$ \mathcal{L} = (1 - \lambda) \mathcal{L}_1(C, C_{gt}) + \lambda \mathcal{L}_{DSSIM}(C, C_{gt}) $$
    where $C$ is the rendered image, $C_{gt}$ is the ground truth, and $\lambda$ controls the weight between L1 and DSSIM components [S1][S2, unofficial].

3.  **Generate Metric Maps**
    Create binary metric maps $M^c \in \{0, 1\}^{H \times W}$ for each view $c$ to identify regions of poor and high-quality reconstruction [S1][S2, unofficial]:
    $$ M_{u,v}^{c,+} = \mathbb{I}(\mathcal{L}_{u,v} > \tau^+) $$
    $$ M_{u,v}^{c,-} = \mathbb{I}(\mathcal{L}_{u,v} < \tau^-) $$
    where $\mathbb{I}(\cdot)$ is the indicator function. $M_{u,v}^{c,+}=1$ flags poor reconstruction (densification target), and $M_{u,v}^{c,-}=1$ flags well-reconstructed regions (pruning target) [S1][S2, unofficial]. Typical values are $\tau^+ = 0.1$ and $\tau^- = 0.01$ [S1].

4.  **Multi-view Alpha-Weighted Error Accumulation**
    Map 2D image-space errors back to 3D Gaussian primitives [S1][S2, unofficial]. For each Gaussian $i$, compute the importance score $S_i^+$ and pruning score $S_i^-$ by summing alpha contributions across all flagged pixels in the metric maps for all sampled views [S1][S2, unofficial].
    
    Let $\Omega$ be the set of flagged pixels for a specific view (either $\Omega^+ = \{(u,v) | M_{u,v}^+ = 1\}$ or $\Omega^- = \{(u,v) | M_{u,v}^- = 1\}$) [S1][S2, unofficial]. The Gaussian alpha is defined as:
    $$ \alpha_i = o_i \exp\left(-\frac{1}{2} \Delta x_i^T \Sigma_i^{-1} \Delta x_i\right) $$
    where $\Delta x_i$ is the vector from the Gaussian center to the pixel center in 3D space, and $\Sigma_i$ is the covariance matrix [S1].
    
    The scores are computed as:
    $$ S_i^+ = \sum_{c=0}^{|\mathcal{C}|} \sum_{(u,v) \in \Omega^+} \alpha_i \cdot M_{uv}^{c,+} $$
    $$ S_i^- = \sum_{c=0}^{|\mathcal{C}|} \sum_{(u,v) \in \Omega^-} \mathcal{L}_{uv} \cdot \alpha_i \cdot M_{uv}^{c,-} $$
    where $\alpha_i$ is the contribution of Gaussian $i$ to pixel $(u,v)$ in view $c$ [S1][S2, unofficial].

5.  **Compute Densification and Pruning Masks**
    Combine the multi-view scores with standard 3DGS gradient-based criteria to form final masks [S1][S2, unofficial].
    
    *   **Base Masks**: Compute base clone mask $\mathcal{M}_{clone}^{base}$ and split mask $\mathcal{M}_{split}^{base}$ based on the standard positional gradient threshold $\|\nabla_{\mu_i} \mathcal{L}\|_2 > \tau$ [S1][S2, unofficial].
    
    *   **Final Masks**: Intersect base masks with importance quantile filters [S1][S2, unofficial]:
        $$ \mathcal{M}_{clone} = \mathcal{M}_{clone}^{base} \land \left( S_i^+ > Q_\tau^+(S^+) \right) $$
        $$ \mathcal{M}_{split} = \mathcal{M}_{split}^{base} \land \left( S_i^+ > Q_\tau^+(S^+) \right) $$
        where $Q_\tau^+(S^+)$ is the quantile of the importance score distribution $S^+$ [S2, unofficial]. A typical value is $Q_\tau^+ = 0.6$; larger values hinder densification [S1].
        
        $$ \mathcal{M}_{prune} = (o_i < o_{min}) \land \left( S_i^- > Q_\tau^-(S^-) \right) $$
        where $o_{min}$ is the opacity threshold for eliminating Gaussians, and $Q_\tau^-(S^-)$ is the quantile of the pruning score distribution [S1][S2, unofficial]. A typical value is $Q_\tau^- = 0.1$; smaller values result in more aggressive pruning [S1].

6.  **Apply Modifications**
    *   **Clone/Split**: For Gaussians where $\mathcal{M}_{clone}$ or $\mathcal{M}_{split}$ is true, perform cloning or splitting operations as defined in the parent [Densification Strategy](6234-densification-strategy.md) [S1][S2, unofficial].
    *   **Prune**: For Gaussians where $\mathcal{M}_{prune}$ is true, remove the Gaussian from the scene [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import statistics
import random

def multi_view_alpha_densification_pruning(gaussians, cameras_all, gt_images, 
                                          lambda_loss=0.2, tau_pos=0.1, tau_neg=0.01,
                                          q_pos=0.6, q_neg=0.1, o_min=0.01, 
                                          n_cam=6, k_budget=64):
    # Step 1: Stratified Camera Sampling
    # Estimate scene center x* by solving sum(P_i) x* = sum(P_i t_i)
    x_star = solve_3x3_least_squares(cameras_all)
    
    # Transform camera positions to spherical coordinates relative to x*
    spherical_cameras = []
    for cam in cameras_all:
        r = [cam.pos[j] - x_star[j] for j in range(3)]
        theta = math.atan2(r[1], r[0])
        phi = math.asin(r[2] / math.sqrt(sum(rj**2 for rj in r)))
        rho = math.sqrt(sum(rj**2 for rj in r))
        spherical_cameras.append({'cam': cam, 'theta': theta, 'phi': phi, 'rho': rho})
        
    # Discretize angular space into bins and sample representatives
    bins = {}
    for item in spherical_cameras:
        theta_bin = int(item['theta'] / (2 * math.pi) * 10) % 10
        phi_bin = int(item['phi'] / math.pi * 10) % 10
        key = (theta_bin, phi_bin)
        if key not in bins:
            bins[key] = []
        bins[key].append(item)
        
    candidates = []
    for key in bins:
        if bins[key]:
            candidates.append(bins[key][0]) # Pick first representative
            
    # Shuffle and truncate to budget K
    random.shuffle(candidates)
    camera_subset = candidates[:min(k_budget, len(candidates))]
    
    # Step 2 & 3: Render and Compute Metric Maps
    metric_maps_pos = {}
    metric_maps_neg = {}
    losses = {}
    
    for cam in camera_subset:
        # Standard 3DGS alpha-blending rasterization to obtain C [G]
        C = standard_rasterize(gaussians, cam)  # [G]
        C_gt = gt_images[cam.id]
        
        # Compute pixel-wise photometric loss
        L1 = sum((C[u][v] - C_gt[u][v])**2 for u in range(cam.height) for v in range(cam.width)) / (cam.height * cam.width)
        DSSIM = compute_dssim(C, C_gt)  # Standard SSIM variant [G]
        L = (1 - lambda_loss) * L1 + lambda_loss * DSSIM
        losses[cam.id] = L
        
        # Generate binary metric maps
        M_pos = [[1.0 if L[u][v] > tau_pos else 0.0 for v in range(cam.width)] for u in range(cam.height)]
        M_neg = [[1.0 if L[u][v] < tau_neg else 0.0 for v in range(cam.width)] for u in range(cam.height)]
        metric_maps_pos[cam.id] = M_pos
        metric_maps_neg[cam.id] = M_neg
        
    # Step 4: Multi-view Alpha-Weighted Error Accumulation
    S_pos = [0.0] * len(gaussians)
    S_neg = [0.0] * len(gaussians)
    
    for cam in camera_subset:
        cam_id = cam.id
        M_pos_map = metric_maps_pos[cam_id]
        M_neg_map = metric_maps_neg[cam_id]
        L_map = losses[cam_id]
        
        # Standard 3DGS splatting kernel to compute alpha_i per pixel [G]
        # alpha_i = o_i * exp(-0.5 * dx^T Sigma^-1 dx) [S1]
        alpha_map = compute_alpha_contributions(gaussians, cam)  # [G]
        
        for i in range(len(gaussians)):
            # Accumulate S_pos: sum alpha_i for pixels in Omega+
            S_pos[i] += sum(alpha_map[i][u][v] for u in range(cam.height) for v in range(cam.width) if M_pos_map[u][v] > 0.5)
            # Accumulate S_neg: sum L_uv * alpha_i for pixels in Omega-
            S_neg[i] += sum(L_map[u][v] * alpha_map[i][u][v] for u in range(cam.height) for v in range(cam.width) if M_neg_map[u][v] > 0.5)
            
    # Step 5: Compute Masks
    grad_threshold = 0.001 # Standard 3DGS gradient threshold [G]
    M_clone_base = [g.grad_norm > grad_threshold for g in gaussians]
    M_split_base = [g.grad_norm > grad_threshold for g in gaussians]
    
    Q_pos_threshold = statistics.quantiles(S_pos, n=100)[int(q_pos * 100)]
    Q_neg_threshold = statistics.quantiles(S_neg, n=100)[int(q_neg * 100)]
    
    M_clone = [M_clone_base[i] and S_pos[i] > Q_pos_threshold for i in range(len(gaussians))]
    M_split = [M_split_base[i] and S_pos[i] > Q_pos_threshold for i in range(len(gaussians))]
    M_prune = [(gaussians[i].opacity < o_min) and (S_neg[i] > Q_neg_threshold) for i in range(len(gaussians))]
    
    return {'clone': M_clone, 'split': M_split, 'prune': M_prune}

def solve_3x3_least_squares(cameras):
    A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = [0.0, 0.0, 0.0]
    for cam in cameras:
        v = cam.view_dir
        P = [[1 - v[0]**2, -v[0]*v[1], -v[0]*v[2]],
             [-v[0]*v[1], 1 - v[1]**2, -v[1]*v[2]],
             [-v[0]*v[2], -v[1]*v[2], 1 - v[2]**2]]
        for r in range(3):
            for c in range(3):
                A[r][c] += P[r][c]
            b[r] += sum(P[r][k] * cam.pos[k] for k in range(3))
    return solve_linear_system_3x3(A, b)

def solve_linear_system_3x3(A, b):
    # Standard Gaussian elimination for 3x3 [G]
    n = 3
    aug = [A[i] + [b[i]] for i in range(n)]
    for i in range(n):
        pivot = aug[i][i]
        for j in range(i+1, n):
            factor = aug[j][i] / pivot
            for k in range(i, n+1):
                aug[j][k] -= factor * aug[i][k]
    x = [0.0, 0.0, 0.0]
    for i in range(n-1, -1, -1):
        x[i] = (aug[i][n] - sum(aug[i][j]*x[j] for j in range(i+1, n))) / aug[i][i]
    return x

def standard_rasterize(gaussians, cam):
    # Standard 3DGS alpha-blending rasterization [G]
    return [[0.0 for _ in range(cam.width)] for _ in range(cam.height)]

def compute_dssim(C, C_gt):
    # Standard differentiable SSIM variant [G]
    return 0.0

def compute_alpha_contributions(gaussians, cam):
    # Returns 3D list [G][H][W] of alpha values via standard rasterization [G]
    return [[[0.0 for _ in range(cam.width)] for _ in range(cam.height)] for _ in range(len(gaussians))]
```

### Parameters
*   $\lambda$: Weight for DSSIM in the loss function. Not given in the sources.
*   $\tau^+$: Loss threshold for poor reconstruction. Value: 0.1 [S1].
*   $\tau^-$: Loss threshold for high-quality reconstruction. Value: 0.01 [S1].
*   $Q_\tau^+$: Quantile for importance score (densification). Value: 0.6 [S1]. Larger values hinder densification.
*   $Q_\tau^-$: Quantile for pruning score. Value: 0.1 [S1]. Smaller values result in more aggressive pruning.
*   $o_{min}$: Opacity threshold for pruning. Not given in the sources.
*   $N_{cam}$: Number of cameras sampled. Default: 6 [S1].
*   $K$: Computational budget for camera subset. Not given in the sources.

### Edge Cases and Pitfalls
*   **Overfitting**: Standard single-view gradient-based densification is prone to producing excessive Gaussians and overfitting to a certain view [S1]. This method mitigates that by requiring multi-view consistency [S1].
*   **Redundancy**: Relying solely on single-view positional gradients results in excessive and redundant Gaussian densification [S1].
*   **Performance**: Using single-view gradient-based densification substantially increases the number of Gaussians, memory usage, storage cost, and reduces FPS [S1].
*   **Pruning Aggressiveness**: A smaller $Q_\tau^-$ results in more aggressive pruning, which can harm rendering performance if set too low [S1].
*   **Densification Hindrance**: A larger $Q_\tau^+$ hinders densification, potentially leading to underfitting if set too high [S1].

## Operating characteristics
*   **Time Complexity**: The method adds overhead for rendering multiple views and accumulating alpha-weighted errors [S1][S2, unofficial]. The number of sampled cameras $N_{cam}$ (default 6) directly impacts rendering time per training step [S1]. Stratified sampling adds a small constant-time overhead for camera selection [S2, unofficial].
*   **Memory Complexity**: Requires storing metric maps and loss maps for the sampled cameras [S1]. The Gaussian count is significantly reduced compared to single-view methods, leading to lower memory usage for the scene representation [S1].
*   **Measured Performance**: On RTX 4090 GPU, Flux-GS (using this method) achieves competitive visual quality with significantly reduced parameter counts and storage costs compared to standard 3DGS [S1]. It offers robust and scalable solutions for real-time mobile rendering [S1][S2, unofficial].
*   **Scaling**: Increasing the number of sampled views from 2 to 6 yields a significant PSNR improvement and drops the total Gaussian count significantly, indicating better localization and avoidance of overfitting [S1].
*   **Strengths**: Reduces total Gaussian count, prevents overfitting, ensures multi-view consistency, and improves rendering efficiency (FPS) by reducing primitive count [S1].
*   **Limitations**: Requires rendering multiple views per step, increasing training time per iteration compared to single-view methods [S1]. However, the reduced Gaussian count can lead to faster overall training convergence and inference [S1].
*   **When to use**: When multi-view consistency is critical, when single-view methods produce excessive redundant Gaussians, or when targeting mobile/real-time rendering with limited memory/bandwidth [S1][S2, unofficial].

## Background
*   **Origin**: Proposed in the context of Flux-GS [S1] and Mobile-4DGS [S2, unofficial] to address the inefficiencies of standard 3DGS densification.
*   **History**: Standard 3DGS [31] uses single-view positional gradients for densification, which lacks multi-view structure consistency [S1][S2, unofficial]. This method was developed to constrain Gaussian count based on multi-view evaluation [S1].
*   **Usage**: Used in Flux-GS for mobile real-time rendering [S1] and Mobile-4DGS for unified static-dynamic real-time mobile Gaussian Splatting [S2, unofficial].

## Sources
[S1] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S2] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
