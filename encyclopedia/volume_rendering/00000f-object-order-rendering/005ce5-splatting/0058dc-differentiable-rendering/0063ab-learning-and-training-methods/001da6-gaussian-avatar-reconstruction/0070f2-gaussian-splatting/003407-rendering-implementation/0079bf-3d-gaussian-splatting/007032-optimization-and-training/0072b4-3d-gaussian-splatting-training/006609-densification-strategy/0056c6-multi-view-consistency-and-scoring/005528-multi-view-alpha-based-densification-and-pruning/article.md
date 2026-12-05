# Multi-view Alpha-based Densification and Pruning

Also called: Multi-view Alphabased Densification and Pruning strategy, Multi-view Consistency-Guided Densification, Stratified Camera Sampling, Stratified Multi-view Alpha-Error Accumulation

## Overview
Multi-view Alpha-based Densification and Pruning is a training strategy for 3D Gaussian Splatting that replaces single-view gradient-based criteria with multi-view consistency metrics to prevent overfitting and excessive Gaussian production [S1][S2, unofficial]. Unlike standard 3DGS which densifies based on positional gradients from a single view, this method accumulates alpha-weighted photometric errors across multiple sampled viewpoints to identify regions requiring densification or pruning, ensuring a more compact and geometrically consistent representation [S1][S2, unofficial].

## How it works
The method operates periodically during training to modify the set of Gaussian primitives $\mathcal{G}$. It consists of four phases: Stratified Camera Sampling, Photometric Error Computation, Alpha-Weighted Error Accumulation, and Quantile-based Filtering.

### Inputs and Outputs
*   **Inputs:**
    *   Current set of $N$ 3D Gaussians $\mathcal{G} = \{g_1, \dots, g_N\}$. Each Gaussian $i$ has position $\mu_i$, covariance $\Sigma_i$, opacity $o_i$, and spherical harmonic coefficients.
    *   Training camera set $\mathcal{C}_{all}$ with centers $t_c$ and viewing directions $v_c$.
    *   Ground truth images $C_{gt}^c$ for sampled cameras.
    *   Hyperparameters: $\lambda$ (loss weight), $\tau^+$ (high error threshold), $\tau^-$ (low error threshold), $Q_\tau^+$ (densification quantile), $Q_\tau^-$ (pruning quantile), $o_{min}$ (opacity threshold), $N_{cam}$ (number of cameras to sample).
*   **Outputs:**
    *   Updated set of Gaussians $\mathcal{G}'$ with clones, splits, and pruned primitives removed.

### Data Structures
*   **Gaussian Attributes:**
    *   $\mu_i \in \mathbb{R}^3$: Position.
    *   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (often parameterized by scale $s_i \in \mathbb{R}^3$ and rotation $q_i \in \mathbb{R}^4$).
    *   $o_i \in [0, 1]$: Opacity.
*   **Metric Maps:**
    *   $M^+ \in \{0, 1\}^{H \times W}$: Binary map for poor reconstruction.
    *   $M^- \in \{0, 1\}^{H \times W}$: Binary map for good reconstruction.
*   **Scores:**
    *   $S^+ \in \mathbb{R}^N$: Importance scores for densification.
    *   $S^- \in \mathbb{R}^N$: Pruning scores.

### Step-by-Step Procedure

1.  **Estimate Scene Center:**
    Compute the scene center $x^*$ by solving the linear least-squares system:
    $$ \sum_{i=1}^{N_{cam}} P_i x^* = \sum_{i=1}^{N_{cam}} P_i t_i $$
    where $P_i = I - v_i v_i^T$ is the projection matrix onto the subspace orthogonal to the $i$-th ray, and $t_i$ is the camera center [S2, unofficial].

2.  **Stratified Camera Sampling:**
    *   Transform camera positions $r_i = t_i - x^*$ into spherical coordinates $(\theta_i, \phi_i, \rho_i)$:
        $$ \theta_i = \text{arctan2}(r_{i,y}, r_{i,x}), \quad \phi_i = \arcsin\left(\frac{r_{i,z}}{\|r_i\|}\right), \quad \rho_i = \|r_i\| $$
    *   Discretize the angular space into $M_\theta$ azimuth bins and $M_\phi$ elevation bins.
    *   Group cameras by bin indices. Uniformly sample one representative camera from each non-empty bin.
    *   Shuffle the selected candidates and truncate to a computational budget $K$ (or fixed $N_{cam}$) to form the final camera subset $\mathcal{C}$ [S2, unofficial]. Default $N_{cam}$ is 6 [S1].

3.  **Render and Compute Photometric Loss:**
    For each camera $c \in \mathcal{C}$:
    *   Render the image $C^c$ using the current Gaussians.
    *   Compute pixel-wise photometric loss $\mathcal{L}^c$:
        $$ \mathcal{L}^c = (1 - \lambda) \mathcal{L}_1(C^c, C_{gt}^c) + \lambda \mathcal{L}_{DSSIM}(C^c, C_{gt}^c) $$
        where $\mathcal{L}_1$ is the L1 loss and $\mathcal{L}_{DSSIM}$ is the DSSIM loss [S1][S2, unofficial].

4.  **Generate Metric Maps:**
    For each camera $c \in \mathcal{C}$, create binary maps $M^{c,+}$ and $M^{c,-}$ of size $H \times W$:
    $$ M_{u,v}^{c,+} = \mathbb{I}(\mathcal{L}_{u,v}^c > \tau^+) $$
    $$ M_{u,v}^{c,-} = \mathbb{I}(\mathcal{L}_{u,v}^c < \tau^-) $$
    where $\mathbb{I}(\cdot)$ is the indicator function. $\Omega^+$ denotes the set of pixels $(u,v)$ where $M_{u,v}^{c,+}=1$, and $\Omega^-$ denotes pixels where $M_{u,v}^{c,-}=1$ [S1][S2, unofficial].

5.  **Alpha-Weighted Error Accumulation:**
    For each Gaussian $i$, compute its alpha contribution $\alpha_i$ to each pixel. The alpha value is defined as:
    $$ \alpha_i = o_i \exp\left(-\frac{1}{2} \Delta x_i^T \Sigma_i^{-1} \Delta x_i\right) $$
    where $\Delta x_i$ is the 2D offset from the Gaussian center to the pixel center in the camera frame [S1][S2, unofficial]. Note: Some sources define the exponent as $-2 \Delta x_i^T \Sigma_i^{-1} \Delta x_i$ [S2, unofficial]. We follow the standard Gaussian definition $-\frac{1}{2}$ [S1].

    Compute the importance score $S_i^+$ and pruning score $S_i^-$ by summing contributions across all sampled views:
    $$ S_i^+ = \sum_{c \in \mathcal{C}} \sum_{(u,v) \in \Omega^+} \alpha_i \cdot M_{u,v}^{c,+} $$
    $$ S_i^- = \sum_{c \in \mathcal{C}} \sum_{(u,v) \in \Omega^-} \mathcal{L}_{u,v}^c \cdot \alpha_i \cdot M_{u,v}^{c,-} $$
    Here, $\Omega$ refers to the flagged pixels in the respective metric map for view $c$ [S1][S2, unofficial].

6.  **Quantile-based Filtering and Modification:**
    *   **Densification:** Compute the base clone/split mask $\mathcal{M}_{clone}^{base}$ and $\mathcal{M}_{split}^{base}$ using standard positional gradient thresholds $\|\nabla_{\mu_i} \mathcal{L}\|_2 > \tau$ [S1][S2, unofficial]. The final masks are:
        $$ \mathcal{M}_{clone} = \mathcal{M}_{clone}^{base} \land (S^+ > Q_\tau^+(S^+)) $$
        $$ \mathcal{M}_{split} = \mathcal{M}_{split}^{base} \land (S^+ > Q_\tau^+(S^+)) $$
        where $Q_\tau^+(S^+)$ is the quantile threshold of the importance score distribution [S1][S2, unofficial].
    *   **Pruning:** The final pruning mask is:
        $$ \mathcal{M}_{prune} = (o_i < o_{min}) \land (S^- > Q_\tau^-(S^-)) $$
        where $Q_\tau^-(S^-)$ is the quantile threshold of the pruning score distribution [S2, unofficial].
    *   Apply cloning, splitting, and pruning operations based on these masks [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_view_alpha_densification_pruning(Gaussians, Cameras, GT_Images, params):
    """
    Gaussians: List of Gaussian objects with attributes:
        - mu: (3,) position
        - cov: (3,3) covariance matrix
        - o: float opacity
        - grad_mu: (3,) positional gradient (for base mask)
    Cameras: List of camera objects with attributes:
        - t: (3,) center
        - v: (3,) viewing direction
        - image: (H, W, 3) ground truth image
    params: dict containing:
        - lambda_loss: float, weight for DSSIM
        - tau_plus: float, high error threshold
        - tau_minus: float, low error threshold
        - Q_tau_plus: float, quantile for densification
        - Q_tau_minus: float, quantile for pruning
        - o_min: float, opacity threshold for pruning
        - N_cam: int, number of cameras to sample
    """
    
    # 1. Estimate Scene Center
    # Solve sum(P_i * x*) = sum(P_i * t_i)
    # P_i = I - v_i * v_i^T
    # Using numpy for linear algebra
    Ps = []
    ts = []
    for cam in Cameras:
        v = cam.v / np.linalg.norm(cam.v)
        P = np.eye(3) - np.outer(v, v)
        Ps.append(P)
        ts.append(cam.t)
    
    Ps_arr = np.array(Ps)
    ts_arr = np.array(ts)
    
    # A = sum(P_i), b = sum(P_i * t_i)
    A = np.sum(Ps_arr, axis=0)
    b = np.sum(Ps_arr @ ts_arr[:, :, np.newaxis], axis=0).flatten()
    
    x_star = np.linalg.solve(A, b)
    
    # 2. Stratified Camera Sampling
    # Transform to spherical coordinates relative to x_star
    cam_data = []
    for i, cam in enumerate(Cameras):
        r = cam.t - x_star
        rho = np.linalg.norm(r)
        theta = np.arctan2(r[1], r[0])
        phi = np.arcsin(r[2] / rho) if rho > 1e-6 else 0.0
        cam_data.append({'idx': i, 'theta': theta, 'phi': phi, 'rho': rho})
    
    # Discretize into bins (e.g., 8x8)
    M_theta, M_phi = 8, 8
    bins = {}
    for cd in cam_data:
        # Map theta [-pi, pi] to [0, M_theta)
        bin_t = int((cd['theta'] + np.pi) / (2 * np.pi) * M_theta) % M_theta
        # Map phi [-pi/2, pi/2] to [0, M_phi)
        bin_p = int((cd['phi'] + np.pi/2) / np.pi * M_phi) % M_phi
        key = (bin_t, bin_p)
        if key not in bins:
            bins[key] = []
        bins[key].append(cd['idx'])
    
    # Sample one from each non-empty bin
    sampled_indices = []
    for key, indices in bins.items():
        sampled_indices.append(indices[0])
    
    # Shuffle and truncate to N_cam
    np.random.shuffle(sampled_indices)
    sampled_indices = sampled_indices[:params['N_cam']]
    sampled_cameras = [Cameras[i] for i in sampled_indices]
    
    # 3. Render and Compute Loss
    # Render images for sampled cameras
    # Assume render function returns rendered image C and alpha contributions per Gaussian
    # For simplicity, we assume a function get_render_data(cam, Gaussians)
    # Returns: rendered_image, alpha_maps (N, H, W)
    
    metric_maps_plus = [] # List of (H, W) bool arrays
    metric_maps_minus = []
    losses = [] # List of (H, W) float arrays
    
    for cam in sampled_cameras:
        C_render, alpha_maps = render_scene(cam, Gaussians)
        loss = compute_loss(C_render, cam.image, params['lambda_loss'])
        
        # Generate metric maps
        M_plus = (loss > params['tau_plus'])
        M_minus = (loss < params['tau_minus'])
        
        metric_maps_plus.append(M_plus)
        metric_maps_minus.append(M_minus)
        losses.append(loss)
    
    # 4. Alpha-Weighted Error Accumulation
    N = len(Gaussians)
    S_plus = np.zeros(N)
    S_minus = np.zeros(N)
    
    for c_idx, cam in enumerate(sampled_cameras):
        M_plus = metric_maps_plus[c_idx]
        M_minus = metric_maps_minus[c_idx]
        loss_map = losses[c_idx]
        
        # Get alpha maps for this view
        # alpha_maps shape: (N, H, W)
        alpha_maps = get_alpha_maps(cam, Gaussians) 
        
        # Sum over flagged pixels
        # S_i^+ = sum_c sum_{(u,v) in Omega+} alpha_i * M_{uv}^+
        # S_i^- = sum_c sum_{(u,v) in Omega-} L_{uv} * alpha_i * M_{uv}^-
        
        # Vectorized operation
        # alpha_maps: (N, H, W)
        # M_plus: (H, W)
        
        # Contribution to S_plus
        # Mask alpha_maps where M_plus is True
        # Sum over H, W
        S_plus += np.sum(alpha_maps * M_plus[np.newaxis, :, :], axis=(1, 2))
        
        # Contribution to S_minus
        # Weight by loss
        S_minus += np.sum(alpha_maps * loss_map[np.newaxis, :, :] * M_minus[np.newaxis, :, :], axis=(1, 2))
        
    # 5. Quantile-based Filtering
    # Compute quantiles
    Q_plus_val = np.quantile(S_plus, params['Q_tau_plus'])
    Q_minus_val = np.quantile(S_minus, params['Q_tau_minus'])
    
    # Base masks from gradients
    # Assume Gaussians have grad_mu computed from previous step
    grad_threshold = params.get('grad_threshold', 0.0001) # Not given in sources, assume standard 3DGS value
    base_clone_mask = np.linalg.norm([g.grad_mu for g in Gaussians], axis=1) > grad_threshold
    base_split_mask = base_clone_mask # Often same base criteria
    
    # Final masks
    clone_mask = base_clone_mask & (S_plus > Q_plus_val)
    split_mask = base_split_mask & (S_plus > Q_plus_val)
    prune_mask = (np.array([g.o for g in Gaussians]) < params['o_min']) & (S_minus > Q_minus_val)
    
    # 6. Apply Modifications
    # Clone Gaussians in clone_mask
    # Split Gaussians in split_mask
    # Remove Gaussians in prune_mask
    Gaussians = apply_modifications(Gaussians, clone_mask, split_mask, prune_mask)
    
    return Gaussians

def compute_loss(C_render, C_gt, lambda_loss):
    l1 = np.mean(np.abs(C_render - C_gt), axis=2) # Per-pixel L1
    # DSSIM is complex, assume a function
    dssim = compute_dssim(C_render, C_gt)
    return (1 - lambda_loss) * l1 + lambda_loss * dssim

def get_alpha_maps(cam, Gaussians):
    # Returns (N, H, W) array of alpha contributions
    # This requires projecting each Gaussian to 2D and computing the Gaussian PDF at each pixel
    # Simplified for pseudocode
    N = len(Gaussians)
    H, W = cam.image.shape[:2]
    alpha_maps = np.zeros((N, H, W))
    
    for i, g in enumerate(Gaussians):
        # Project center
        # Compute 2D covariance
        # For each pixel, compute alpha
        # This is computationally expensive, usually done in CUDA
        pass 
    return alpha_maps
```

### Parameters
*   $\lambda$: Weight for DSSIM loss. Not given in sources.
*   $\tau^+$: High error threshold. Value: 0.1 [S1].
*   $\tau^-$: Low error threshold. Value: 0.01 [S1].
*   $Q_\tau^+$: Quantile for densification importance. Value: 0.6 [S1]. Larger values hinder densification.
*   $Q_\tau^-$: Quantile for pruning. Value: 0.1 [S1]. Smaller values result in more aggressive pruning.
*   $o_{min}$: Opacity threshold for pruning. Not given in sources.
*   $N_{cam}$: Number of cameras to sample. Default: 6 [S1].

### Edge Cases and Pitfalls
*   **Overfitting:** Standard single-view gradient-based densification is prone to producing excessive Gaussians and overfitting to a certain view [S1].
*   **Redundancy:** Relying solely on single-view positional gradients results in excessive and redundant Gaussian densification [S1].
*   **Performance:** Using single-view gradient-based densification substantially increases the number of Gaussians, memory usage, storage cost, and reduces FPS [S1].
*   **Precision:** The definition of $\alpha_i$ varies slightly between sources. [S1] uses $\exp(-\frac{1}{2} \Delta x_i^T \Sigma_i^{-1} \Delta x_i)$ while [S2, unofficial] uses $\exp(-2 \Delta x_i^T \Sigma_i^{-1} \Delta x_i)$. The standard Gaussian definition is $-\frac{1}{2}$ [S1].
*   **Scene Center:** If the scene center estimation fails (e.g., degenerate camera configuration), stratified sampling may be biased.

## Operating characteristics
*   **Time Complexity:** The method adds overhead for rendering multiple views and accumulating scores. Rendering $N_{cam}$ views adds a factor of $N_{cam}$ to the per-step cost. Score accumulation is $O(N \cdot H \cdot W \cdot N_{cam})$ if done naively, but can be optimized with CUDA kernels [S1][S2, unofficial].
*   **Memory Complexity:** Requires storing metric maps and scores for all Gaussians. $O(N)$ for scores.
*   **Measured Performance:** On RTX 4090, Flux-GS with this strategy achieves competitive PSNR with significantly reduced Gaussian count compared to single-view methods [S1]. Increasing camera count from 2 to 6 yields significant PSNR improvement and reduces Gaussian count [S1].
*   **Strengths:** Reduces total Gaussian count significantly, improves multi-view consistency, avoids overfitting, and reduces memory/storage cost [S1].
*   **Limitations:** Requires rendering multiple views, which increases training time per step. Sensitive to hyperparameters $\tau^+$, $\tau^-$, $Q_\tau^+$, $Q_\tau^-$ [S1].
*   **When to Use:** When multi-view consistency is critical, or when single-view densification leads to excessive primitives and overfitting [S1][S2, unofficial].
*   **When Not to Use:** When computational resources are extremely limited and training time is the primary constraint, or when the scene is static and single-view gradients are sufficient (though multi-view is generally safer) [S1].

## Background
*   **Origin:** Proposed in Flux-GS [S1] and Mobile-4DGS [S2, unofficial] to address the inefficiency of standard 3DGS densification.
*   **History:** Standard 3DGS [31] uses single-view gradients. Flux-GS and Mobile-4DGS introduced multi-view alpha-based criteria to constrain Gaussian count and ensure consistency [S1][S2, unofficial].
*   **Usage:** Used in mobile real-time rendering applications where compact representation is essential [S1][S2, unofficial].

## Sources
[S1] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S2] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
