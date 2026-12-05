# Multi-view Consistency and Scoring

Also called: Multi-view consistency guidance, Multi-view error accumulation

## Overview
Multi-view Consistency and Scoring is a family of densification strategies for 3D Gaussian Splatting that replaces or augments single-view gradient-based criteria with multi-view consistency metrics to mitigate excessive Gaussian production and overfitting. It constrains the Gaussian count by aggregating photometric errors or alpha contributions across multiple sampled viewpoints, ensuring that densification targets regions with high reconstruction error across views and pruning removes primitives that are consistently well-reconstructed. This approach addresses the limitations of standard single-view gradient-based densification, which lacks holistic scene understanding and leads to inflated point counts, high memory usage, and reduced rendering FPS. Builds on [Densification Strategy](6234-densification-strategy.md).

## Shared principles
The core mechanism involves periodic evaluation of Gaussian primitives based on accumulated multi-view metrics to trigger structural modifications. Unlike gradient-based methods that rely on backpropagation through a single view, these methods explicitly render the scene from multiple viewpoints to compute consistency metrics.

1.  **Multi-view Sampling:** A subset of cameras $\mathcal{C}$ is selected from the available training set to ensure geometric coverage. This often involves stratified sampling based on camera positions relative to a scene center to avoid view redundancy [G].
2.  **Photometric Error Computation:** For each sampled view, the rendered image is compared against the ground truth using a photometric loss function, typically a combination of L1 loss and DSSIM [G].
3.  **Metric Map Generation:** Binary metric maps are generated from the loss values. Pixels with loss above a high threshold $\tau^+$ are flagged as "poor reconstruction" ($M^+$), and pixels with loss below a low threshold $\tau^-$ are flagged as "good reconstruction" ($M^-$) [G].
4.  **Score Accumulation:** The 2D image-space errors are mapped back to 3D Gaussian primitives. For each Gaussian $i$, its contribution to the flagged pixels is accumulated across all sampled views to compute an importance score $S_i^+$ (for densification) and a pruning score $S_i^-$ [G].
5.  **Quantile-based Filtering:** The accumulated scores are compared against quantile thresholds ($Q_\tau^+$ for densification, $Q_\tau^-$ for pruning) to determine final masks. A Gaussian is densified if it meets the base gradient criteria AND has a high importance score ($S^+ > Q_\tau^+$). A Gaussian is pruned if it has low opacity AND a high pruning score ($S^- > Q_\tau^-$) [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_view_scores(Gaussians, Cameras, GT_Images, params):
    """
    Computes multi-view consistency scores for densification and pruning.
    Gaussians: List of dicts with 'mu', 'cov', 'o', 'grad_mu'.
    Cameras: List of dicts with 't', 'v', 'image'.
    GT_Images: List of ground truth images corresponding to Cameras.
    params: dict with 'tau_plus', 'tau_minus', 'Q_tau_plus', 'Q_tau_minus', 'o_min', 'N_cam'.
    """
    import numpy as np

    # 1. Stratified Camera Sampling
    Ps = []
    ts = []
    for cam in Cameras:
        v = cam['v'] / np.linalg.norm(cam['v'])
        P = np.eye(3) - np.outer(v, v)
        Ps.append(P)
        ts.append(cam['t'])
    A = np.sum(Ps, axis=0)
    b = np.sum(np.array(Ps) @ np.array(ts)[:, :, np.newaxis], axis=0).flatten()
    x_star = np.linalg.solve(A, b)

    cam_data = []
    for i, cam in enumerate(Cameras):
        r = cam['t'] - x_star
        rho = np.linalg.norm(r)
        theta = np.arctan2(r[1], r[0])
        phi = np.arcsin(r[2] / rho) if rho > 1e-6 else 0.0
        cam_data.append({'idx': i, 'theta': theta, 'phi': phi})

    M_theta, M_phi = 8, 8
    bins = {}
    for cd in cam_data:
        bin_t = int((cd['theta'] + np.pi) / (2 * np.pi) * M_theta) % M_theta
        bin_p = int((cd['phi'] + np.pi/2) / np.pi * M_phi) % M_phi
        bins.setdefault((bin_t, bin_p), []).append(cd['idx'])

    sampled_indices = [indices[0] for indices in bins.values()]
    np.random.shuffle(sampled_indices)
    sampled_indices = sampled_indices[:params['N_cam']]
    sampled_cameras = [Cameras[i] for i in sampled_indices]

    # 2. Render and Compute Loss
    N = len(Gaussians)
    S_plus = np.zeros(N)
    S_minus = np.zeros(N)

    for cam in sampled_cameras:
        # Render scene and get alpha maps (N, H, W)
        # Note: Rendering and alpha extraction are handled by the standard rasterizer pipeline
        C_render, alpha_maps = render_scene(cam, Gaussians)
        loss = compute_loss(C_render, cam['image'], params.get('lambda_loss', 0.2))

        # Generate metric maps
        M_plus = (loss > params['tau_plus'])
        M_minus = (loss < params['tau_minus'])

        # Accumulate scores
        S_plus += np.sum(alpha_maps * M_plus[np.newaxis, :, :], axis=(1, 2))
        S_minus += np.sum(alpha_maps * loss[np.newaxis, :, :] * M_minus[np.newaxis, :, :], axis=(1, 2))

    # 3. Quantile-based Filtering
    Q_plus_val = np.quantile(S_plus, params['Q_tau_plus'])
    Q_minus_val = np.quantile(S_minus, params['Q_tau_minus'])

    grad_threshold = params.get('grad_threshold', 0.0001)
    base_clone_mask = np.linalg.norm([g['grad_mu'] for g in Gaussians], axis=1) > grad_threshold
    base_split_mask = base_clone_mask

    clone_mask = base_clone_mask & (S_plus > Q_plus_val)
    split_mask = base_split_mask & (S_plus > Q_plus_val)
    prune_mask = (np.array([g['o'] for g in Gaussians]) < params['o_min']) & (S_minus > Q_minus_val)

    return clone_mask, split_mask, prune_mask

def compute_loss(C_render, C_gt, lambda_loss):
    l1 = np.mean(np.abs(C_render - C_gt), axis=2)
    # DSSIM calculation is standard; not detailed in sources
    dssim = np.zeros_like(l1) 
    return (1 - lambda_loss) * l1 + lambda_loss * dssim

def render_scene(cam, Gaussians):
    # Standard differentiable rasterization returns rendered image and per-Gaussian alpha contributions
    # Implementation details are in the parent rendering pipeline
    pass
```

## Subtopics

### [Multi-view Alpha-based Densification and Pruning](15406-multi-view-alpha-based-densification-and-pruning.md)
This method replaces single-view gradient-based criteria with multi-view consistency metrics by accumulating alpha-weighted errors across multiple viewpoints. It differs from other variants by explicitly using alpha contributions to weight the error accumulation and applying quantile-based filters to the standard 3DGS densification and pruning masks. It is chosen when the goal is to reduce the total number of Gaussians while maintaining high rendering quality by preventing overfitting to specific views. See [Multi-view Alpha-based Densification and Pruning](15406-multi-view-alpha-based-densification-and-pruning.md).

### [Multi-View Consistency Scoring for Densification](15464-multi-view-consistency-scoring-for-densification.md)
This method computes per-Gaussian importance and pruning scores by aggregating multi-view photometric errors, guiding the densification and pruning phases of 3D Gaussian Splatting optimization. It differs from alpha-weighted methods by relying on explicit rendering and loss comparison across multiple camera views, ensuring that structural modifications target regions with consistent reconstruction errors. It builds on [Multi-view Consistency and Scoring](15793-multi-view-consistency-and-scoring.md). See [Multi-View Consistency Scoring for Densification](15464-multi-view-consistency-scoring-for-densification.md).

### Multi-view augmented densification
- **Definition:** A densification module that adjusts the densification threshold based on multi-view discrepancies to help 3D Gaussians fit each view better and capture finer scene details [S1].
- **Step:** When the measured discrepancies between views become large, increase the densification effect by adding half of the original densification threshold ($\beta/2$) to the active threshold [S1]. The adjusted threshold is $\hat{\beta} = \beta - \frac{\beta}{2} H(\frac{r}{\tau} - 1)$, where $H(\cdot)$ is the Heaviside function, returning 1 if the input is $\ge 0$ [S1].
- **Parameter:** $\tau$ (tau): A predefined hyperparameter that adjusts the extent of the discrepancy measured between each camera view [S1]. $\beta$ (beta): The original baseline threshold used for standard Gaussian densification [S1].
- **Pitfall:** The method relies on a Heaviside step function to gate the discrepancy calculation, returning 1 if the input is $\ge 0$, which prevents negative discrepancy values from triggering densification [S1].

## Background
Multi-view consistency strategies emerged to address overfitting and excessive Gaussian proliferation inherent in single-view gradient-based densification [G]. Standard 3D Gaussian Splatting [16882-3d-gaussian-splatting-optimization-heuristics.md] relies on positional gradients from a single view, which can lead to redundant primitives in regions well-reconstructed from other angles but noisy in the current view [G]. The MVGS method introduced a multi-view augmented densification module that adjusts thresholds based on multi-view discrepancies [S1]. This family of methods is used in novel view synthesis tasks where high fidelity and efficient memory usage are critical [G].

## Sources
[S1] MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis, https://doi.org/10.48550/arXiv.2410.02103, fetched 2026-11-03
