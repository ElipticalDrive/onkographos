# DeltaSplat

Also called: DeltaSplat refinement module, Iterative Gaussian Refinement, Feed-forward iterative refinement, Iterative Gaussian Head, Iterative residual Gaussian head

## Overview
DeltaSplat is a feed-forward refinement module that applies $K$ forward-only update steps to an initial 3D Gaussian Splatting (3DGS) representation to reduce rendering-observation discrepancies without test-time gradient backpropagation [S2, unofficial]. It addresses the quality gaps caused by single-pass prediction and camera estimation errors in pose-free feed-forward 3DGS by iteratively rendering current Gaussians at input context views and predicting per-Gaussian updates from rendering residuals, conditioned on Plücker rays and rendered depth [S2, unofficial]. Unlike optimization-based methods that use long-time gradient descent or one-shot feed-forward models that lack evidence absorption, DeltaSplat combines feed-forward efficiency with scene-adaptive refinement [S1, unofficial][S2, unofficial].

## How it works
**Inputs and outputs:**
*   **Inputs:** Context images $\{I_i\}_{i \in C}$, initial Gaussian set $\mathcal{G}^{(0)}$ (predicted by a backbone $f_\theta$), and predicted camera poses $\{p_i\}_{i \in C}$ [S2, unofficial].
*   **Outputs:** Refined Gaussian set $\mathcal{G}^{(K)}$ [S2, unofficial].

**Data structures:**
The Gaussian set $\mathcal{G}$ consists of $G$ primitives [S2, unofficial]. Each Gaussian $g$ is defined by:
*   $\mu_g \in \mathbb{R}^3$: Spatial mean (position).
*   $\alpha_g \in (0, 1)$: Opacity.
*   $q_g \in S^3$: Rotation (quaternion).
*   $s_g \in \mathbb{R}^3_+$: Scale.
*   $c^{(0)}_g$: Degree-0 spherical harmonic coefficient for view-independent color.

The total number of Gaussians is $G = N_{ctx}HW$, where $N_{ctx}$ is the number of context views, and $H, W$ are image height and width [S2, unofficial].

The refinement module predicts updates $\Delta^{(k)}_g \in \mathbb{R}^7$ per Gaussian, consisting of:
*   $\Delta \mu_g \in \mathbb{R}^3$: Position shift.
*   $\Delta \alpha_g \in \mathbb{R}$: Opacity adjustment.
*   $\Delta c^{(0)}_g \in \mathbb{R}^3$: Color correction.

Scales $s_g$ and rotations $q_g$ remain fixed during refinement to preserve the local structure established by the backbone [S2, unofficial].

**Numbered steps:**

1.  **Initialization:** The backbone network $f_\theta$ predicts initial Gaussians $G_{ff}$ and camera parameters $\{p_i\}_{i \in C}$ from context images $\{I_i\}_{i \in C}$ in a single forward pass:
    $$ G_{ff}, \{p_i\}_{i \in C} = f_\theta(\{I_i\}_{i \in C}) $$
    Initialize the Gaussian set for the 0-th refinement step as $\mathcal{G}^{(0)} = G_{ff}$ [S1, unofficial][S2, unofficial].

2.  **Iterative Refinement Loop:** For each iteration $k \in \{0, \dots, K-1\}$:
    a. **Rendering:** Render the current Gaussian set $\mathcal{G}^{(k)}$ at the predicted context camera poses $p_i$ to produce rendered images $\hat{I}^{(k)}_i$ and rendered depths $d^{(k)}_i$ for all context views $i \in C$:
       $$ \hat{I}^{(k)}_i = \mathcal{R}(\mathcal{G}^{(k)}; p_i) $$
       where $\mathcal{R}$ is a differentiable rasterizer [S2, unofficial].

    b. **Residual Computation:** Compute the 2D rendering residual $r^{(k)}_i$ between the input context images $I_i$ and the rendered images $\hat{I}^{(k)}_i$:
       $$ r^{(k)}_i = I_i - \hat{I}^{(k)}_i $$
       [S2, unofficial].

    c. **Geometric Conditioning:** Encode the rendering residual $r^{(k)}_i$ jointly with per-pixel Plücker rays $\ell_i$ and rendered depth $d^{(k)}_i$ using a dual-branch convolutional mixer to produce fused features [S2, unofficial]. The Plücker rays and depth provide a soft geometric prior to disambiguate the 2D residual into 3D corrections [S2, unofficial].

    d. **Update Prediction:** Decode the fused features using per-attribute heads (MLPs) to predict updates $\Delta \mu$, $\Delta c$, and $\Delta \alpha$ for position, color, and opacity respectively [S2, unofficial]. The update is conditioned on the residuals, renderings, depth, Plücker rays, and current Gaussian state:
       $$ \Delta^{(k)} = h_\phi(r^{(k)}_i, \hat{I}^{(k)}_i, d^{(k)}_i, \ell_i)_{i \in C}, \mathcal{G}^{(k)} $$
       where $h_\phi$ is the refinement module [S2, unofficial].

    e. **Gaussian Update:** Apply the predicted updates to the current Gaussians:
       $$ \mathcal{G}^{(k+1)} = \mathcal{G}^{(k)} \oplus \Delta^{(k)} $$
       where $\oplus$ adds each predicted increment to its respective attribute ($\mu_{new} = \mu_{old} + \Delta \mu$, etc.) [S2, unofficial].

3.  **Final Output:** Repeat the process $K$ times to yield the refined set $\mathcal{G}^{(K)}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import copy

def deltasplat_refine(context_images, backbone, refinement_module, K=3, H=512, W=512):
    """
    Refines 3D Gaussians using DeltaSplat.
    
    Args:
        context_images: List of context images {I_i} for i in C.
        backbone: Feed-forward network f_theta predicting initial Gaussians and poses.
        refinement_module: Network h_phi for predicting updates.
        K: Number of refinement iterations.
        H, W: Image height and width.
        
    Returns:
        Refined Gaussian set G^(K).
    """
    # Step 1: Initialization
    G_ff, poses = backbone(context_images)
    G_current = copy.deepcopy(G_ff)
    
    # Precompute Plücker rays for context cameras [G]
    plucker_rays = compute_plucker_rays(poses, H, W)
    
    for k in range(K):
        # Step 2a: Rendering
        rendered_images = []
        rendered_depths = []
        for i, pose in enumerate(poses):
            img, depth = rasterize(G_current, pose, H, W)
            rendered_images.append(img)
            rendered_depths.append(depth)
            
        # Step 2b: Residual Computation
        residuals = []
        for i in range(len(context_images)):
            residual = context_images[i] - rendered_images[i]
            residuals.append(residual)
            
        # Step 2c & 2d: Geometric Conditioning and Update Prediction
        updates = refinement_module(
            residuals=residuals,
            rendered_images=rendered_images,
            rendered_depths=rendered_depths,
            plucker_rays=plucker_rays,
            current_gaussians=G_current
        )
        
        # Step 2e: Gaussian Update
        G_current = apply_updates(G_current, updates)
        
    return G_current

def apply_updates(G, updates):
    """
    Applies predicted updates to Gaussians.
    
    Args:
        G: Current Gaussian set.
        updates: Predicted updates (delta_mu, delta_alpha, delta_c).
        
    Returns:
        Updated Gaussian set.
    """
    G_new = copy.deepcopy(G)
    for i in range(len(G)):
        G_new.mu[i] = G.mu[i] + updates.delta_mu[i]
        G_new.alpha[i] = G.alpha[i] + updates.delta_alpha[i]
        G_new.c0[i] = G.c0[i] + updates.delta_c[i]
        # Scales and rotations remain unchanged [S2, unofficial]
    return G_new
```
*Note: `rasterize` and `compute_plucker_rays` use standard 3DGS rasterization and ray computation logic [G].*

**Parameters:**
*   $K$: Number of refinement iterations. Typical value: $K=3$. The model is trained with $K=3$ [S1, unofficial][S2, unofficial].
*   The refinement module weights are shared across all $K$ iterations [S2, unofficial].
*   Additional parameter overhead: ~2.2% of the backbone parameters [S2, unofficial].

**Edge cases and pitfalls:**
*   **Geometric Ambiguity:** A 2D residual alone underdetermines the 3D correction because displacing a Gaussian along its viewing ray yields an identical 2D projection. Without geometric conditioning (Plücker rays and depth), positional updates become substantially larger and more dispersed, degrading quality [S2, unofficial].
*   **Fixed Scales/Rotations:** Scales $s_g$ and rotations $q_g$ are fixed during refinement. This preserves the local structure from the backbone but limits the refinement's ability to correct shape errors [S2, unofficial].
*   **Iteration Count:** Iterating beyond $K=3$ degrades quality gradually without destabilizing predictions, yielding no further gains. $K=3$ offers the best quality-cost trade-off [S2, unofficial].
*   **Pixel-aligned Gaussians:** Previous feed-forward approaches use pixel-aligned Gaussians, which are computationally heavy and prone to over-densifying smooth areas. DeltaSplat converts these to point-based Gaussians and uses window attention to model local relationships efficiently [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Refinement time grows linearly with $K$. On tested hardware, time increases from 54 ms ($K=0$) to 266 ms ($K=6$) [S2, unofficial].
*   **Memory Complexity:** The module adds ~2.2% parameters to the backbone [S2, unofficial].
*   **Performance:** On the DL3DV dataset with 6 context views, predicted poses, and known intrinsics, DeltaSplat achieves 26.64 dB PSNR, improving the YoNoSplat backbone by 1.75 dB [S2, unofficial].
*   **Scaling:** Consistent gains hold across 6–24 views and all camera regimes [S2, unofficial].
*   **Strengths:** Feed-forward efficiency, no test-time gradient backpropagation, robust to camera estimation errors via geometric conditioning [S1, unofficial][S2, unofficial].
*   **Limitations:** Limited to refining position, opacity, and color; scales and rotations are fixed [S2, unofficial].

## Background
DeltaSplat was introduced to address the limitations of pose-free feed-forward 3DGS methods, which suffer from quality gaps due to single-pass prediction and camera estimation errors [S2, unofficial]. It builds on the idea of iterative refinement but adapts it for a feed-forward, test-time gradient-free setting [S1, unofficial][S2, unofficial]. The method uses Plücker rays and rendered depth as a soft geometric prior to disambiguate residual-to-Gaussian mapping under camera uncertainty [S2, unofficial].

## Sources
[S1] GIFSplat: Generative Prior-Guided Iterative Feed-Forward 3D Gaussian Splatting from Sparse Views, https://doi.org/10.48550/arXiv.2602.22571, fetched 2026-10-29 (unofficial)
[S2] DeltaSplat: Iterative Gaussian Refinement for Pose-Free Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.09853, fetched 2026-10-29 (unofficial)
