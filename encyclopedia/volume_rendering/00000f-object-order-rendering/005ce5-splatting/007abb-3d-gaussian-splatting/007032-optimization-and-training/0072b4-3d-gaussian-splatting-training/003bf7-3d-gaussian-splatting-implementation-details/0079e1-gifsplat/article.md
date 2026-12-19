# GIFSplat

Also called: IFSplat, Iterative Feed-Forward 3D Gaussian Splatting

## Overview
GIFSplat is a purely feed-forward iterative refinement framework for reconstructing 3D Gaussian Splatting (3DGS) from sparse, unposed multi-view images [S1, unofficial]. It addresses the limitations of one-shot feed-forward methods by using forward-only residual updates to progressively refine the scene using rendering evidence and distilled generative priors, avoiding test-time gradient backpropagation [S1, unofficial]. Unlike concurrent methods like iLRM which expand parameter counts with depth, or ReSplat which requires known camera poses, GIFSplat uses a single weight-shared refinement module to maintain constant parameter count and operates in a pose-free manner [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of uncalibrated multi-view images $\mathcal{V} = \{(I_m)\}_{m=1}^M$ [S1, unofficial].
*   **Output:** A refined 3D Gaussian Splatting scene $\mathcal{G}^{(T)} = \{g_i^{(T)}\}_{i=1}^N$ and associated camera parameters [S1, unofficial].

**Data Structures:**
The scene is represented by 3D Gaussian Splatting $\mathcal{G} = \{g_i\}_{i=1}^N$ [S1, unofficial]. Each Gaussian $g_i$ contains:
*   $\mathbf{x}_i$: Position (3D vector) [S1, unofficial].
*   $\mathbf{s}_i$: Scale (3D vector) [S1, unofficial].
*   $\mathbf{r}_i$: Orientation (Quaternion or rotation matrix) [S1, unofficial].
*   $\mathbf{c}_i$: Color (RGB or spherical harmonics coefficients) [S1, unofficial].
*   $\alpha_i$: Opacity (scalar) [S1, unofficial].

The framework consists of two neural networks:
1.  **Initializer $F_\phi$:** Predicts initial camera poses $\Pi$ and initial Gaussians $\mathcal{G}^{(0)}$ [S1, unofficial].
2.  **Iterative Residual Gaussian Head $U_\theta$:** Predicts residual updates $\Delta g$ given the current state and cues [S1, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    The initializer $F_\phi$ takes the sparse input views $\mathcal{V}$ and predicts the initial camera parameters $\Pi$ and an initial 3DGS $\mathcal{G}^{(0)} = \{g_i^{(0)}\}_{i=1}^N$ [S1, unofficial].

2.  **Iterative Refinement Loop:**
    For $t = 0$ to $T-1$:
    
    a. **Rendering:**
    Render the current Gaussian state $\mathcal{G}^{(t)}$ using the differentiable rasterizer $\mathcal{R}$ and predicted camera parameters $\Pi$ to produce reference and novel view renderings $R_m^{(t)} = \mathcal{R}(\mathcal{G}^{(t)}; \Pi_m)$ [S1, unofficial].

    b. **Observation Evidence Computation ($\mathbf{o}_t$):**
    Compute observation evidence $\mathbf{o}_t$ by calculating feature differences between the input views $I_m$ and the rendered views $R_m^{(t)}$ [S1, unofficial].

    c. **Generative Prior Cues Computation ($\mathbf{p}_t$):**
    Enhance the rendered views $R_m^{(t)}$ using a frozen diffusion model (DIFIX) [S1, unofficial]. Extract feature-space residuals between the enhanced renderings and the original renderings to derive generative prior cues $\mathbf{p}_t$ [S1, unofficial]. This distills the prior into Gaussian-level cues without gradient backpropagation or view-set expansion [S1, unofficial].

    d. **Residual Prediction:**
    Feed the concatenated Gaussian-level signals $\{g_i^{(t)}, \mathbf{o}_t, \mathbf{p}_t\}$ into the iterative head $U_\theta$ to predict residual updates $\Delta g_i^{(t)}$ for each Gaussian [S1, unofficial].

    e. **Gaussian Update:**
    Update the Gaussians using the residual:
    $$ g_i^{(t+1)} = g_i^{(t)} + \Delta g_i^{(t)} $$
    This yields the refined state $\mathcal{G}^{(t+1)}$ [S1, unofficial].

3.  **Final Output:**
    Return the final Gaussian state $\mathcal{G}^{(T)}$ [S1, unofficial].

**Parameters:**
*   $T$: The number of refinement steps. It is flexible during inference [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GIFSplat(input_views: list, num_steps: int) -> tuple:
    # Stage 1: Initialization
    # F_phi is a pre-trained initializer network (sources do not specify architecture)
    current_cameras, current_gaussians = F_phi(input_views)

    # Stage 2: Iterative Refinement Loop
    for t in range(num_steps):
        # a. Rendering
        # R is a differentiable rasterizer
        rendered_views = [R(current_gaussians, cam) for cam in current_cameras]

        # b. Observation Evidence o_t
        # Feature differences between input views and rendered views
        # (sources do not specify the exact feature extractor or difference metric)
        o_t = [feature_diff(input_v, rendered_v) for input_v, rendered_v in zip(input_views, rendered_views)]

        # c. Generative Prior Cues p_t
        # Enhance renderings with frozen diffusion model DIFIX, then take feature-space residuals
        # (sources do not specify the exact residual computation)
        enhanced_views = [DIFIX(rendered_v) for rendered_v in rendered_views]
        p_t = [feature_residual(enh_v, rendered_v) for enh_v, rendered_v in zip(enhanced_views, rendered_views)]

        # d. Residual Prediction
        # U_theta is a weight-shared iterative head network
        residuals = U_theta(current_gaussians, o_t, p_t)

        # e. Gaussian Update
        # g_{t+1} = g_t + delta_g
        current_gaussians = [g + delta for g, delta in zip(current_gaussians, residuals)]

    return current_gaussians, current_cameras
```

**Edge Cases and Pitfalls:**
*   **Inference Time Scaling:** Existing feed-forward methods struggle to retain second-level inference time when generative priors are introduced due to view-set expansion and expensive self-attention [S1, unofficial]. GIFSplat avoids this by distilling the prior into Gaussian-level cues [S1, unofficial].
*   **Pose Dependency:** Unlike ReSplat, GIFSplat does not require known camera poses, making it suitable for sparse unposed views [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Runtime scales linearly with the number of refinement steps $T$ [S1, unofficial].
*   **Memory Complexity:** Parameter count remains constant regardless of the number of steps $T$, unlike methods that unroll refinement into multiple transformer layers with non-shared parameters [S1, unofficial].
*   **Performance:** Evaluated on DL3DV, RealEstate10K, and DTU datasets. Improves PSNR by up to +2.1 dB compared to state-of-the-art feed-forward baselines [S1, unofficial].
*   **Strengths:** Second-scale inference time; pose-free operation; robust to domain shift; effective injection of generative priors without backpropagation [S1, unofficial].
*   **Limitations:** Relies on the quality of the frozen diffusion model (DIFIX) for prior cues; performance is bounded by the capacity of the initializer and iterative head [S1, unofficial].

## Background
GIFSplat was introduced to bridge the gap between slow optimization-based pipelines and fast but limited one-shot feed-forward methods [S1, unofficial]. It builds on [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md) and addresses the fragility of per-scene optimization under sparse views [S1, unofficial]. The method was evaluated on DL3DV, RealEstate10K, and DTU datasets [S1, unofficial].

## Sources
[S1] GIFSplat: Generative Prior-Guided Iterative Feed-Forward 3D Gaussian Splatting from Sparse Views, https://doi.org/10.48550/arXiv.2602.22571, fetched 2026-10-29 (unofficial)
