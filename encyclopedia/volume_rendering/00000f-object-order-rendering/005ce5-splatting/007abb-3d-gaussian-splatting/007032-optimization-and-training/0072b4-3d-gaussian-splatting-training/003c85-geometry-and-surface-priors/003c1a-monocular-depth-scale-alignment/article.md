# Monocular Depth Scale Alignment


## Overview
Monocular Depth Scale Alignment is a post-optimization step in 3D Gaussian Splatting pipelines that resolves the up-to-scale ambiguity inherent in multi-view reconstruction by aligning the metric scale of optimized 3D Gaussians with metric-scale monocular depth estimates [S1, unofficial]. Unlike methods that integrate depth priors during training, this approach operates after the standard Gaussian optimization phase, fixing the Gaussian parameters and optimizing only a global scale factor [S1, unofficial].

## How it works
**Inputs:**
*   $\Theta$: The set of optimized 3D Gaussian parameters from the standard 3DGS training [S1, unofficial].
*   $\{I_i\}_{i=1}^{N_{\mathcal{I}}}$: A set of $N_{\mathcal{I}}$ input images [S1, unofficial].
*   $\{D^{mono}_i\}_{i=1}^{N_{\mathcal{I}}}$: Metric-scale monocular depth maps estimated from $I_i$ using an off-the-shelf estimator (e.g., DepthAnythingV2) [S1, unofficial].

**Outputs:**
*   $\Theta'$: Updated Gaussian parameters where only the mean positions and scale attributes are scaled by the global factor $a$ [S1, unofficial].

**Data Structures:**
*   $a \in \mathbb{R}$: A single scalar representing the global scene scale [S1, unofficial].

**Steps:**
1.  **Monocular Depth Estimation:** For each input image $I_i$, compute the metric depth map $D^{mono}_i$ using a pre-trained monocular depth estimation model [S1, unofficial].
2.  **Inverse Depth Conversion:** Convert metric depth maps to inverse depth maps to match the rendering convention by directly taking their reciprocal: $invD^{mono}_i = 1 / D^{mono}_i$ [S1, unofficial].
3.  **Rendered Inverse Depth:** Render the inverse depth map $invD^{rendered}_i$ for each view $i$ using the current 3D Gaussian parameters $\Theta$ [S1, unofficial].
4.  **Optimize Global Scale:** Optimize the global scale factor $a$ to minimize the $L_1$ distance between the monocular inverse depth and the scaled rendered inverse depth:
    $$ a^* = \arg \min_a \sum_{i=1}^{N_{\mathcal{I}}} \| invD^{mono}_i - a \cdot invD^{rendered}_i \|_1 $$
    This optimization is performed while keeping $\Theta$ fixed [S1, unofficial].
5.  **Update Gaussians:** Apply the optimal scale $a^*$ to the 3D Gaussians by multiplying the mean position $\mathbf{c}_i$ and the scale parameters of each Gaussian by $a^*$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def monocular_depth_scale_alignment(Gaussians, images, depth_estimator, cameras):
    N = len(images)
    inv_depth_mono = []
    for img in images:
        metric_depth = depth_estimator(img)
        metric_depth = max(metric_depth, 1e-6)
        inv_depth_mono.append(1.0 / metric_depth)

    a = 1.0
    lr = 0.01
    for _ in range(100):
        loss = 0.0
        grad_a = 0.0
        for i in range(N):
            inv_depth_rendered = differentiable_rasterize_inv_depth(Gaussians, a, cameras[i])
            diff = [inv_depth_mono[i][p][q] - a * inv_depth_rendered[p][q] for p in range(H) for q in range(W)]
            loss += sum(abs(d) for d in diff) / len(diff)
            grad_a += sum(-d for d in diff) / len(diff)
        a = a - lr * grad_a

    for g in Gaussians:
        g.mean = g.mean * a
        g.scale = g.scale * a
    return Gaussians

def differentiable_rasterize_inv_depth(Gaussians, scale_factor, camera):
    # Note: The exact differentiable rasterization routine is not detailed in the sources [S1, unofficial].
    # Standard 3DGS rasterization projects scaled Gaussians and accumulates inverse depth weighted by opacity.
    return None
```

**Edge Cases and Pitfalls:**
*   **Pruning:** Unlike original 3DGS which may prune initial COLMAP points, this method avoids pruning to prevent affecting the distribution of optimized Gaussian parameters, ensuring fair comparison with other studies [S1, unofficial].
*   **Depth Estimator Choice:** The method relies on the quality of the monocular depth estimator, requiring a metric-scale variant rather than a relative depth estimator [S1, unofficial].
*   **Inverse Depth Convention:** Ensure consistency between the monocular depth output format and the rendered depth format by directly taking the reciprocal of metric depth maps to obtain inverse depth maps [S1, unofficial].

## Subtopics

### [Coarse Alignment with Optical Flow](14064-coarse-alignment-with-optical-flow.md)
Coarse Alignment with Optical Flow is a preprocessing step in 3D Gaussian Splatting pipelines that aligns relative monocular depth estimates across multiple views by optimizing per-view scale and offset parameters.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Avoids pruning initial COLMAP points, preserving the distribution of optimized Gaussian parameters for fair comparison with other studies [S1, unofficial]. Directly leverages metric-scale monocular depth estimators without requiring normalization [S1, unofficial].
*   **Limitations:** Relies entirely on the accuracy of the off-the-shelf monocular depth estimator [S1, unofficial]. Only optimizes a global scale factor, which cannot correct per-view misalignments or local geometric distortions [S1, unofficial].

## Background
This method addresses the up-to-scale problem in neural rendering pipelines where multi-view reconstruction from images alone does not recover metric scale [S1, unofficial]. It builds on the observation that monocular depth estimation models can provide metric-scale depth maps, which can be used to align the relative scale of 3D Gaussians [S1, unofficial]. The approach is similar to depth alignment processes described in prior works [Chung et al., 2024; Kerbl et al., 2024], but specifically adapted for 3D Gaussian Splatting with a focus on avoiding pruning to maintain parameter distribution [S1, unofficial].

## Sources
[S1] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
