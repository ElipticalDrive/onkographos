# Stochastic Splat Dropout
## Overview
Stochastic Splat Dropout is a regularization technique applied during Stage II optimization of Gaussian splats to prevent individual primitives from over-committing to specific training views [S1, unofficial]. It addresses appearance instability in sparse-view reconstruction by randomly subsampling the splat set during photometric loss computation [S1, unofficial]. Unlike standard dropout, it preserves geometric consistency by rendering the full splat set for mask-loss supervision, ensuring every splat shares the explanation of observations with its CAD-surface neighbors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The current set of $N$ splats, the current Stage II iteration count $t$, and the total Stage II iteration budget $T_{II}$ [S1, unofficial].
*   **Output:** A binary dropout mask indicating active splats for photometric loss, and the rendered image using only those splats [G].

**Data Structures:**
*   **Splat Set:** A collection of $N$ Gaussian primitives initialized on a CAD surface, typically $N \approx 600,000$ [S1, unofficial].
*   **Dropout Mask:** A boolean array or index list of size $N$, where `True` indicates the splat is retained for the current iteration [G].

**Parameters:**
*   $p_{drop}$: Initial dropout fraction, set to $0.5$ [S1, unofficial].
*   $T_{warmup}$: Iterations for cosine annealing, set to $20,000$ [S1, unofficial].
*   $T_{final}$: Final iterations with zero dropout, set to $4,000$ [S1, unofficial].
*   $T_{II}$: Total Stage II iterations ($T_{warmup} + T_{final} = 24,000$) [S1, unofficial].

**Steps:**
1.  **Calculate Current Dropout Rate:** Determine the active dropout fraction $p_t$ for iteration $t$. For $0 \le t < T_{warmup}$, apply cosine annealing:
    $$ p_t = 0.5 \times \frac{1}{2} \left( 1 + \cos\left( \frac{\pi t}{T_{warmup}} \right) \right) $$
    For $t \ge T_{warmup}$, set $p_t = 0$ [S1, unofficial].
2.  **Generate Dropout Mask:** Compute the number of splats to drop: $k = \lfloor p_t \times N \rfloor$. Select $k$ unique splat indices uniformly at random without replacement from $\{0, 1, \dots, N-1\}$. Mark selected indices as dropped and the remainder as surviving [S1, unofficial].
3.  **Photometric Rendering (Appearance):** Rasterize the scene using only the surviving subset of splats. Compute the photometric loss (e.g., L1 or SSIM) against the ground truth image [S1, unofficial]. This step regularizes appearance by forcing splats to share the explanation of observations with their neighbors [S1, unofficial].
4.  **Mask Rendering (Geometry/Silhouette):** Rasterize the scene using the full, undropped set of all $N$ splats. Compute the mask loss (e.g., IoU or binary cross-entropy) against the ground truth silhouette [S1, unofficial]. This ensures silhouette supervision is never destabilized by the random subsampling [S1, unofficial].
5.  **Backpropagation:** Update splat parameters (opacities, colors) based on the combined loss from steps 3 and 4. Geometric parameters (means, quaternions) are locked during Stage II [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def stochastic_splat_dropout(splat_indices, t, T_warmup, T_final):
    N = len(splat_indices)
    if t >= T_warmup:
        p_t = 0.0
    else:
        p_t = 0.5 * 0.5 * (1.0 + math.cos(math.pi * t / T_warmup))
    k = int(math.floor(p_t * N))
    dropped_indices = random.sample(splat_indices, k)
    surviving_indices = [idx for idx in splat_indices if idx not in dropped_indices]
    return surviving_indices, splat_indices
```

**Edge Cases and Pitfalls:**
*   **Sparse Tessellation:** If the surface is not densely tessellated (e.g., significantly fewer than 600k splats), random subsampling may cause unstable silhouettes and texture artifacts [S1, unofficial]. The rendered silhouette and texture remain stable under random subsampling specifically because the surface is densely tessellated by ~600k splats [S1, unofficial].
*   **Initialization Timing:** The regularization is strongest early in training when per-splat colors are least determined, and the final fit uses every splat [S1, unofficial].

## Subtopics

### Random Drop
A variant strategy used in hybrid neural rendering to prevent optimization from being dominated by easily optimized image features [S2]. It employs two strategies: 1) Ray-based random drop, which drops all image features on randomly selected rays; and 2) Query-point-based random drop, which randomly selects query points on all rays and removes image features on them [S2]. The default strategy is ray-based random drop [S2]. This is distinct from Stochastic Splat Dropout as it operates on image features in a hybrid representation rather than Gaussian splats in a pure splatting framework [S2].

## Operating characteristics
*   **Time Complexity:** Adds negligible overhead to the rasterization step, as it only involves generating a random index list and masking the splat set [G]. The rasterization itself is performed on a subset of splats, potentially reducing compute per iteration by up to 50% initially [S1, unofficial].
*   **Memory Complexity:** Requires storing the full splat set for mask rendering, necessitating careful buffer management if done in parallel with photometric rendering [G].
*   **Performance:** Improves photorealism in sparse-view settings by preventing over-fitting to specific camera angles [S1, unofficial].
*   **Strengths:** Stabilizes appearance optimization; ensures geometric consistency via undropped mask loss; simple to implement [S1, unofficial].
*   **Limitations:** Requires dense initial tessellation (e.g., ~600k splats) to remain effective; not suitable for sparse splat distributions [S1, unofficial].
*   **When to Use:** During Stage II optimization of CAD-aided Gaussian splatting where appearance regularization is critical and the splat density is high [S1, unofficial].

## Background
Stochastic Splat Dropout was introduced in the CADSplat framework for sparse-view 3D Gaussian Splatting aided by CAD models [S1, unofficial]. It was developed to address the issue of individual splats over-committing to specific training views, which can lead to poor generalization in sparse-view scenarios [S1, unofficial]. The method leverages the dense tessellation of CAD surfaces to provide a stable regularization signal [S1, unofficial].

## Sources
[S1] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S2] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
