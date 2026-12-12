# Temporal Optimization Heuristics

Also called: Dynamic DiffBMP, Dynamic DiffBMP for Videos, Dynamic DiffBMP heuristics, Dynamic Rendering with Spatial Constraint, Frame-wise Fidelity Heuristic, Sequential Optimization for Video

## Overview
Temporal Optimization Heuristics is a method for modeling dynamic content in differentiable rendering by optimizing video frames sequentially to achieve both per-frame fidelity and temporal anti-flicker [S1, unofficial]. It addresses the instability of naive sequential optimization, where primitives from previous frames can become "stuck" and suppress new details, or drift in static regions causing flicker [S1, unofficial]. It sets itself apart from standard sequential optimization by introducing lightweight, data-agnostic heuristics to decay dominant primitives and freeze static regions, balancing fidelity and stability without altering the core rendering objective [S1, unofficial].

## How it works
The method operates on a sequence of frames $f=1 \dots N$ [S1, unofficial]. It assumes a base differentiable renderer (DiffBMP) using bitmap primitives defined by parameters $\Theta_i = (x_i, y_i, s_i, \theta_i, \nu_i, c_i)$, where $(x_i, y_i)$ is position, $s_i$ is scale, $\theta_i$ is orientation, $\nu_i$ is the opacity logit, and $c_i$ is color [S1, unofficial].

**Inputs:**
*   Sequence of target images $\{I_{target}^f\}_{f=1}^N$ [S1, unofficial].
*   Optimized parameters from the previous frame $\Theta_{f-1}^\star$ (for $f>1$) [S1, unofficial].
*   Spatial grid dimensions $(n_h, n_w)$ [S1, unofficial].
*   Thresholds: $\tau_{scale}$ (scale), $\tau_\alpha$ (opacity), $\zeta$ (z-order percentile) [S1, unofficial].
*   Intervention cap $K$ (primitives per region) [S1, unofficial].
*   Decay factor $\eta \in (0, 1)$ [S1, unofficial].

**Outputs:**
*   Optimized parameters $\Theta_f^\star$ for the current frame [S1, unofficial].

**Data Structures:**
*   **Primitives:** List of $N$ primitives. Each primitive $i$ has attributes $x_i, y_i, s_i, \theta_i, \nu_i, c_i$ [S1, unofficial].
*   **Bounding Box:** For each primitive $i$, a bounding box $B_i$ is computed from $(x_i, y_i, s_i, \theta_i)$ [S1, unofficial].
*   **Difference Mask:** A binary mask $D \in \{0, 1\}^{H \times W}$ where $D[x,y]=1$ if the pixel differs between frames, else 0 [S1, unofficial].
*   **Spatial Grid:** The canvas is partitioned into $n_h \times n_w$ regions $R_j$ [S1, unofficial].

**Numbered Steps:**

1.  **Warm-Start Initialization:** Initialize the parameters for frame $f$ ($\Theta_f$) using the optimized parameters from the previous frame ($\Theta_{f-1}^\star$) [S1, unofficial].

2.  **Compute Freeze Masks:**
    *   Calculate the inter-frame difference mask $D$ for the current target image $I_{target}^f$ and previous target $I_{target}^{f-1}$:
        $$ D[x,y] = \mathbb{1}(I_{target}^f[x,y] \neq I_{target}^{f-1}[x,y]) $$
    *   For each primitive $i$, compute its bounding box $B_i$ [S1, unofficial].
    *   Determine the freeze flag $freeze_i$:
        $$ freeze_i = \mathbb{1}(B_i \cap \text{support}(D) = \emptyset) $$
        If the bounding box does not intersect any changed pixel, the primitive is frozen [S1, unofficial].

3.  **Partition Canvas:** Divide the image canvas into a spatial grid of size $n_h \times n_w$ [S1, unofficial]. For each region $R_j$, identify the set of primitives $P_j$ whose centers $(x_i, y_i)$ fall within $R_j$ [S1, unofficial].

4.  **Identify Stuck Primitives:**
    Within each region $R_j$, for each non-frozen primitive $i$ ($freeze_i = 0$), evaluate three criteria simultaneously [S1, unofficial]:
    *   **Large Scale:** $s_i \ge \tau_{scale} \cdot W$, where $W$ is the image width [S1, unofficial].
    *   **High Opacity:** $\alpha_i \ge \tau_\alpha$, where $\alpha_i = \alpha_{max} \cdot \sigma(\nu_i)$ and $\sigma$ is the sigmoid function [S1, unofficial].
    *   **Front Z-Order:** The depth rank of primitive $i$ is above the $\zeta$ percentile within its region $R_j$ [S1, unofficial]. Specifically, if $|P_j|$ is the number of primitives in the region, the primitive is considered front-most if its rank satisfies $depth\text{-}rank_i \ge \zeta \cdot |P_j|$ (assuming rank 1 is the back-most and rank $|P_j|$ is the front-most) [S1, unofficial].
    
    A primitive is marked as "stuck" if all three criteria are true:
    $$ is\_stuck_i = (c_1(i) + c_2(i) + c_3(i) = 3) \land (\neg freeze_i) $$
    where $c_1(i)$ indicates large scale, $c_2(i)$ indicates high opacity, and $c_3(i)$ indicates front z-order [S1, unofficial].

5.  **Decay Opacity of Stuck Primitives:**
    *   For each region $R_j$, calculate a visibility-weighted score for each non-frozen primitive:
        $$ score_i = s_i \cdot \alpha_i \cdot is\_stuck_i $$
    *   Select the top-$K$ primitives with the highest scores in region $R_j$, denoted as set $S_j$ [S1, unofficial].
    *   For each primitive $i \in S_j$, update its opacity logit:
        $$ \nu_i^\star \leftarrow \eta \cdot \nu_i $$
        This decay reduces the opacity of dominant primitives, allowing finer primitives behind them to contribute to the rendering [S1, unofficial].

6.  **Optimization:** Perform the standard differentiable rendering optimization loop (Forward Pass, Loss Computation, Backward Pass, Parameter Update) for frame $f$, using the initialized and modified parameters [S1, unofficial]. Frozen primitives ($freeze_i=1$) are excluded from gradient updates [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import copy

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def compute_temporal_heuristics(frame_index, prev_params, target_image, prev_target_image, 
                                n_h, n_w, tau_scale, tau_alpha, zeta_percentile, K, eta, 
                                image_width, image_height):
    """
    Applies temporal optimization heuristics for a single frame in a sequence.
    
    Args:
        frame_index: Current frame number f.
        prev_params: Optimized parameters from frame f-1 (Theta_{f-1}^*).
        target_image: Current target image I_target^f.
        prev_target_image: Previous target image I_target^{f-1}.
        n_h, n_w: Spatial grid dimensions.
        tau_scale: Threshold for large scale.
        tau_alpha: Threshold for high opacity.
        zeta_percentile: Percentile threshold for front z-order (0.0 to 1.0).
        K: Cap on number of interventions per region.
        eta: Decay factor for opacity logits (0 < eta < 1).
        image_width: Width of the image W.
        image_height: Height of the image H.
        
    Returns:
        Updated parameters Theta_f ready for optimization.
    """
    ALPHA_MAX = 1.0  # Standard normalization for opacity logits
    
    # Step 1: Warm-start initialization
    current_params = copy.deepcopy(prev_params)
    N = len(current_params)

    # Step 2: Compute freeze masks
    # Difference mask D: 1 where images differ, 0 otherwise
    D = [[int(target_image[y][x] != prev_target_image[y][x]) for x in range(image_width)] for y in range(image_height)]

    freeze_flags = [False] * N
    for i in range(N):
        p = current_params[i]
        # Compute bounding box B_i from (x_i, y_i, s_i, theta_i)
        # Approximate as axis-aligned rectangle covering the primitive's extent
        dx = p.s * abs(math.cos(p.theta))
        dy = p.s * abs(math.sin(p.theta))
        min_x, max_x = p.x - dx, p.x + dx
        min_y, max_y = p.y - dy, p.y + dy

        # Check intersection with support(D)
        intersects = False
        for y in range(max(0, int(min_y)), min(image_height, int(max_y) + 1)):
            for x in range(max(0, int(min_x)), min(image_width, int(max_x) + 1)):
                if D[y][x] == 1:
                    intersects = True
                    break
            if intersects:
                break

        freeze_flags[i] = not intersects

    # Step 3: Partition canvas into nh x nw spatial regions
    regions = [[] for _ in range(n_h * n_w)]
    for i in range(N):
        p = current_params[i]
        col = min(n_w - 1, max(0, int(p.x / image_width * n_w)))
        row = min(n_h - 1, max(0, int(p.y / image_height * n_h)))
        regions[row * n_w + col].append(i)

    # Step 4 & 5: Identify stuck primitives and decay opacity
    for j in range(n_h * n_w):
        P_j = regions[j]
        if not P_j:
            continue

        # Compute depth ranks within region (Rank 1 = back, Rank |P_j| = front)
        # Assumes primitives have a 'depth' attribute; if not, defaults to 0.0
        depths = [p.depth if hasattr(p, 'depth') else 0.0 for p in [current_params[i] for i in P_j]]
        sorted_indices = sorted(range(len(P_j)), key=lambda k: depths[k])
        ranks = [0] * len(P_j)
        for rank_val, idx in enumerate(sorted_indices, start=1):
            ranks[idx] = rank_val

        stuck_candidates = []
        for idx_in_region, global_idx in enumerate(P_j):
            p = current_params[global_idx]

            # Skip frozen primitives
            if freeze_flags[global_idx]:
                continue

            # Criterion 1: Large scale
            c1 = p.s >= tau_scale * image_width

            # Criterion 2: High opacity
            alpha_i = ALPHA_MAX * sigmoid(p.nu)
            c2 = alpha_i >= tau_alpha

            # Criterion 3: Front z-order
            # Rank >= zeta * |P_j| selects front-most primitives
            c3 = ranks[idx_in_region] >= zeta_percentile * len(P_j)

            is_stuck = c1 and c2 and c3
            score = p.s * alpha_i * (1.0 if is_stuck else 0.0)
            stuck_candidates.append((global_idx, score))

        # Step 5: Select top-K and decay
        stuck_candidates.sort(key=lambda x: x[1], reverse=True)
        top_k_indices = [item[0] for item in stuck_candidates[:K]]

        for global_idx in top_k_indices:
            current_params[global_idx].nu = eta * current_params[global_idx].nu

    return current_params
```

**Parameters:**
*   $\tau_{scale}$: Threshold for large scale eligibility. Typical value: Not explicitly given in sources, but used in condition $s_i \ge \tau_{scale} \cdot W$ [S1, unofficial].
*   $\tau_\alpha$: Threshold for high opacity eligibility. Typical value: Not explicitly given in sources, but used in condition $\alpha_i \ge \tau_\alpha$ [S1, unofficial].
*   $\zeta$: Percentile threshold for front z-order. Typical value: Not explicitly given in sources, but targets front-most strokes [S1, unofficial].
*   $K$: Cap on the number of interventions (decays) per spatial region [S1, unofficial].
*   $\eta$: Decay strength factor for opacity logits. Range: $(0, 1)$ [S1, unofficial].
*   $(n_h, n_w)$: Spatial grid dimensions controlling granularity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Static Regions:** Without freezing, primitives in static regions may drift due to noise or minor misalignments, causing flicker [S1, unofficial].
*   **Stuck Primitives:** Large, opaque, front-ordered primitives can block gradients to finer primitives behind them, causing the optimizer to recolor the stuck primitive instead of adding new detail [S1, unofficial].
*   **Uniform Background:** If a target region shares the same color as the canvas background, primitives may fail to splat [S1, unofficial]. An optional mechanism sets the canvas background to uniform noise $b(x,y) \sim U[0,1]^3$ to enforce primitive placement [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The heuristics add negligible overhead to the optimization loop [S1, unofficial]. The cost is dominated by the bounding box computation, mask generation, and sorting within regions, which is lightweight and data-agnostic [S1, unofficial].
*   **Performance:** In ablation studies (Table 4), enabling all three heuristics (Warm-start, Remove Stuck, Freeze Unchanged) resulted in the best temporal stability (tLP: 1.84±1.19) while maintaining competitive per-frame fidelity (PSNR: 24.38±2.23, SSIM: 0.630±0.069) compared to no heuristics (PSNR: 24.19±2.36, tLP: 7.41±8.89) [S1, unofficial]. Removing stuck primitives alone improved PSNR from 29.26 dB to 29.58 dB in specific examples [S1, unofficial].
*   **Strengths:** Prevents flicker in static regions and restores detail in dynamic regions by mitigating stuck primitives [S1, unofficial]. Simple to implement and integrate into existing differentiable rendering pipelines [S1, unofficial].
*   **Limitations:** Trade-off between flicker suppression and per-frame fidelity; aggressive freezing or decay may reduce fidelity if regions are misidentified [S1, unofficial].

## Background
The method originates from the DiffBMP (Differentiable Rendering with Bitmap Primitives) framework [S1, unofficial]. It extends the base DiffBMP model to handle video sequences by adapting sequential optimization strategies previously used in 3D Gaussian Splatting (3DGS) [32] to the bitmap primitive context [S1, unofficial]. The specific heuristics for handling "stuck" primitives and static region freezing were introduced to address artifacts observed when applying naive sequential optimization to DiffBMP [S1, unofficial].

## Sources
[S1] DiffBMP: Differentiable Rendering with Bitmap Primitives, https://doi.org/10.48550/arXiv.2602.22625, fetched 2026-10-27 (unofficial)
