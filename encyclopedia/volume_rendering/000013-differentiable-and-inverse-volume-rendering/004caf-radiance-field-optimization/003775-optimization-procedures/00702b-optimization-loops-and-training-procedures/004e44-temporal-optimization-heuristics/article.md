# Temporal Optimization Heuristics

Also called: Dynamic DiffBMP, Dynamic DiffBMP for Videos, Dynamic DiffBMP heuristics, Dynamic Rendering with Spatial Constraint, Frame-wise Fidelity Heuristic, Sequential Optimization for Video

## Overview
A method for modeling dynamic content in differentiable bitmap primitive rendering by optimizing video frames sequentially to achieve per-frame fidelity and temporal anti-flicker [S1, unofficial]. It addresses two specific failure modes in sequential optimization: "stuck" primitives that block gradients in changing regions, and parameter drift in static regions that causes flicker [S1, unofficial]. Unlike standard sequential optimization which simply warm-starts from the previous frame, this method adds lightweight heuristics to decay dominant primitives and freeze unchanged regions, balancing fidelity and stability [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Optimized parameters from the previous frame $\Theta_{f-1}^\star$ [S1, unofficial]. Target images for the current and previous frames $I_{target}^f$ and $I_{target}^{f-1}$ [S1, unofficial]. Spatial grid dimensions $(n_h, n_w)$ [S1, unofficial]. Thresholds: scale $\tau_{scale}$, opacity $\tau_\alpha$, z-order percentile $\zeta$ [S1, unofficial]. Intervention cap $K$ per region [S1, unofficial]. Decay factor $\eta \in (0, 1)$ [S1, unofficial].
- **Outputs:** Updated parameters for frame $f$, specifically updated opacity logits $\nu_i^\star$ for selected primitives [S1, unofficial].

**Data Structures:**
- **Primitives:** Each primitive $i$ is defined by position $(x_i, y_i)$, scale $s_i$, rotation $\theta_i$, opacity logit $\nu_i$, and color $c_i$ [S1, unofficial].
- **Bounding Box:** $B_i$ is the axis-aligned bounding box of primitive $i$ derived from $(x_i, y_i, s_i, \theta_i)$ [S1, unofficial].
- **Difference Mask:** $D \in \{0, 1\}^{H \times W}$, where $D[x,y] = 1$ if $I_{target}^f[x,y] \neq I_{target}^{f-1}[x,y]$, else $0$ [S1, unofficial].
- **Spatial Grid:** The canvas is partitioned into $n_h \times n_w$ regions $R_j$ [S1, unofficial].

**Numbered Steps:**
1. **Warm-Start Initialization:** Initialize the parameters for frame $f$ ($\Theta_f$) using the optimized parameters from the previous frame ($\Theta_{f-1}^\star$) [S1, unofficial].
2. **Compute Freeze Masks:** For each primitive $i$, compute its bounding box $B_i$ [S1, unofficial]. Determine the freeze flag $freeze_i$ based on the inter-frame difference mask $D$:
   $$ freeze_i \leftarrow \mathbb{1}(B_i \cap \text{support}(D) = \emptyset) $$
   If the bounding box does not intersect any pixel where the target image changed, the primitive is frozen [S1, unofficial].
3. **Partition Canvas:** Divide the image canvas into a spatial grid of size $n_h \times n_w$ [S1, unofficial]. For each region $R_j$, identify the set of primitives $P_j$ whose centers $(x_i, y_i)$ lie within $R_j$ [S1, unofficial].
4. **Identify Stuck Primitives:** Within each region $R_j$, for each non-frozen primitive $i$ ($freeze_i = 0$), evaluate three criteria simultaneously to determine if it is "stuck" [S1, unofficial]:
   - **Large Scale:** $s_i \ge \tau_{scale} \cdot W$, where $W$ is the image width [S1, unofficial].
   - **High Opacity:** $\alpha_i \ge \tau_\alpha$, where $\alpha_i = \alpha_{max} \cdot \sigma(\nu_i)$ and $\sigma$ is the sigmoid function [S1, unofficial].
   - **Front Z-Order:** The depth rank of primitive $i$ is above the $\zeta$ percentile within its region $R_j$ [S1, unofficial]. Specifically, $depth\text{-}rank_i \ge \zeta \cdot |P_j|$ [S1, unofficial].
   A primitive is considered stuck if all three criteria are true:
   $$ is\_stuck_i \leftarrow (c_1(i) + c_2(i) + c_3(i) = 3) \land (\neg freeze_i) $$
   where $c_1, c_2, c_3$ are the boolean indicators for the respective criteria [S1, unofficial].
5. **Decay Opacity of Stuck Primitives:** Rank non-frozen primitives in each region $R_j$ by a visibility-weighted score:
   $$ score_i \leftarrow s_i \cdot \alpha_i \cdot is\_stuck_i $$
   Select the top-$K$ primitives with the highest scores in each region, denoted as set $S_j$ [S1, unofficial]. For each selected primitive $i \in S_j$, update its opacity logit:
   $$ \nu_i^\star \leftarrow \eta \cdot \nu_i $$
   This decay reduces the opacity of dominant primitives, allowing finer primitives behind them to contribute to the rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_optimization_heuristics(
    prev_params: list, target_curr: list, target_prev: list,
    n_h: int, n_w: int, tau_scale: float, tau_alpha: float,
    zeta: float, K: int, eta: float, alpha_max: float, W: int, H: int
) -> list:
    """Applies Dynamic DiffBMP heuristics to optimize frame f based on frame f-1."""
    curr_params = [p.copy() for p in prev_params]
    
    # Step 2: Compute Difference Mask and Freeze Flags
    D = [[1 if target_curr[r][c] != target_prev[r][c] else 0 for c in range(W)] for r in range(H)]
    
    for p in curr_params:
        # [G] Compute axis-aligned bounding box from center, scale, rotation
        dx, dy = p.s * 0.5, p.s * 0.5
        cos_t, sin_t = math.cos(p.theta), math.sin(p.theta)
        corners = [
            (p.x + dx*cos_t - dy*sin_t, p.y + dx*sin_t + dy*cos_t),
            (p.x - dx*cos_t - dy*sin_t, p.y - dx*sin_t + dy*cos_t),
            (p.x - dx*cos_t + dy*sin_t, p.y - dx*sin_t - dy*cos_t),
            (p.x + dx*cos_t + dy*sin_t, p.y + dx*sin_t - dy*cos_t)
        ]
        min_x, max_x = min(c[0] for c in corners), max(c[0] for c in corners)
        min_y, max_y = min(c[1] for c in corners), max(c[1] for c in corners)
        
        # Check intersection with support of D
        intersects = False
        for r in range(int(min_y), int(max_y) + 1):
            for c in range(int(min_x), int(max_x) + 1):
                if 0 <= r < H and 0 <= c < W and D[r][c] == 1:
                    intersects = True
                    break
            if intersects: break
        p.freeze = not intersects
        
    # Step 3: Partition Canvas
    regions = []
    for r in range(n_h):
        for c in range(n_w):
            regions.append((r * H // n_h, (r + 1) * H // n_h, c * W // n_w, (c + 1) * W // n_w))
            
    # Step 4 & 5: Identify and Decay Stuck Primitives
    for j, (r_min, r_max, c_min, c_max) in enumerate(regions):
        P_j = [p for p in curr_params if r_min <= p.y < r_max and c_min <= p.x < c_max]
        if not P_j: continue
        
        # Calculate opacity
        for p in P_j:
            p.alpha = alpha_max / (1 + math.exp(-p.nu))
            
        # Identify stuck primitives
        # Sort by depth to determine ranks (higher rank = more front)
        sorted_P_j = sorted(P_j, key=lambda p: p.depth, reverse=True)
        rank_map = {p: idx + 1 for idx, p in enumerate(sorted_P_j)}
        
        scores = []
        for p in P_j:
            if p.freeze:
                scores.append((p, 0.0))
                continue
            c1 = p.s >= tau_scale * W
            c2 = p.alpha >= tau_alpha
            c3 = rank_map[p] >= zeta * len(P_j)
            is_stuck = (c1 and c2 and c3)
            score = p.s * p.alpha if is_stuck else 0.0
            scores.append((p, score))
            
        # Select top-K
        scores.sort(key=lambda x: x[1], reverse=True)
        top_k = scores[:K]
        
        # Decay opacity logits
        for p, _ in top_k:
            p.nu = eta * p.nu
            
    return curr_params
```

**Parameters:**
- $\tau_{scale}$: Threshold for large scale eligibility. Typical value: Not given in the sources. Used in condition $s_i \ge \tau_{scale} \cdot W$ [S1, unofficial].
- $\tau_\alpha$: Threshold for high opacity eligibility. Typical value: Not given in the sources. Used in condition $\alpha_i \ge \tau_\alpha$ [S1, unofficial].
- $\zeta$: Percentile threshold for front z-order. Typical value: Not given in the sources. Targets front-most strokes [S1, unofficial].
- $K$: Cap on the number of interventions (decays) per spatial region. Typical value: Not given in the sources [S1, unofficial].
- $\eta$: Decay strength factor for opacity logits. Range: $(0, 1)$. Typical value: Not given in the sources [S1, unofficial].
- $(n_h, n_w)$: Spatial grid dimensions controlling granularity. Typical value: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Stuck Primitives:** If large, opaque, front-ordered primitives are not decayed, they can "get stuck" at the previous frame's state, blocking gradients to other primitives and suppressing local detail in changing regions [S1, unofficial].
- **Static Region Drift:** Without freezing, primitives in static regions may undergo unintended edits due to noise or minor mismatches, triggering compensatory updates in neighbors and causing flicker [S1, unofficial].
- **Canvas Background:** If a target region shares the same color as the canvas background, primitives may fail to splat properly [S1, unofficial]. An optional mechanism sets the canvas background to uniform noise $b(x,y) \sim U[0,1]^3$ to enforce primitive placement [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The heuristics are lightweight and add negligible overhead compared to the rendering and optimization steps [S1, unofficial].
- **Memory Complexity:** Adds minimal memory overhead for storing the difference mask and freeze flags [S1, unofficial].
- **Performance:** Removing stuck primitives improved PSNR from 29.26 dB to 29.58 dB in a specific example [S1, unofficial]. Enabling all three heuristics (warm-start, remove stuck, freeze unchanged) reduced temporal flicker (tLP) from $7.41 \pm 8.89$ to $1.84 \pm 1.19$ [S1, unofficial]. Per-frame PSNR increased from $24.19 \pm 2.36$ to $24.38 \pm 2.23$ [S1, unofficial]. SSIM increased from $0.616 \pm 0.106$ to $0.630 \pm 0.069$ [S1, unofficial].
- **Strengths:** Balances per-frame fidelity and temporal anti-flicker effectively [S1, unofficial]. Prevents "stuck" primitives from suppressing detail and prevents flicker in static regions [S1, unofficial].
- **Limitations:** Improvements in flicker suppression can trade off with per-frame fidelity if not balanced correctly [S1, unofficial]. Using all heuristics targets a balanced solution rather than maximizing either metric alone [S1, unofficial].

## Background
- **Origin:** The method is part of the DiffBMP (Differentiable Rendering with Bitmap Primitives) framework [S1, unofficial].
- **History:** It extends the DiffBMP method to handle dynamic content (videos) by adapting sequential optimization techniques from 3D Gaussian Splatting (3DGS) [32] [S1, unofficial]. The heuristics were introduced to address specific failure modes observed in sequential optimization of bitmap primitives [S1, unofficial].
- **Usage:** Used in dynamic video rendering and spatially constrained rendering applications [S1, unofficial].

## Sources
[S1] DiffBMP: Differentiable Rendering with Bitmap Primitives, https://doi.org/10.48550/arXiv.2602.22625, fetched 2026-10-27 (unofficial)
