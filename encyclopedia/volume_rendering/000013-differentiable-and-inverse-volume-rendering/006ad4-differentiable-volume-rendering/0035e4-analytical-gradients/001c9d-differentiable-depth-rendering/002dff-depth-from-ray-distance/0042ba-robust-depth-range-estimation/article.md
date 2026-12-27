# Robust Depth-Range Estimation

Also called: Robust Clipped Depth Range Estimation

## Overview
Estimates a robust clipped depth range $[z_{min}, z_{max}]$ for binning by sampling visible Gaussians, applying a near-depth shift, and selecting percentiles via exact order statistics [S1]. It sets itself apart from siblings like [Expected Term Rendering](5952-expected-term-rendering.md) and [Sigma-Threshold Depth Rendering](5955-sigma-threshold-depth-rendering.md) by using exact order statistics (kthvalue) instead of histogram approximations for percentile selection, ensuring precise bin boundaries for tile-local depth binning [S1].

## How it works
**Inputs:**
- Projected depths $z_c$ from visible Gaussians or emitted flat ids [S1].
- Gaussian maximum projected scales $s_{max}$ [S1].
- Near plane $z_{near}$ and far plane $z_{far}$ [S1].
- Sample count $S = 8192$ [S1].
- Near-depth shift parameters $\alpha = 1.0$, $\gamma = 0.25$ [S1].
- Percentiles $p_{lo} = 1.0$, $p_{hi} = 99.0$ [S1].
- Padding fraction $f_{pad} = 0.05$ [S1].
- Numerical floor $\epsilon = 10^{-4}$ [S1].

**Outputs:**
- Robust clipped range $[z_{min}, z_{max}]$ [S1].

**Data Structures:**
- List of sampled depth candidates $Z_{cand}$, size up to $S$ [S1].

**Steps:**
1. Sample up to $S$ depth candidates $z_c$ from visible Gaussians or emitted flat ids [S1].
2. If near-depth mode is enabled (default):
   - For each candidate $z_c$, compute the key:
     $$ z_{key} = z_c - \min(\alpha \cdot s_{max}, \gamma \cdot z_c) $$
     where $s_{max}$ is the Gaussian's maximum projected scale [S1].
3. Discard candidates where $z_{key} \le 0$ [S1].
4. Clamp remaining $z_{key}$ values to $[z_{near}, z_{far}]$ and enforce floor $\epsilon$ (i.e., $z_{key} = \max(\epsilon, \min(z_{far}, \max(z_{near}, z_{key})))$) [S1].
5. Select the exact $p_{lo}$ and $p_{hi}$ percentile values of the sampled candidates via order statistics (kthvalue) to obtain $[z_{lo}, z_{hi}]$ [S1].
6. Calculate span:
   $$ \text{span} = \max(z_{hi} - z_{lo}, 10^{-6}) $$
7. Calculate final range:
   $$ z_{min} = \max(z_{near}, z_{lo} - f_{pad} \cdot \text{span}) $$
   $$ z_{max} = \min(z_{far}, z_{hi} + f_{pad} \cdot \text{span}) $$
8. Return $[z_{min}, z_{max}]$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def robust_depth_range_estimation(projected_depths, gaussian_scales, z_near, z_far, 
                                  S=8192, alpha=1.0, gamma=0.25, p_lo=1.0, p_hi=99.0, 
                                  f_pad=0.05, epsilon=1e-4, near_depth_mode=True):
    # Step 1: Sample up to S candidates [G]
    num_samples = min(len(projected_depths), S)
    sampled_depths = projected_depths[:num_samples]
    sampled_scales = gaussian_scales[:num_samples]
    
    z_keys = []
    
    # Step 2 & 3: Near-depth shift and discard [S1]
    for z_c, s_max in zip(sampled_depths, sampled_scales):
        if near_depth_mode:
            z_key = z_c - min(alpha * s_max, gamma * z_c)
        else:
            z_key = z_c
            
        if z_key <= 0:
            continue
            
        # Step 4: Clamp to planes and epsilon [S1]
        z_key = max(epsilon, min(z_far, max(z_near, z_key)))
        z_keys.append(z_key)
        
    # Step 5: Percentile selection via order statistics [S1]
    if not z_keys:
        return [z_near, z_far] # [G]
        
    z_keys.sort()
    n = len(z_keys)
    
    # Exact order statistics (nearest-rank indexing for kthvalue) [G]
    idx_lo = int((p_lo / 100.0) * (n - 1))
    idx_hi = int((p_hi / 100.0) * (n - 1))
    
    z_lo = z_keys[idx_lo]
    z_hi = z_keys[idx_hi]
    
    # Step 6: Span [S1]
    span = max(z_hi - z_lo, 1e-6)
    
    # Step 7: Final range [S1]
    z_min = max(z_near, z_lo - f_pad * span)
    z_max = min(z_far, z_hi + f_pad * span)
    
    return [z_min, z_max]
```

**Parameters:**
- $S = 8192$: Maximum number of depth candidates sampled from visible Gaussians or emitted flat ids [S1].
- $\alpha = 1.0, \gamma = 0.25$: Near-depth shift parameters [S1].
- $p_{lo} = 1.0, p_{hi} = 99.0$: Percentiles for robust range estimation [S1].
- $f_{pad} = 0.05$: Padding fraction (5% of clipped span) added to the percentile range [S1].
- $\epsilon = 10^{-4}$: Numerical floor for depth values [S1].

**Pitfalls:**
- The near-depth shift is used only to form the binning key; it does not change the projected Gaussian attributes or the alpha-compositing equations used by the raster kernel [S1].
- Precision issues may arise if $z_{hi} - z_{lo}$ is very small; the span is clamped to $10^{-6}$ [S1].
- Degenerate input (no visible Gaussians or all $z_{key} \le 0$) requires handling, typically falling back to default near/far planes [G].

## Subtopics

### TileGS Forward Path
Estimates robust depth range $[z_{min}, z_{max}]$ using Algorithm 2, builds a tile-bin-major pair stream and bin offsets using Algorithm 3, applies selected exact repair by sorting selected tile/bin segments using Algorithm 4, rasterizes the repaired tile-bin-major stream using the binned traversal procedure, and returns the rendered image [S1]. This variant integrates the depth estimation into a full tile-local binning rasterization pipeline [S1].

### Probabilistic Depth Range Estimation
A method to determine the depth search range for plane-sweep MVS by using quantiles of sparse BA points to tolerate noise while focusing on probable scene volume [S2, unofficial]. It projects sparse BA points for the target frame, calculates 5% and 95% depth quantiles ($q_{0.05}, q_{0.95}$), and sets the search range to $[q_{0.05} \cdot 0.5, q_{0.95} \cdot 1.5]$ [S2, unofficial]. This variant is designed for mobile MVS budgets and differs from the Gaussian-specific approach by using BA points and a fixed quantile-based expansion [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by sampling $S$ candidates and sorting them for order statistics, $O(S \log S)$ or $O(S)$ with selection algorithms [G].
- **Memory Complexity:** $O(S)$ to store sampled candidates [G].
- **Performance:** Uses exact order statistics instead of histogram approximation, providing precise bin boundaries [S1].
- **Strengths:** Robust to outliers due to percentile selection; near-depth shift improves binning for close objects [S1].
- **Limitations:** Requires sampling visible Gaussians; performance depends on $S$ [S1].
- **When to use:** When precise depth binning is required for tile-local rasterization, especially in Gaussian Splatting contexts [S1].
- **When not to use:** For MVS tasks where sparse BA points are available and mobile compute is constrained (use Probabilistic variant) [S2, unofficial].

## Background
Originated in the TileGS paper for tile-local depth binning in Gaussian Splatting rasterization [S1]. The method was developed to address the need for efficient and robust depth range estimation for binning visible Gaussians in tile-based rasterization [S1]. It is used in the TileGS forward path [S1]. The Probabilistic variant was introduced in PocketGS for on-device MVS [S2, unofficial].

## Sources
[S1] TileGS: Tile-Local Depth Binning for Gaussian Splatting Rasterization, https://doi.org/10.2312/pg.20261013, fetched 2026-10-29
[S2] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
