# ParetoGS Continuous-Budget Decoding

Also called: ParetoGS budget decoding, ParetoGS residual atlas encoding

## Overview
ParetoGS Continuous-Budget Decoding is a runtime procedure that returns parameters for exactly $K$ Gaussians at any valid integer budget by interpolating between nested adapted anchors using a compressed residual atlas and calibrated exponents [S1, unofficial]. It solves the problem of serving variable-resolution 3D Gaussian Splatting models without storing multiple full-resolution copies, enabling smooth quality scaling from sparse to dense representations [S1, unofficial]. Unlike static quantization methods that fix precision for all Gaussians, this method dynamically selects which Gaussians to include and how to blend their attributes based on a continuous budget parameter, distinguishing it from sibling methods like [Codebook Quantization](23296-codebook-quantization.md) which rely on fixed codebooks [S1, unofficial].

## How it works
The method operates in two phases: offline calibration/encoding and runtime decoding [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   A set of nested adapted anchors (from smallest to largest) and the Full model ($N$ Gaussians) [S1, unofficial].
*   The global nested ordering of Gaussian IDs [S1, unofficial].
*   Compressed residual atlas data [S1, unofficial].
*   Interval exponents $(p, q)$ for each anchor pair [S1, unofficial].
*   Target budget $K$ (integer, $1 \le K \le N$) [S1, unofficial].

**Outputs:**
*   Parameters for exactly $K$ Gaussians: position, log scale, quaternion, opacity logit, DC color, and higher-order SH coefficients [S1, unofficial].

### Data Structures
*   **Global Nested Ordering:** A permutation of Gaussian IDs derived from concatenating entry sequences of anchor contractions. Full-model parameters are reordered to match this sequence [S1, unofficial].
*   **Residual Atlas:** Stores residuals of non-full anchors relative to the Full model.
    *   **Layout:** Stacked by member layer and parameter field [S1, unofficial].
    *   **Fields:** Position, log scale, quaternion, opacity logit, DC color, higher-order SH coefficients (59 scalar components per Gaussian at SH degree 3) [S1, unofficial].
    *   **Quantization:** Symmetric INT8 quantization applied to channels within blocks of 64 Gaussian rows [S1, unofficial].
    *   **Precision:** Quantization scales, anchor combination coefficients, and SH channel bases are stored in FP16 [S1, unofficial].
*   **Interval Exponents:** For each neighboring anchor pair, a pair of exponents $(p, q)$ is stored for each of the three intervals defined by budgets $t \in \{0.25, 0.5, 0.75\}$ [S1, unofficial].
*   **Runtime Cache:** By default, caches the two most recently used endpoints (anchor states) [S1, unofficial].

### Steps

1.  **Construct Global Nested Ordering:**
    *   For each contraction from an upper anchor $U$ to a lower anchor $L$, record the IDs of deleted Gaussians [S1, unofficial].
    *   Reverse each deletion trace to determine the order in which members enter as budget increases [S1, unofficial].
    *   Concatenate these entry sequences starting from the smallest anchor to form the global nested ordering [S1, unofficial].
    *   Reorder full-model parameters and align anchors by ID according to this ordering [S1, unofficial].

2.  **Compute Residuals:**
    *   Compute residuals of non-full anchors relative to the Full model in raw parameter coordinates [S1, unofficial].

3.  **Compress Residual Atlas:**
    *   Convert non-full anchor residuals to FP16 [S1, unofficial].
    *   Stack residuals by member layer and parameter field [S1, unofficial].
    *   Perform orthogonal decomposition along the anchor-state dimension for each layer [S1, unofficial].
    *   **Rank Constraints:**
        *   Retain all available components along the state dimension (maximum rank 10) [S1, unofficial].
        *   For the 45 higher-order SH channels, use a rank-36 channel subspace. Decoding outputs all 45 channels [S1, unofficial].
    *   **Quantization:**
        *   Apply symmetric INT8 quantization independently to each channel within blocks of 64 Gaussian rows [S1, unofficial].
        *   For a block $b$ and channel $c$, let $x_{i,c}$ be the value for Gaussian $i$. Compute scale $s_{b,c}$ and quantized value $q_{i,c}$:
          $$ s_{b,c} = \frac{\max_{i \in b} |x_{i,c}|}{127} $$
          $$ q_{i,c} = \text{clip}\left( \text{round}\left( \frac{x_{i,c}}{s_{b,c}} \right), -127, 127 \right) $$
          $$ \hat{x}_{i,c} = q_{i,c} s_{b,c} $$
        *   If a block is all-zero, use scale $s_{b,c} = 1$ [S1, unofficial].

4.  **Calibrate Interval Exponents:**
    *   For each neighboring anchor pair, enumerate shared-state exponent $p$ and entering-member gate exponent $q$ from predefined sets:
        $$ P = \{0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6\} $$
        $$ Q = \{0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3\} $$
    *   Select up to ten training views (midpoints from equally partitioned intervals of the training-camera list).
    *   For each interval defined by rounded budgets $t \in \{0.25, 0.5, 0.75\}$, evaluate all 72 $(p, q)$ pairs.
    *   Let $\ell_{v,h}$ be the reconstruction loss for view $v$ at the lower endpoint ($h=0$), three intermediate budgets ($h=1,2,3$), and upper endpoint ($h=4$). Let $t_h$ be the normalized progress.
    *   Compute metrics for each view $v$:
        $$ d_{v,h} = \frac{1}{3} \sum_{k=1}^{3} \frac{\ell_{v,k} - \ell_{v,k+1}}{t_{k+1} - t_k} $$
        $$ s_v = \frac{1}{3} \sum_{h=0}^{3} |d_{v,h} - (\ell_{v,0} - \ell_{v,4})| $$
        $$ m_v = \frac{1}{4} \sum_{h=0}^{3} \max(-d_{v,h}, 0) $$
    *   Define $Q^+(S)$ as the mean of the largest $\lceil V/4 \rceil$ values in set $S$.
    *   Calculate objective $J(p, q)$:
        $$ J(p, q) = \frac{1}{3V} \sum_{v=1}^{V} \sum_{h=1}^{3} \ell_{v,h} + Q^+(\{m_v\}) + 0.25 Q^+(\{s_v\}) $$
    *   Store the minimizing $(p, q)$ for each interval. Exact ties favor larger $p$, then larger $q$.
    *   **Constraint:** Calibration uses FP16 anchor states, does not update Gaussian parameters, and uses no test views [S1, unofficial].

5.  **Runtime Decoding (for budget $K$):**
    *   If $K=N$, return Full model parameters.
    *   If $K$ matches an exact anchor, restore that anchor directly.
    *   Otherwise, identify the two bounding anchors $L$ (lower) and $U$ (upper) such that $K$ falls between their sizes.
    *   **Shared Members:** For Gaussians present in both $L$ and $U$, interpolate their parameters in raw coordinates using the shared-state exponent $p$ associated with the interval. (Note: The exact interpolation formula corresponds to Equation (4) in the source, which is not provided; standard linear interpolation is typically used [G]).
    *   **Entering Members:** For Gaussians present in $U$ but not $L$ (entering members):
        *   Use their state from $U$.
        *   Multiply their activated opacity by $t^q$, where $t$ is the normalized progress of $K$ within the interval.
        *   Clip the scaled opacity to $[10^{-6}, 1 - 10^{-6}]$.
        *   Convert the clipped opacity back to a logit.
    *   Output the standard $K$-Gaussian parameters [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def decode_pareto_gs(K, full_model, anchors, ordering, atlas, exponents):
    """
    Decode ParetoGS parameters for budget K.
    
    Args:
        K: Target number of Gaussians.
        full_model: Dict of parameters for N Gaussians, ordered by 'ordering'.
        anchors: List of dicts, each containing parameters for a subset of Gaussians.
                 Ordered by size (smallest to largest).
        ordering: List of Gaussian IDs defining the global nested order.
        atlas: Compressed residual data (decompressed to FP16 residuals).
        exponents: Dict mapping (anchor_index_lower, anchor_index_upper, interval_index) -> (p, q).
        
    Returns:
        Parameters for K Gaussians.
    """
    N = len(ordering)
    
    # Case 1: Full budget
    if K == N:
        return full_model
    
    # Case 2: Exact anchor match
    for i, anchor in enumerate(anchors):
        if len(anchor) == K:
            return anchor # Restore exact anchor directly from cache/atlas
            
    # Case 3: Interpolation between bounding anchors
    L_idx, U_idx = -1, -1
    for i in range(len(anchors) - 1):
        if len(anchors[i]) < K <= len(anchors[i+1]):
            L_idx, U_idx = i, i + 1
            break
            
    if L_idx == -1:
        raise ValueError("K is out of range or matches an exact anchor")

    L = anchors[L_idx]
    U = anchors[U_idx]
    
    # Calculate normalized progress t within [L, U]
    t = (K - len(L)) / (len(U) - len(L))
    
    # Determine interval index for exponent lookup (0 for [0, 0.25], 1 for [0.25, 0.5], etc.)
    # The paper specifies intervals at t in {0.25, 0.5, 0.75}.
    interval_idx = min(int(t * 4), 3)
    p, q = exponents[(L_idx, U_idx, interval_idx)]
    
    L_ids = set(L['ids'])
    U_ids = set(U['ids'])
    shared_ids = L_ids & U_ids
    entering_ids = U_ids - L_ids
    
    # Interpolate shared members in raw coordinates
    # Equation (4) from source is not provided; standard linear interpolation applied [G]
    shared_params = {}
    for field in ['position', 'log_scale', 'quaternion', 'opacity_logit', 'dc_color', 'sh_coeffs']:
        shared_params[field] = (1 - t) * L[field] + t * U[field]
        
    # Process entering members
    entering_params = {}
    for field in ['position', 'log_scale', 'quaternion', 'dc_color', 'sh_coeffs']:
        entering_params[field] = U[field]
        
    # Handle opacity for entering members
    entering_opacity = sigmoid(U['opacity_logit'])
    entering_opacity = np.clip(entering_opacity * (t ** q), 1e-6, 1 - 1e-6)
    entering_params['opacity_logit'] = logit(entering_opacity)
    
    # Combine into final K Gaussians following global ordering
    final_params = {}
    for field in ['position', 'log_scale', 'quaternion', 'opacity_logit', 'dc_color', 'sh_coeffs']:
        final_params[field] = np.zeros((K, get_dim(field)))
        
    current_idx = 0
    for gid in ordering:
        if gid in shared_ids:
            for field in final_params:
                final_params[field][current_idx] = shared_params[field][gid]
            current_idx += 1
        elif gid in entering_ids:
            for field in final_params:
                final_params[field][current_idx] = entering_params[field][gid]
            current_idx += 1
        # else: Gaussian not in budget, skip
            
    return final_params

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def logit(x):
    return np.log(x / (1 - x))

def get_dim(field):
    dims = {'position': 3, 'log_scale': 3, 'quaternion': 4, 'opacity_logit': 1, 'dc_color': 3, 'sh_coeffs': 45}
    return dims.get(field, 0)
```

### Parameters
*   **Scalar components per Gaussian:** 59 at SH degree 3 (position, log scale, quaternion, opacity logit, DC color, higher-order SH coefficients) [S1, unofficial].
*   **Quantization block size:** 64 Gaussian rows per channel [S1, unofficial].
*   **All-zero block scale fallback:** 1 [S1, unofficial].
*   **Precision for quantization scales, anchor combination coefficients, and SH channel bases:** FP16 [S1, unofficial].
*   **Image loss composition:** $0.8 \text{L1} + 0.2 (1 - \text{SSIM})$ [S1, unofficial].
*   **Opacity clip range:** $[10^{-6}, 1 - 10^{-6}]$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Calibration Overfitting:** Calibration must not update Gaussian parameters or use test views to avoid overfitting and ensure deployment stability [S1, unofficial].
*   **No Per-Gaussian Progress Correction:** Only interval-level exponents are cached; no per-Gaussian progress correction is stored [S1, unofficial].
*   **Precision:** Quantization scales and coefficients are FP16, which may introduce small errors in high-precision requirements [S1, unofficial].
*   **Boundary Conditions:** If $K$ is outside the range of anchor sizes, the method fails. The method assumes $K$ is an integer within $[1, N]$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Runtime decoding is $O(K)$ for parameter reconstruction, assuming anchor lookup and interpolation are constant time or logarithmic with respect to the number of anchors. Calibration is $O(V \cdot |P| \cdot |Q| \cdot \text{loss\_computation})$, where $V$ is the number of views (up to 10), $|P|=9$, $|Q|=8$.
*   **Memory Complexity:** The compressed residual atlas size is reduced by the rank constraints (state rank 10, SH rank 36) and INT8 quantization. The storage is significantly less than storing multiple full models.
*   **Measured Performance:** The paper provides per-scene PSNR results at various retention ratios, showing high-quality continuous budget scaling [S1, unofficial].
*   **Strengths:** Smooth quality scaling, reduced storage compared to multiple full models, efficient runtime decoding.
*   **Limitations:** Requires offline calibration, which may be sensitive to the selected views. The rank constraints may lose some high-frequency details.
*   **When to use:** When variable-resolution rendering is required, and storage/bandwidth is a constraint.
*   **When not to use:** When fixed high-quality rendering is sufficient, or when offline calibration time is prohibitive.

## Background
ParetoGS was introduced in the paper "ParetoGS: High-Quality Continuous-Budget 3D Gaussian Splatting with Sparse Adapted Anchors" [S1, unofficial]. The method builds on the principles of 3D Gaussian Splatting and extends them with a continuous-budget decoding mechanism. It addresses the limitations of static compression methods by allowing dynamic adjustment of the Gaussian count and quality.

## Sources
[S1] ParetoGS: High-Quality Continuous-Budget 3D Gaussian Splatting with Sparse Adapted Anchors, https://arxiv.org/abs/2610.34235, fetched 2026-10-29 (unofficial)
