# Static-Dynamic Depth Sorting with Exact Reuse Certificate

Also called: Depth Travel Bound reuse, Depth-Order Certificate, Mobile-4DGS sorting, Static-Dynamic separation sorting, Two-Stream Depth Order

## Overview
Static-Dynamic Depth Sorting with Exact Reuse Certificate is a rendering optimization for 4D Gaussian Splatting that reduces computational overhead during playback by selectively reusing previously committed depth orders [S1, unofficial]. It solves the problem of expensive per-frame re-projection, sorting, merging, and index-buffer updates by separating Gaussians into static and dynamic sets, caching the static depth order, and verifying the validity of the global draw list using a closed-form depth-motion bound [S1, unofficial]. It sets itself apart from its parent [Temporal Coherence Heuristic for Gaussian Sorting](7339-temporal-coherence-heuristic-for-gaussian-sorting.md) by providing a mathematically exact certificate for reuse (or a bounded budget-based relaxation) rather than relying solely on heuristic temporal coherence, thereby guaranteeing visual consistency for reused frames [S1, unofficial].

## How it works
The method operates on a binary partition of Gaussians into a static set $S$ and a dynamic set $D$, where $g_i=0$ for $i \in S$ and $g_i=1$ for $i \in D$ [S1, unofficial].

**Inputs and Outputs**
*   **Inputs:** Committed draw list $\pi_c$, its commit time $t_c$, streams $S$ and $D$, precomputed bounds $V, A, t'_{\min}, t'_{\max}$, mean Gaussian radius $\bar{s}$, budget tolerance $r$, current time $t$, and camera parameters (depth row $n$, depth range $[z_{\min}, z_{\max}]$) [S1, unofficial].
*   **Outputs:** A draw list $\pi$ (either reused $\pi_c$ or newly computed) and a status flag indicating reuse or commit [S1, unofficial].

**Data Structures**
*   **Static Cache:** Stores the sorted indices of $S$ for a fixed camera configuration [S1, unofficial].
*   **Global Bounds:** Scalars $V = \max_{i \in D} \|v_i\|_2$, $A = \max_{i \in D} \|a_i\|_2$, $t'_{\min} = \min_{i \in D} t'_i$, $t'_{\max} = \max_{i \in D} t'_i$ [S1, unofficial].
*   **Committed List $\pi_c$:** Array of $N$ indices representing the sorted order at $t_c$ [S1, unofficial].

**Algorithm Steps**

1.  **Check Camera Change:** If the camera depth mapping ($n$ or $[z_{\min}, z_{\max}]$) has changed since $t_c$:
    *   Invalidate static cache [S1, unofficial].
    *   Re-project and sort $S$ (refresh static cache) [S1, unofficial].
    *   Re-project and sort $D$ [S1, unofficial].
    *   Merge streams $S$ and $D$ to produce $\pi$ [S1, unofficial].
    *   Update $\pi_c \leftarrow \pi$, $t_c \leftarrow t$ [S1, unofficial].
    *   Recompute $g_{\min}$ if $r=0$ [S1, unofficial].
    *   Return $\pi$ and commit status [S1, unofficial].

2.  **Compute Motion Bound:** Calculate the maximum quantized key shift $M(t)$ for dynamic Gaussians:
    *   Compute temporal offset bound: $\tau(t) = \max(|t - t'_{\min}|, |t - t'_{\max}|)$ [S1, unofficial].
    *   Compute depth motion bound: $\Delta z(t) = |t - t_c| \|n\|_2 \times V + \frac{1}{2} A (\tau(t) + \tau(t_c))$ [S1, unofficial].
    *   Compute quantized bound: $M(t) = \kappa \Delta z(t)$, where $\kappa = \frac{B-1}{z_{\max}-z_{\min}}$ and $B=2^{16}$ [S1, unofficial].

3.  **Evaluate Reuse Certificate:**
    *   **Case $r=0$ (Exact):** Identify relevant neighboring pairs in $\pi_c$: $K_c = \{k : \pi_c(k) \in D \text{ or } \pi_c(k+1) \in D\}$ [S1, unofficial]. Compute $g_{\min} = \min_{k \in K_c} (q_{\pi_c(k+1)}(t_c) - q_{\pi_c(k)}(t_c))$ [S1, unofficial]. If $2M(t) < g_{\min}$, acknowledge reuse [S1, unofficial]. If $g_{\min}=0$ (tie), reject reuse [S1, unofficial].
    *   **Case $r>0$ (Budget):** If $M(t) \leq \lceil \kappa r \bar{s} \|n\|_2 \rceil$, acknowledge reuse [S1, unofficial]. This allows small local ordering changes [S1, unofficial].

4.  **Handle Reuse or Commit:**
    *   **Reuse:** Worker keeps $\pi_c$, performs no re-projection/sort/merge, returns O(1) acknowledgement [S1, unofficial]. Main thread skips index upload [S1, unofficial].
    *   **Commit:** Re-project and sort $D$ only (static cache is valid) [S1, unofficial]. Merge $S$ and $D$ to produce $\pi$ [S1, unofficial]. Update $\pi_c \leftarrow \pi$, $t_c \leftarrow t$ [S1, unofficial]. Recompute $g_{\min}$ if $r=0$ [S1, unofficial]. Return $\pi$ and commit status [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_depth_order_reuse(pi_c, t_c, S, D, V, A, t_min, t_max, s_bar, r, t, n, z_min, z_max, B,
                               q, pi_s_cache, n_prev, z_min_prev, z_max_prev, g_min):
    """
    Adaptive depth-order reuse for 4D Gaussian Splatting.
    q: precomputed and clipped quantized keys array of size N
    D: set of dynamic Gaussian indices
    """
    # 1. Check camera change
    if n != n_prev or z_min != z_min_prev or z_max != z_max_prev:
        pi_s_cache = sorted(S, key=lambda i: (q[i], i))
        pi_d = sorted(D, key=lambda i: (q[i], i))
        pi = merge_streams(pi_s_cache, pi_d, q)
        pi_c = pi
        t_c = t
        if r == 0:
            g_min = compute_g_min(pi_c, D, q)
        return pi, False

    # 2. Compute motion bound
    tau_t = max(abs(t - t_min), abs(t - t_max))
    tau_tc = max(abs(t_c - t_min), abs(t_c - t_max))
    delta_z = abs(t - t_c) * math.sqrt(sum(x**2 for x in n)) * V + 0.5 * A * (tau_t + tau_tc)
    kappa = (B - 1) / (z_max - z_min)
    M = kappa * delta_z

    # 3. Evaluate reuse certificate
    if r == 0:
        if 2 * M < g_min:
            return pi_c, True
        else:
            pi_d = sorted(D, key=lambda i: (q[i], i))
            pi = merge_streams(pi_s_cache, pi_d, q)
            pi_c = pi
            t_c = t
            g_min = compute_g_min(pi_c, D, q)
            return pi, False
    elif r > 0:
        threshold = math.ceil(kappa * r * s_bar * math.sqrt(sum(x**2 for x in n)))
        if M <= threshold:
            return pi_c, True
        else:
            pi_d = sorted(D, key=lambda i: (q[i], i))
            pi = merge_streams(pi_s_cache, pi_d, q)
            pi_c = pi
            t_c = t
            return pi, False

def merge_streams(pi_s, pi_d, q):
    """Standard two-pointer merge using (key, index) tuples."""
    result = []
    i, j = 0, 0
    while i < len(pi_s) and j < len(pi_d):
        key_s = (q[pi_s[i]], pi_s[i])
        key_d = (q[pi_d[j]], pi_d[j])
        if key_s <= key_d:
            result.append(pi_s[i])
            i += 1
        else:
            result.append(pi_d[j])
            j += 1
    result.extend(pi_s[i:])
    result.extend(pi_d[j:])
    return result

def compute_g_min(pi_c, D, q):
    """Compute minimum depth-key gap between relevant neighbors."""
    g_min = float('inf')
    for k in range(len(pi_c) - 1):
        idx_curr = pi_c[k]
        idx_next = pi_c[k+1]
        if idx_curr in D or idx_next in D:
            gap = q[idx_next] - q[idx_curr]
            if gap < g_min:
                g_min = gap
    return g_min
```

**Parameters**
*   $B = 2^{16}$: Number of quantization bins [S1, unofficial].
*   $r$: Tolerance parameter. Default $0.5$ (mean radii) [S1, unofficial]. $r=0$ for exact certificate.
*   $\bar{s}$: Mean Gaussian radius, computed once from decoded scales [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Ties:** If two relevant Gaussians share the same key, $g_{\min}=0$, and exact reuse is conservatively rejected [S1, unofficial].
*   **Camera Change:** If $n$ or $[z_{\min}, z_{\max}]$ changes, the static cache is invalidated, requiring full recomputation [S1, unofficial].
*   **Precision:** The certificate guarantees exact reuse only for the 16-bit quantized ordering [S1, unofficial].

## Subtopics

### Adaptive Depth-Order Reuse
An algorithm that determines if the previously computed global draw list can be reused for a playback frame, avoiding re-sorting [S1, unofficial]. It extends the basic certificate by supporting a "budget branch" ($r>0$) that allows small local ordering changes relative to the mean Gaussian radius, providing a practical relaxation for dense scenes where the exact certificate might be too conservative [S1, unofficial]. It is chosen when visual quality can tolerate minor depth-order swaps within overlapping footprints, whereas the exact mode ($r=0$) is chosen for strict consistency [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Reused frame cost is O(1) for certificate computation on the worker and O(1) communication [S1, unofficial]. Committed frame cost is O(N+B) for projection/sort/merge on the worker and O(N) for index upload on the main thread [S1, unofficial].
*   **Memory Complexity:** Requires storage for the committed draw list ($4N$ bytes) and precomputed bounds (constant space) [S1, unofficial]. The counting-sort scratch space ($B=2^{16}$) is reused across frames [S1, unofficial].
*   **Performance:** On mobile devices, this method substantially reduces rendering overhead by skipping re-projection, sorting, merging, and index uploads for frames that pass the certificate [S1, unofficial].
*   **Strengths:** Eliminates redundant computation for static scenes and reduces load for dynamic scenes by bounding motion [S1, unofficial].
*   **Limitations:** The exact certificate can be conservative in dense scenes with small depth-key gaps [S1, unofficial]. The budget branch may allow minor visual artifacts due to local ordering changes [S1, unofficial].

## Background
The method was introduced in Mobile-4DGS, a framework for unified static-dynamic real-time mobile Gaussian Splatting [S1, unofficial]. It builds on the binary static-dynamic partition learned during optimization, enabling continuous-time modeling without runtime deformation networks [S1, unofficial]. The Depth-Order Certificate (DOC) leverages this partition to cache static depth orders and bound dynamic motion, enabling real-time 3D and 4D Gaussian Splatting on mobile devices [S1, unofficial].

## Sources
[S1] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
