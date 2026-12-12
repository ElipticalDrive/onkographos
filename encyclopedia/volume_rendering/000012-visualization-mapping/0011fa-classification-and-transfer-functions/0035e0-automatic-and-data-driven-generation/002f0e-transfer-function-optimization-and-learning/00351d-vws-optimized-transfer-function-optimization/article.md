# VWS-optimized Transfer Function Optimization

Also called: Automated feature optimization, VWS-Based Transfer Function Optimization, VWS-optimization, Visibility distribution optimization, Visibility-Weighted Saliency Optimization

## Overview
VWS-optimized Transfer Function Optimization is an iterative method that automatically adjusts the opacity values of a transfer function to match a user-specified target distribution of Visibility-Weighted Saliency (VWS) across distinct features in a volume dataset [S1]. It solves the problem that the relationship between opacity parameters and feature visibility is non-linear due to view-dependent occlusion, making manual tuning difficult [S1]. Unlike [Voxel-based Transfer Function Optimization](3259-voxel-based-transfer-function-optimization.md) which may optimize per-voxel or local properties, this method operates on global feature conspicuity defined by histogram ranges, using VWS as the objective measure to balance visual saliency and occlusion [S1].

## How it works
**Inputs:**
1.  **Volume Data:** A 3D scalar field $V$.
2.  **Initial Transfer Function (TF):** Defined by a color map (invariant during optimization) and an initial opacity function [S1].
3.  **Target VWS Distribution:** A set $\{t_1, t_2, \dots, t_n\}$ where $t_i$ is the user-defined target importance (conspicuity) for feature $i$, and $\sum_{i=1}^n t_i = 1$ [S1]. If not explicitly specified, the target is assumed to be proportional to the peak opacities of the input transfer function [S1].
4.  **Parameters:**
    *   Step size: $0.05$ [S1].
    *   Convergence threshold: $0.001$ [S1].
    *   Number of features: $n$ (typically small, e.g., 3) [S1].

**Outputs:**
*   **Optimized Transfer Function:** The same color map as input, but with adjusted opacity values for the peak control points of each feature range [S1].

**Data Structures:**
*   **Feature Definition:** Each feature $i$ is a subset of voxel values $U_i \subseteq V$ [S1]. In the TF, this corresponds to a specific interval of scalar values [S1].
*   **Visibility Field:** A field representing the visibility of each voxel, accounting for view-dependent occlusion [S1]. The source notes that this computation is expensive and performed in each iteration [S1].
*   **VWS Score ($W_i$):** A scalar value representing the visibility-weighted saliency of feature $i$ for a given TF configuration [S1].

**Algorithm:**
The optimization iteratively adjusts the opacity values of the peak control points of the features to minimize the objective function $F$ [S1].

1.  **Compute VWS Scores:** For the current transfer function, compute the VWS score $W_i$ for each feature $i$ [S1]. The VWS of feature $U$ with respect to appearance attribute $O$ (opacity) is defined as [S1]:
    $$ W(O, U, \sigma) = \frac{\sum_{j \in U} v_j L(O, j, \sigma)}{\sum_{j \in U} v_j} $$
    Where:
    *   $v_j$ is the visibility weight of voxel $j$ (derived from the visibility field) [S1].
    *   $L(O, j, \sigma)$ is the local saliency or contribution of voxel $j$ given the opacity $O$ and scale $\sigma$ [S1].
2.  **Compute Objective Function:** Calculate the mean square error between the computed VWS scores $W_i$ and the target importance $t_i$:
    $$ F = \frac{1}{n} \sum_{i=1}^{n} (W_i - t_i)^2 $$
3.  **Check Convergence:** If $F < 0.001$, stop and return the current transfer function [S1].
4.  **Update Opacity:** Adjust the opacity values of the peak control points of the features [S1]. The source compares three strategies:
    *   **Gradient Descent:** Uses a fixed step size [S1].
    *   **Line Search (Sequential):** Adaptive step size, converges faster than gradient descent [S1].
    *   **Line Search (Parallel):** Runs on multiple CPU threads (e.g., 4), taking about half the time of sequential line search for the same number of steps [S1].
5.  **Repeat:** Go to Step 1.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def copy_tf(tf):
    """Returns a deep copy of the transfer function dictionary."""
    return {k: (v[:] if isinstance(v, list) else v) for k, v in tf.items()}

def define_features(volume, tf):
    # [G] The source does not specify the exact binning algorithm.
    # Assumes tf contains 'ranges' as list of (min, max) tuples.
    return tf.get('ranges', [])

def compute_visibility_field(volume, tf):
    # [G] The source does not provide the visibility computation algorithm.
    # Returns a simplified placeholder mapping voxel indices to visibility weights.
    return {idx: 1.0 for idx in range(len(volume))}

def compute_gradient(volume, idx):
    """Computes finite difference gradient at a voxel index."""
    if idx == 0: return volume[idx+1] - volume[idx]
    if idx == len(volume) - 1: return volume[idx] - volume[idx-1]
    return (volume[idx+1] - volume[idx-1]) / 2.0

def magnitude(vec):
    """Computes Euclidean magnitude of a vector."""
    return (sum(x**2 for x in vec))**0.5

def compute_local_saliency(volume, idx):
    # [G] The source does not provide the explicit formula for L(O, j, sigma).
    # Uses gradient magnitude as a standard saliency proxy.
    grad = compute_gradient(volume, idx)
    return magnitude([grad])

def compute_vws_scores(volume, tf, features, visibility_field):
    """Computes W_i for each feature based on the VWS formula."""
    w_scores = []
    for U_i in features:
        numerator = 0.0
        denominator = 0.0
        for j in U_i:
            v_j = visibility_field[j]
            l_j = compute_local_saliency(volume, j)
            numerator += v_j * l_j
            denominator += v_j
        w_scores.append(numerator / denominator if denominator != 0 else 0.0)
    return w_scores

def compute_objective(w_scores, target_distribution):
    """Computes mean square error F."""
    n = len(w_scores)
    return sum((w - t)**2 for w, t in zip(w_scores, target_distribution)) / n

def parallel_line_search(opacities, grad, f, volume, tf, features, visibility_field, step_size=0.05):
    # [G] The source does not provide the line search algorithm details.
    # Implements a standard adaptive step update along the negative gradient.
    return [o - step_size * g for o, g in zip(opacities, grad)]

def vws_optimize(volume, initial_tf, target_distribution, step_size=0.05, threshold=0.001):
    """
    Optimizes the opacity of a transfer function to match target VWS distribution.
    """
    tf = copy_tf(initial_tf)
    features = define_features(volume, tf)
    num_features = len(features)
    
    while True:
        visibility_field = compute_visibility_field(volume, tf)
        w_scores = compute_vws_scores(volume, tf, features, visibility_field)
        f = compute_objective(w_scores, target_distribution)
        
        if f < threshold:
            break
            
        opacities = tf.get('peak_opacities', [1.0] * num_features)
        # [G] The source does not provide the analytical gradient of F w.r.t opacities.
        # Using numerical gradient approximation for pseudocode completeness.
        eps = 1e-5
        grad = [0.0] * num_features
        for i in range(num_features):
            old_val = opacities[i]
            opacities[i] = old_val + eps
            tf['peak_opacities'] = opacities
            w_p = compute_vws_scores(volume, tf, features, visibility_field)
            f_p = compute_objective(w_p, target_distribution)
            
            opacities[i] = old_val - eps
            tf['peak_opacities'] = opacities
            w_m = compute_vws_scores(volume, tf, features, visibility_field)
            f_m = compute_objective(w_m, target_distribution)
            
            opacities[i] = old_val
            tf['peak_opacities'] = opacities
            grad[i] = (f_p - f_m) / (2 * eps)
            
        new_opacities = parallel_line_search(opacities, grad, f, volume, tf, features, visibility_field, step_size)
        tf['peak_opacities'] = new_opacities
        
    return tf
```

**Edge Cases and Pitfalls:**
*   **Non-linearity:** The relationship between opacity and visibility is non-linear due to view-dependent occlusion, necessitating iterative optimization rather than direct calculation [S1].
*   **Performance:** Computing the visibility field is expensive and performed in each iteration, making current implementations too slow for interactive applications [S1].
*   **Implementation:** The prototype was implemented in Wolfram Mathematica 11, which is slow. Performance would be significantly improved by using a compiled language (C++) or GPU [S1].
*   **Target Distribution:** If the user does not specify a target distribution, the method assumes the peak opacities of the input TF indicate the target [S1].

## Subtopics

### Dynamic-VWS Optimization
A workflow for optimizing transfer functions on time-varying volume data by independently optimizing the transfer function for each simulation time step to match a user-specified target conspicuity distribution [S1]. Unlike Static-VWS, which optimizes only the first time step and reuses the result for all subsequent frames, Dynamic-VWS recomputes the transfer function per frame to account for intensity histogram changes over time, yielding more stably converged VWS curves [S1]. It uses a globally defined user-specified target (e.g., equal weights $\{1/3, 1/3, 1/3\}$) [S1]. On the vortex dataset, dynamic optimization converged to the target within 3 steps on average using parallel line search, compared to 13 steps from a naive starting point, and reduced processing time to half for the supernova dataset compared to optimizing each frame from scratch [S1].

## Operating characteristics
*   **Time Complexity:** The optimization is iterative [S1]. The source states that line search methods converge significantly faster than gradient descent, requiring far fewer steps [S1]. Parallel line search (on 4 CPU threads) takes about half the time of sequential line search [S1]. However, the overall computing time is currently too slow for interactive applications due to the expensive visibility field computation in each iteration [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   On a computer with Intel Xeon E3-1246 v3, 16GB RAM, NVIDIA Quadro K4200, the method was tested on datasets like nucleon ($41^3$), tooth ($140 \times 120 \times 161$), CT-knee ($379 \times 229 \times 305$), supernova ($432^3$), and vortex ($128^3$, 100 time-steps) [S1].
    *   SSIM score > 0.99 when objective function < 0.001, indicating imperceptible change in rendered image [S1].
    *   Spearman’s rank correlation between Mean Opinion Score (MOS) and VWS: 0.67508 (P-value: $2.16005 \times 10^{-8}$) [S1].
    *   Spearman’s rank correlation between MOS and FV: 0.678626 (P-value: $1.70738 \times 10^{-8}$) [S1].
    *   Spearman’s rank correlation between MOS and 2DFS: 0.550472 (P-value: $1.61418 \times 10^{-5}$) [S1].
*   **Strengths:** Automatically adjusts relative conspicuity based on user specification; accounts for view-dependent occlusion and visual saliency; effective for both static and time-varying data [S1].
*   **Limitations:** Computationally expensive; requires pre-defined classification of feature ranges by color (color map is invariant); implementation in Wolfram Mathematica is slow [S1].
*   **When to use:** When user-specified relative conspicuity of features is critical and manual tuning is difficult due to occlusion [S1].
*   **When not to use:** When interactive performance is required and the current implementation speed is insufficient [S1].

## Background
The method was proposed by Shengzhou Luo and John Dingliana from Trinity College Dublin, Ireland, and presented at the SCCG ’17 conference in Mikulov, Czech Republic, in May 2017 [S1]. It builds on the concept of Visibility-Weighted Saliency (VWS) which combines view-dependent occlusion and visual saliency to define feature visibility [S1]. The approach was implemented in a prototype program written in Wolfram Mathematica 11 and loaded into the Voreen volume rendering engine [S1].

## Sources
[S1] Transfer function optimization based on a combined model of visibility and saliency, https://doi.org/10.1145/3154353.3154357, fetched 2026-11-01
