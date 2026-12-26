# Probabilistic Depth Testing

Also called: Probabilistic Depth Weight Calculation, Probabilistic Per-View Depth Testing, Probabilistic visibility, Soft Depth Resolution, Soft depth test

## Overview
Probabilistic Depth Testing resolves depth ambiguity in point-based neural rendering by computing the probability that points reprojected from a specific input view $n$ are closer to the camera than points from all other input views $m$ at a given pixel [S1]. It addresses the soft point splatting approach, where point clouds lack mesh connectivity and noisy Multi-View Stereo (MVS) data makes hard visibility decisions unreliable [S1]. Unlike sibling methods that filter incorrect depths via argmax or hard consistency checks, this method models depth distributions using a mixture model to compute a continuous probability [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** For a specific pixel in a novel view, the set of reprojected splats from input view $n$ (denoted $N_n$) and from all other input views $m \neq n$ (denoted $N_m$) [S1]. Each splat $i$ in view $n$ has an opacity $\alpha_{n,i}$ and a depth $d_{n,i}$ [S1]. Each splat $j$ in view $m$ has an opacity $\alpha_{m,j}$ and a depth $d_{m,j}$ [S1].
*   **Output:** The probability $P(D_n < \min_{m \neq n} (D_m))$ that the depth distribution of view $n$ is closer than the minimum depth of all other views [S1].

**Data Structures:**
*   Splats are stored as a list or array of structures containing depth $d$ and opacity $\alpha$ [S1].
*   The algorithm processes computations per pixel in parallel [S1].

**Parameters:**
*   $S$: Number of samples for the probability approximation. Typical value: $1$ [S1].
*   $\sigma$: The support of the symmetrical triangular distribution $T$ [S1].

**Steps:**
1.  **Compute Beta Weights:** For each splat $i$ in view $n$, compute the weight $\beta_{n,i}$ representing the probability that the splat is visible, accounting for occlusion by preceding splats in the same view [S1]:
    $$ \beta_{n,i} = \alpha_{n,i} \prod_{j=1}^{i-1} (1 - \alpha_{n,j}) $$
    [S1].
2.  **Define Sample Positions:** Calculate $S$ sample positions $s(t)$ along the depth axis of view $n$'s splats. For $t$ from $1$ to $S$:
    $$ s(t) = d_{n,i} - \sigma + \frac{t}{S+1} $$
    [S1].
3.  **Compute Probability:** Calculate the probability that view $n$ is in front of all other views. The method approximates this by rewriting the probability as a product of comparisons between two views and using a mixture model [S1]. The final expression is:
    $$ P(D_n < \min_{m \neq n} (D_m)) \approx \sum_{i \in N_n} \beta_{n,i} \prod_{t=1}^{S} \prod_{m \neq n} \left( \sum_{j \in N_m} \beta_{m,j} T(s(t), d_{m,j}, \sigma) \right) f_i(s(t), d_{n,i}) $$
    [S1]. The source also provides an alternative notation with a normalization factor $\frac{S}{2\sigma}$ and division by $f_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triangular_pdf(x, mu, sigma):
    """Symmetrical triangular distribution with support 2*sigma."""
    dist = abs(x - mu)
    if dist < sigma:
        return (sigma - dist) / (sigma * sigma)
    return 0.0

def probabilistic_depth_testing(splats_n, splats_m_list, sigma, S=1):
    """
    Computes the probability that view n is in front of all views in splats_m_list.
    
    Args:
        splats_n: List of dicts with keys 'alpha' (opacity), 'depth' (d_n,i).
        splats_m_list: List of lists of splats for each other view m.
        sigma: Support of the triangular distribution.
        S: Number of samples (typically 1).
        
    Returns:
        Probability that view n is the front-most view.
    """
    total_prob = 0.0
    
    # Precompute beta weights for view n
    beta_n = []
    product_term = 1.0
    for i, splat in enumerate(splats_n):
        alpha = splat['alpha']
        beta = alpha * product_term
        beta_n.append(beta)
        product_term *= (1.0 - alpha)
        
    # Precompute beta weights for all other views
    beta_m_list = []
    for splats_m in splats_m_list:
        beta_m = []
        product_term = 1.0
        for splat in splats_m:
            alpha = splat['alpha']
            beta = alpha * product_term
            beta_m.append(beta)
            product_term *= (1.0 - alpha)
        beta_m_list.append(beta_m)

    # Iterate over splats in view n
    for i, splat_n in enumerate(splats_n):
        d_n_i = splat_n['depth']
        b_n_i = beta_n[i]
        
        view_prob_product = 1.0
        
        for m_idx, splats_m in enumerate(splats_m_list):
            sample_sum = 0.0
            
            for t in range(1, S + 1):
                s_t = d_n_i - sigma + t / (S + 1)
                
                view_m_contribution = 0.0
                for j, splat_m in enumerate(splats_m):
                    d_m_j = splat_m['depth']
                    b_m_j = beta_m_list[m_idx][j]
                    view_m_contribution += b_m_j * triangular_pdf(s_t, d_m_j, sigma)
                
                sample_sum += view_m_contribution
            
            view_prob_product *= sample_sum
            
        # Density function f_i for splat i in view n
        # The source defines f_i as the density function of the distribution given by soft rasterization [S1].
        # We assume a standard splat density function or pass it as a parameter.
        # For implementation, we approximate f_i(s_t, d_n_i) as the triangular PDF centered at d_n_i.
        f_i_val = triangular_pdf(d_n_i, d_n_i, sigma)
        if f_i_val == 0:
            f_i_val = 1e-9 # Guard against division by zero if using the alternative formula
            
        total_prob += b_n_i * view_prob_product * f_i_val
        
    return total_prob
```

**Edge Cases and Pitfalls:**
*   **Precision:** The computation is quadratic with respect to the number of points reprojected on the pixel [S1].
*   **Boundaries:** The triangular distribution has finite support $2\sigma$, which simplifies computation compared to Gaussians [S1].
*   **Degenerate Input:** If geometry is inaccurate, point splats lack connectivity, making hard visibility decisions fail; this probabilistic approach is necessary to handle noisy MVS data [S1].

## Subtopics

### Soft Consistency
A method to incorporate MVS probability volumes into neural rendering by computing consistency measures directly on probability volumes rather than hard depth estimates, avoiding the filtering of incorrect depths that occurs with argmax on sparse inputs [S2]. It is chosen when sparse inputs make hard depth estimation unreliable [S2]. It computes a consistency weighted probability volume $\mathbf{P}'_{ref}(\mathbf{x})$ by multiplying the reference probability $\mathbf{P}_{ref}(\mathbf{x})$ with the sum of interpolated source probabilities $\sum_j \mathbf{P}_{src}^j(\mathbf{x})$ [S2].

## Operating characteristics
*   **Time Complexity:** Quadratic with respect to the number of points reprojected on the pixel, due to the mixture model comparison [S1].
*   **Memory Complexity:** Linear with respect to the number of splats per pixel, as it stores beta weights and depths [S1].
*   **Performance:** Computation is performed in parallel per pixel using CUDA [S1].
*   **Strengths:** Handles soft point splatting and noisy MVS data better than hard visibility tests; finite support of the triangular distribution speeds up computation compared to Gaussians [S1].
*   **Limitations:** Computationally expensive for pixels with many overlapping splats from many views [S1].
*   **When to use:** When using point-based rendering with soft splatting and noisy depth data from MVS [S1].

## Background
Probabilistic Depth Testing was introduced by Kopanas, Philip, Leimkühler, and Drettakis in "Point-Based Neural Rendering with Per-View Optimization" [S1]. It is part of a temporally consistent neural renderer framework that uses bi-directional EWA filtering and per-view optimization for tasks like free-viewpoint IBR, multi-view harmonization, and stylization [S1]. The method addresses the limitations of point splats lacking mesh connectivity and the noise inherent in MVS reconstructions [S1].

## Sources
[S1] Point-Based Neural Rendering with Per-View Optimization, https://www.youtube.com/watch?v=TupOewenSAk, fetched 2026-10-31
[S2] S-VolSDF: Sparse Multi-View Stereo Regularization of Neural Implicit Surfaces, https://doi.org/10.1109/iccv51070.2023.00329, fetched 2026-10-26
