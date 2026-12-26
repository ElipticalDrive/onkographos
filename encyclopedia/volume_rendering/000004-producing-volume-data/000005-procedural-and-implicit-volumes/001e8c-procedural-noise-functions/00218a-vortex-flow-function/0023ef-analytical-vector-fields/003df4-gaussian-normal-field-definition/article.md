# Gaussian Normal Field Definition

Also called: Definition 3, Gaussian Normal Field, Gaussian vector field, Normalized Gaussian vector field, Proposition 3

## Overview
The Gaussian Normal Field Definition is a method for deriving an explicit surface normal field from a Gaussian Splatting representation of oriented Gaussians [S1]. It solves the problem of extracting a consistent geometric normal for a stochastic surface defined by a set of oriented 3D Gaussians, which is required for supervising training and mesh extraction [S1]. It differs from sibling methods like [Curl Noise Generation](10372-curl-noise-generation.md) by providing a deterministic, closed-form normal derived from the gradient of the log-vacancy, rather than a stochastic noise field [S1].

## How it works
**Inputs:**
*   $N$: The number of oriented Gaussians in the representation [S1].
*   For each Gaussian $i \in \{1, \dots, N\}$:
    *   $\mu_i \in \mathbb{R}^3$: The mean (center) position [S1].
    *   $n_i \in S^2$: The unit normal vector orientation [S1].
    *   $G_i(x)$: The Gaussian density function value at point $x$ [S1].
*   $x \in \mathbb{R}^3$: The query point where the normal is evaluated [S1].

**Outputs:**
*   $\mathcal{N}(x) \in \mathbb{R}^3$: The computed normal vector at $x$ [S1].

**Data Structures:**
*   The method assumes access to the parameters of the $N$ Gaussians [S1]. No additional data structures are required beyond the list of Gaussian parameters [G].

**Formulas:**
1.  **Gaussian Vector Field ($V$):** The vector field is defined as the gradient of the log-vacancy [S1]:
    $$ V(x) = \nabla \log v(x) = \sum_{i=1}^N \mathbb{1}_{n_i^T(x-\mu_i) \geq 0} \nabla \log(1 - G_i(x)) $$
    where:
    *   $v(x)$ is the vacancy function [S1].
    *   $\mathbb{1}_{condition}$ is the indicator function, equal to 1 if the condition is true, 0 otherwise [G].
    *   The term $\nabla \log(1 - G_i(x))$ represents the gradient contribution of the $i$-th Gaussian [S1].

2.  **Gaussian Normal Field ($\mathcal{N}$):** The normal field is the normalized vector field [S1]:
    $$ \mathcal{N}(x) = \begin{cases} \frac{V(x)}{\|V(x)\|} & \text{if } \|V(x)\| > 0 \\ 0 & \text{otherwise} \end{cases} $$

**Parameters:**
*   The condition $\|V(x)\| > 0$ determines if the normal is computed [S1]. If the magnitude is zero, the normal is defined as the zero vector [S1].

**Steps:**
1.  Initialize the vector field accumulator $V(x)$ to the zero vector $\mathbf{0}$ [G].
2.  Iterate over each Gaussian $i$ from $1$ to $N$:
    a.  Calculate the dot product $d = n_i^T(x - \mu_i)$ [S1].
    b.  If $d \geq 0$:
        i.  Compute the gradient of the log-vacancy for this Gaussian: $g_i = \nabla \log(1 - G_i(x))$ [S1].
        ii. Add $g_i$ to $V(x)$ [G].
3.  Calculate the magnitude $m = \|V(x)\|$ [G].
4.  If $m > 0$:
    a.  Return $\mathcal{N}(x) = V(x) / m$ [S1].
5.  Otherwise:
    a.  Return $\mathcal{N}(x) = \mathbf{0}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_normal_field(x, gaussians):
    """
    Compute the Gaussian Normal Field at point x.
    
    Args:
        x: tuple/list of 3 floats, query point.
        gaussians: list of dicts, each containing:
            'mu': tuple/list of 3 floats, mean position.
            'n': tuple/list of 3 floats, normal vector.
            'G_val': function, returns G_i(x) at x.
            'G_grad': function, returns gradient of G_i(x) at x.
            
    Returns:
        tuple/list of 3 floats, the normal vector.
    """
    V = [0.0, 0.0, 0.0]
    
    for g in gaussians:
        mu = g['mu']
        n = g['n']
        
        # Check indicator condition: n_i^T(x - mu_i) >= 0
        diff = [x[j] - mu[j] for j in range(3)]
        dot_product = sum(n[j] * diff[j] for j in range(3))
        
        if dot_product >= 0:
            # Compute gradient of log(1 - G_i(x))
            # Let G = G_i(x). Then grad(log(1-G)) = -1/(1-G) * grad(G) [G]
            G_val = g['G_val'](x)
            G_grad = g['G_grad'](x)
            
            # Avoid division by zero if G_val is 1
            if G_val < 1.0:
                inv_denom = -1.0 / (1.0 - G_val)
                log_vacancy_grad = [inv_denom * g for g in G_grad]
                V = [V[j] + log_vacancy_grad[j] for j in range(3)]
    
    norm_V = sum(v * v for v in V) ** 0.5
    
    if norm_V > 0:
        inv_norm = 1.0 / norm_V
        return [v * inv_norm for v in V]
    else:
        return [0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
*   **Zero Magnitude:** If $\|V(x)\| = 0$, the normal is undefined geometrically [G]. The method defines it as the zero vector [S1].
*   **Gradient Calculation:** The term $\nabla \log(1 - G_i(x))$ requires the gradient of the Gaussian density $G_i(x)$ [S1]. Implementers must ensure this gradient is computed correctly relative to the Gaussian's covariance and orientation [G].
*   **Sign Ambiguity:** The derivation relies on the assumption that locally, each term in the sum has the same sign as the total gradient or is zero [S1]. This holds under the "wrapping assumption" where Gaussians are oriented to wrap the surface [S1].

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(N)$ per query point, where $N$ is the number of Gaussians [G]. Each Gaussian requires a constant number of vector operations [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per query, assuming Gaussian parameters are stored externally [G].
*   **Strengths:** Provides an explicit, differentiable normal field directly from the Gaussian representation, suitable for training supervision and mesh extraction [S1].
*   **Limitations:** The normal is zero if the vector field magnitude is zero [S1]. The method assumes the Gaussians are properly oriented to wrap the surface [S1].
*   **When to use:** When extracting normals from a trained Gaussian Splatting model for surface reconstruction or rendering [S1].
*   **When not to use:** When a stochastic noise-based normal is desired (use [Curl Noise Generation](10372-curl-noise-generation.md) instead) [G].

## Background
The Gaussian Normal Field Definition was introduced in "From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians" [S1]. It builds on the concept of Objects as Volumes (OaV) and the reciprocal attenuation of Oriented Gaussians [S1]. The method leverages the gradient of the log-vacancy to derive an explicit normal field on the stochastic surface, serving to supervise oriented Gaussians during training and extract meshes [S1].

## Sources
[S1] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
