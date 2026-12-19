# Barycentric Mapping for Tensor Shape Exploration

Also called: Barycentric Shape Mapping, Tensor Anisotropy Barycentric Mapping

## Overview
Barycentric Mapping is an affine mapping from a space of dimension $D$ to $D-1$ that projects points onto a hyper-plane to control a 2D opacity transfer function and color lookup based on tensor anisotropy indices [S1]. It maps the geometric shape of diffusion tensors directly to a triangular domain, allowing distinct visual separation of isotropic, linear, and planar diffusion regimes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A symmetric tensor field where each tensor has eigenvalues $\lambda_1, \lambda_2, \lambda_3$ sorted such that $\lambda_1 > \lambda_2 > \lambda_3$ [S1].
*   **Output:** A 2D coordinate vector $\mathbf{v}$ used to index a 2D opacity transfer function $\alpha_b(\mathbf{v})$ and/or a color lookup table [S1].

**Data Structures:**
The method relies on three anisotropy indices $(c_l, c_p, c_s)$ which form a barycentric coordinate system [S1].

**Steps:**

1.  **Compute Anisotropy Indices:**
    Calculate the three shape indices from the sorted eigenvalues using the following formulas [S1]:
    $$
    c_p = \frac{\lambda_2 - \lambda_3}{\lambda_3}
    $$
    $$
    c_l = \frac{\lambda_1 - \lambda_2}{\lambda_3}
    $$
    $$
    c_s = \frac{\lambda_1}{\lambda_3}
    $$
    The source notes that $c_p + c_l + c_s = 1$ [S1].

2.  **Normalize Indices:**
    Stretch the Barycentric map to utilize the entire range of anisotropy indices using normalization [S1]:
    $$
    c_i \rightarrow \frac{c_i - \min(c_i)}{\max(c_i) - \min(c_i)}
    $$
    where $c_i \in \{c_l, c_p, c_s\}$ [S1].

3.  **Map to 2D Barycentric Space:**
    Define the 2D opacity transfer mapping function $\alpha_b(\mathbf{v})$ using the vector $\mathbf{v}$ [S1]:
    $$
    \mathbf{v} = \begin{pmatrix} 1 - c_l - 0.5c_s \\ c_s \end{pmatrix}
    $$

4.  **Lookup Transfer Function:**
    Use $\mathbf{v}$ to sample the opacity transfer function $\alpha_b(\mathbf{v})$ and/or color lookup table [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def barycentric_mapping(eigenvalues, normalize=False, global_min=None, global_max=None):
    """
    Computes the 2D barycentric coordinate vector v from tensor eigenvalues.
    
    Args:
        eigenvalues: Tuple or list of three floats (lambda1, lambda2, lambda3)
                     sorted such that lambda1 > lambda2 > lambda3.
        normalize: Boolean flag to apply dataset-wide normalization [S1].
        global_min: Tuple of three floats (min_cp, min_cl, min_cs) for normalization [S1].
        global_max: Tuple of three floats (max_cp, max_cl, max_cs) for normalization [S1].
                     
    Returns:
        v: Tuple (v_x, v_y) representing the 2D coordinate for transfer function lookup.
    """
    lambda1, lambda2, lambda3 = eigenvalues
    
    # Guard against division by zero [G]
    if lambda3 == 0:
        lambda3 = 1e-9 
        
    # 1. Compute anisotropy indices as defined in source [S1]
    cp = (lambda2 - lambda3) / lambda3
    cl = (lambda1 - lambda2) / lambda3
    cs = lambda1 / lambda3
    
    # 2. Normalize indices if requested [S1]
    if normalize:
        if global_min is None or global_max is None:
            raise ValueError("global_min and global_max required for normalization")
        cp = (cp - global_min[0]) / (global_max[0] - global_min[0])
        cl = (cl - global_min[1]) / (global_max[1] - global_min[1])
        cs = (cs - global_min[2]) / (global_max[2] - global_min[2])
        
    # 3. Map to 2D vector v [S1]
    v_x = 1.0 - cl - 0.5 * cs
    v_y = cs
    
    return (v_x, v_y)
```

**Parameters:**
*   **Normalization:** The normalization step stretches the map to utilize the entire range of anisotropy indices [S1].

**Edge Cases and Pitfalls:**
*   **Eigenvalue Ordering:** The formulas require $\lambda_1 > \lambda_2 > \lambda_3$ [S1].
*   **Zero Eigenvalues:** Division by $\lambda_3$ requires $\lambda_3 \neq 0$; a guard is required [G].
*   **Sum Constraint:** The source claims $c_p + c_l + c_s = 1$, but the provided formulas do not mathematically sum to 1 for arbitrary eigenvalues [S1].

## Subtopics

### [Barycentric Opacity Mapping](22236-barycentric-opacity-mapping.md)
Uses the barycentric coordinates to control opacity, emphasizing structural features and making isotropic regions transparent. Choose this when visual separation of diffusion regimes is the primary goal.

## Operating characteristics
*   **Performance:** The method allows hardware-accelerated lookup at framebuffer rates, as demonstrated with 1.8M texture pixels on a $94 \times 128 \times 32$ DWI dataset [S1].
*   **Strengths:** Interactive exploration of tensor anisotropies; distinct visual separation of isotropic, linear, and planar regimes; supports both opacity and color mapping [S1].
*   **Limitations:** Requires sorted eigenvalues $\lambda_1 > \lambda_2 > \lambda_3$ [S1].
*   **When to use:** When exploring the shape characteristics of tensor fields (e.g., diffusion MRI) and needing to highlight specific anisotropy types (linear, planar, spherical) [S1].
*   **When not to use:** When the tensor field is not symmetric or when eigenvalue sorting is not feasible [G].

## Background
The method was introduced in the paper "Tensor Splats: Visualising Tensor Fields by Texture Mapped Volume Rendering" [S1]. It was used to visualize synthetic data (cube, sphere, radiating spikes) and Diffusion Weighted Imaging (DWI) data, specifically highlighting white-matter fiber tracks [S1].

## Sources
[S1] Tensor Splats: Visualising Tensor Fields by Texture Mapped Volume Rendering, https://doi.org/10.1007/978-3-540-39903-2_37, fetched 2026-10-26
