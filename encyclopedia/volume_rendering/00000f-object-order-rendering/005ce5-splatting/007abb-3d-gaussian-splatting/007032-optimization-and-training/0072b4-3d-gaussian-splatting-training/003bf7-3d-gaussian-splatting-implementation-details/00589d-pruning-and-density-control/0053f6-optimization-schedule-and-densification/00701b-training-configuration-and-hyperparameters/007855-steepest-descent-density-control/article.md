# Steepest Descent Density Control

Also called: Density Control via Steepest Descent, SD Density Control

## Overview
Steepest Descent Density Control defines the perturbed density as a weighted sum of component densities and derives exact analytical formulas for the gradients and Hessians of the loss with respect to perturbed parameters and weights at $\epsilon=0$ [S1]. It distinguishes itself from sibling methods like [Adaptive Gaussian Refinement Strategy](16570-adaptive-gaussian-refinement-strategy.md), [Spectrum and Edge-based Gaussian Splat Count Estimation](19432-spectrum-and-edge-based-gaussian-splat-count-estimation.md), [Densification and Splitting](20677-densification-and-splitting.md), [LiDAR-Guided Structural Initialization](20693-lidar-guided-structural-initialization.md), and [Gaussian Pruning and Removal](21353-gaussian-pruning-and-removal.md) by explicitly modeling the interaction between component weights and the volume rendering equation through these analytical Hessian derivations [S1].

## How it works
### Inputs and Outputs
**Inputs:**
* $\mathcal{X}$: Training dataset [S1].
* $\mathcal{D}(\mathcal{X})$: Distribution for sampling rays $\Pi$ and points $\mathbf{x}$ [S1].
* $\ell$: Loss function applied to rendered densities [S1].
* $\sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)})$: Density contribution of the $i$-th component group at $\mathbf{x}$ along $\Pi$, parameterized by base parameters $\boldsymbol{\theta}^{(i)}$ [S1].
* $n$: Number of component groups [S1].
* $m_i$: Number of components in group $i$ [S1].

**Outputs:**
* Gradients and Hessians of the loss $\mathcal{L}(\boldsymbol{\vartheta}, \mathbf{w})$ with respect to perturbed parameters $\boldsymbol{\vartheta}$ and weights $\mathbf{w}$ evaluated at $\epsilon=0$ [S1].

### Data Structures
The method relies on the following mathematical structures defined over component groups:

1. **Perturbed Density $\tilde{\sigma}_{\Pi}$**: A weighted sum of densities for components in group $i$ [S1].
   $$\tilde{\sigma}_{\Pi}(\mathbf{x}; \boldsymbol{\vartheta}^{(i)}) = \sum_{j=1}^{m_i} w_j^{(i)} \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\vartheta}_j^{(i)})$$
   Where $w_j^{(i)}$ is the scalar weight of the $j$-th component in group $i$, and $\boldsymbol{\vartheta}_j^{(i)}$ are the parameters of the $j$-th component [S1].

2. **Matrix $\mathbf{T}^{(i)}(\boldsymbol{\theta})$**: Represents the curvature contribution from the loss's second derivative with respect to density, weighted by the outer product of density gradients [S1].
   $$\mathbf{T}^{(i)}(\boldsymbol{\theta}) = \mathbb{E}_{\Pi, \mathbf{x} \sim \mathcal{D}(\mathcal{X})} \left[ \partial_{\sigma^{(i)}, \sigma^{(i)}}^2 \ell \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)})^\top \right]$$

3. **Matrix $\mathbf{S}^{(i)}(\boldsymbol{\theta})$**: Represents the curvature contribution from the loss's first derivative with respect to density, weighted by the Hessian of the density itself [S1].
   $$\mathbf{S}^{(i)}(\boldsymbol{\theta}) = \mathbb{E}_{\Pi, \mathbf{x} \sim \mathcal{D}(\mathcal{X})} \left[ \partial_{\sigma^{(i)}} \ell \nabla^2 \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) \right]$$

4. **Cross-Hessian $\partial_{\boldsymbol{\theta}^{(i)}, \boldsymbol{\theta}^{(i')}}^2 \mathcal{L}(\boldsymbol{\theta})$**: The second derivative of the total loss with respect to base parameters of different groups $i$ and $i'$ [S1].
   $$\partial_{\boldsymbol{\theta}^{(i)}, \boldsymbol{\theta}^{(i')}}^2 \mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}_{\Pi, \mathbf{x} \sim \mathcal{D}(\mathcal{X})} \left[ \partial_{\sigma^{(i)}, \sigma^{(i')}}^2 \ell \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i')})^{\top} \right]$$

### Numbered Steps
1. **Define Perturbation**: Introduce a perturbation parameter $\epsilon$ [S1]. Define perturbed parameters $\boldsymbol{\vartheta}_j^{(i)}$ such that at $\epsilon=0$, $\boldsymbol{\vartheta}_j^{(i)} = \boldsymbol{\theta}^{(i)}$ and the perturbed density $\tilde{\sigma}_{\Pi}$ equals the base density $\sigma_{\Pi}$ [S1].
2. **Compute Base Gradients**: Calculate the gradient of the loss $\mathcal{L}(\boldsymbol{\theta})$ with respect to the base parameters $\boldsymbol{\theta}^{(i)}$ [S1].
3. **Compute Base Hessians**:
   * For $i = i'$, compute the Hessian of the loss with respect to $\boldsymbol{\theta}^{(i)}$:
     $$\partial_{\boldsymbol{\theta}^{(i)}, \boldsymbol{\theta}^{(i)}}^2 \mathcal{L}(\boldsymbol{\theta}) = \mathbf{T}^{(i)}(\boldsymbol{\theta}) + \mathbf{S}^{(i)}(\boldsymbol{\theta})$$
   * For $i \neq i'$, compute the cross-Hessian:
     $$\partial_{\boldsymbol{\theta}^{(i)}, \boldsymbol{\theta}^{(i')}}^2 \mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}_{\Pi, \mathbf{x} \sim \mathcal{D}(\mathcal{X})} \left[ \partial_{\sigma^{(i)}, \sigma^{(i')}}^2 \ell \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) \nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i')})^{\top} \right]$$
     [S1]
4. **Derive Perturbed Gradients**: Evaluate the gradient of the loss with respect to the perturbed parameters $\boldsymbol{\vartheta}_j^{(i)}$ at $\epsilon=0$:
   $$\partial_{\boldsymbol{\vartheta}_j^{(i)}} \mathcal{L}(\boldsymbol{\vartheta}, \mathbf{w}) \Big|_{\epsilon=0} = w_j^{(i)} \partial_{\boldsymbol{\theta}^{(i)}} \mathcal{L}(\boldsymbol{\theta})$$
   [S1]
5. **Derive Perturbed Hessians**: Evaluate the second derivatives of the loss with respect to perturbed parameters at $\epsilon=0$ using the following cases [S1]:
   * **Same component ($j=j', i=i'$):**
     $$\partial_{\boldsymbol{\vartheta}_j^{(i)}, \boldsymbol{\vartheta}_j^{(i)}}^2 \mathcal{L}(\boldsymbol{\vartheta}, \mathbf{w}) \Big|_{\epsilon=0} = w_j^{(i)} \mathbf{S}^{(i)}(\boldsymbol{\theta}) + w_j^{(i)2} \mathbf{T}^{(i)}(\boldsymbol{\theta})$$
   * **Different components in same group ($j \neq j', i=i'$):**
     $$\partial_{\boldsymbol{\vartheta}_j^{(i)}, \boldsymbol{\vartheta}_{j'}^{(i)}}^2 \mathcal{L}(\boldsymbol{\vartheta}, \mathbf{w}) \Big|_{\epsilon=0} = w_j^{(i)} w_{j'}^{(i)} \mathbf{T}^{(i)}(\boldsymbol{\theta})$$
   * **Different groups ($i \neq i'$):**
     $$\partial_{\boldsymbol{\vartheta}_j^{(i)}, \boldsymbol{\vartheta}_{j'}^{(i')}}^2 \mathcal{L}(\boldsymbol{\vartheta}, \mathbf{w}) \Big|_{\epsilon=0} = w_j^{(i)} w_{j'}^{(i')} \partial_{\boldsymbol{\theta}^{(i)}, \boldsymbol{\theta}^{(i')}}^2 \mathcal{L}(\boldsymbol{\theta})$$

### Formulas and Definitions
* $\partial_{\sigma^{(i)}, \sigma^{(i')}}^2 \ell$: Second partial derivative of the loss $\ell$ with respect to the densities $\sigma^{(i)}$ and $\sigma^{(i')}$ [S1].
* $\nabla \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)})$: Gradient of the density $\sigma_{\Pi}$ with respect to the parameters $\boldsymbol{\theta}^{(i)}$ [S1].
* $\nabla^2 \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)})$: Hessian of the density $\sigma_{\Pi}$ with respect to the parameters $\boldsymbol{\theta}^{(i)}$ [S1].
* $\mathbb{E}_{\Pi, \mathbf{x} \sim \mathcal{D}(\mathcal{X})}$: Expectation over rays $\Pi$ and sample points $\mathbf{x}$ drawn from the data distribution $\mathcal{D}(\mathcal{X})$ [S1].

### Parameters
* $\epsilon$: Perturbation parameter. Derivatives are evaluated at $\epsilon=0$ [S1].
* $w_j^{(i)}$: Weight of the $j$-th component in group $i$. Scales gradients and Hessians [S1].
* $m_i$: Number of components in group $i$ [S1].
Typical values: Not given in the sources.

### Edge Cases and Pitfalls
Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_perturbed_gradients_and_hessians(
    grad_base, 
    S_matrices, 
    T_matrices, 
    cross_hessians, 
    weights
):
    """
    Computes the gradients and Hessians of the loss with respect to perturbed parameters
    and weights at epsilon=0, based on the analytical derivations in Lemma 4 [S1].
    
    Parameters:
    - grad_base: dict mapping group index i to gradient vector grad_theta_i.
    - S_matrices: dict mapping group index i to matrix S^(i).
    - T_matrices: dict mapping group index i to matrix T^(i).
    - cross_hessians: dict mapping sorted tuple (i, i') to cross-Hessian matrix.
    - weights: dict mapping (i, j) to scalar weight w_j^(i).
    
    Returns:
    - perturbed_grads: dict mapping (i, j) to perturbed gradient vector.
    - perturbed_hessians: dict mapping ((i, j), (i_prime, j_prime)) to Hessian matrix.
    """
    perturbed_grads = {}
    perturbed_hessians = {}
    
    # Iterate over all groups and components to compute perturbed gradients
    for i, grad_theta_i in grad_base.items():
        for j in range(len(weights.get(i, []))):
            w_ij = weights[(i, j)]
            # Formula: grad_v_theta_j_i = w_j_i * grad_theta_i [S1]
            perturbed_grads[(i, j)] = w_ij * grad_theta_i
            
    # Compute Hessians for all pairs of perturbed parameters
    all_params = list(perturbed_grads.keys())
    for idx1, (i, j) in enumerate(all_params):
        for idx2, (i_prime, j_prime) in enumerate(all_params):
            w_ij = weights[(i, j)]
            w_i_prime_j_prime = weights[(i_prime, j_prime)]
            
            if i == i_prime and j == j_prime:
                # Same component: w_j_i * S_i + w_j_i^2 * T_i [S1]
                hess = w_ij * S_matrices[i] + (w_ij ** 2) * T_matrices[i]
            elif i == i_prime and j != j_prime:
                # Different components in same group: w_j_i * w_j'_i * T_i [S1]
                hess = w_ij * w_i_prime_j_prime * T_matrices[i]
            else:
                # Different groups: w_j_i * w_j'_i' * cross_hessian_i_i' [S1]
                # Ensure consistent key ordering for cross_hessians dict
                key = (min(i, i_prime), max(i, i_prime))
                cross_hess = cross_hessians.get(key, np.zeros_like(T_matrices[i]))
                hess = w_ij * w_i_prime_j_prime * cross_hess
                
            perturbed_hessians[((i, j), (i_prime, j_prime))] = hess
            
    return perturbed_grads, perturbed_hessians
```

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Steepest Descent Density Control for Compact 3D Gaussian Splatting, https://arxiv.org/abs/2505.05587, fetched 2026-10-26
