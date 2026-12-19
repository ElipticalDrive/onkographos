# Simplex Constraint Strategies

Also called: Natural Gradient for Simplex, Parameterization and Gradient Methods for Simplex Constraints, Projected Gradient Descent for Simplex

## Overview
Simplex Constraint Strategies enforce the probability simplex constraint ($\sum_i \theta_i = 1, \theta_i \ge 0$) on optimization variables [S1]. They solve the problem of maintaining valid probability vectors during gradient-based optimization, where standard Euclidean updates may violate non-negativity or sum-to-one requirements [S1].

## Shared principles
All strategies in this family operate on a parameter vector $\boldsymbol{\theta} \in \mathbb{R}^n$ that must lie on the probability simplex $\Delta^{n-1}$ [S1]. The core mechanism involves computing a gradient direction $\mathbf{g}$ (typically the Euclidean gradient of the loss with respect to $\boldsymbol{\theta}$) and transforming or projecting it to ensure the updated state remains valid [S1]. The shared mathematical components are:
1. **Euclidean Gradient ($\mathbf{g}$):** The standard gradient $\nabla_{\boldsymbol{\theta}} L$ [S1].
2. **Simplex Projection ($\Pi_{\Delta}$):** A projection operator that maps an arbitrary vector $\mathbf{v} \in \mathbb{R}^n$ back onto the simplex, implemented using the algorithm by Wang and Carreira-Perpiñán [2013] [S1].
3. **Manifold Geometry:** The recognition that the simplex is a non-Euclidean manifold, motivating the use of natural gradients or specific parameterizations to respect the local metric [S1].

## Subtopics

### Softmax Parameterization
Softmax parameterization maps unconstrained logits $\boldsymbol{\ell} \in \mathbb{R}^n$ to the simplex via $\theta_i = \frac{\exp(\ell_i)}{\sum_j \exp(\ell_j)}$. This satisfies the simplex constraint by construction, eliminating the need for explicit projection.
*   **Distinction:** It avoids projection errors but suffers from saturation: when logits reach extreme values, probabilities saturate and resist further change, slowing convergence.
*   **Link:** [Softmax Parameterization](52-softmax-parameterization.md).

### Projected Gradient Descent
This method computes the Euclidean gradient $\mathbf{g}$, performs a standard update step, and then applies the simplex projection $\Pi_{\Delta}$ to the result.
*   **Distinction:** It avoids the saturation issues of softmax but introduces a problem for adaptive optimizers like Adam: the gradient formulations blend losses and are inherently positive prior to projection, preventing sign variation in Adam's moment accumulators and causing poor performance.
*   **When to choose:** Suitable for SGD, where the update coincides with projected gradient descent because the direction differs only by a constant shift applied equally to every component, which the simplex projection cancels out.
*   **Link:** [Projected Gradient Descent](53-projected-gradient-descent.md).

### Natural Gradient
The natural gradient $\hat{\mathbf{g}}$ accounts for the simplex geometry, providing the steepest-ascent direction under the manifold's metric. It is computed as:
$$ \hat{\mathbf{g}} = \boldsymbol{\theta} \odot (\mathbf{g} - \langle \mathbf{g}, \boldsymbol{\theta} \rangle \mathbf{1}) $$
where $\odot$ is component-wise multiplication, $\mathbf{g}$ is the Euclidean gradient, and $\mathbf{1}$ is a vector of ones.
*   **Distinction:** It respects the non-Euclidean geometry better than Euclidean gradients. However, scaling by $\boldsymbol{\theta}$ impedes steps into low-probability directions, slowing convergence. Like projected gradient descent, it requires explicit projection to remain on the manifold.
*   **When to choose:** Generally outperformed by the modified natural gradient in adaptive settings due to the scaling bottleneck.
*   **Link:** [Natural Gradient](54-natural-gradient.md).

### Modified Natural Gradient
This strategy removes the component-wise scaling by $\boldsymbol{\theta}$ from the natural gradient formula, yielding:
$$ \hat{\mathbf{g}} = \mathbf{g} - \langle \mathbf{g}, \boldsymbol{\theta} \rangle \mathbf{1} $$
This modified gradient is combined with the simplex projection.
*   **Distinction:** By removing the scaling, it avoids impeding steps into low-probability directions. Crucially, subtracting the expected loss $\langle \mathbf{g}, \boldsymbol{\theta} \rangle$ restores naturally signed values, enabling effective step size adaptation in adaptive optimizers like Adam, which rely on sign variation in moment accumulators.
*   **Performance:** In experiments using a phantom with 32 projections, modified natural gradient with Adam converges roughly an order of magnitude faster than other combinations.
*   **When to choose:** The recommended default for adaptive optimizers (Adam) in this context due to superior convergence speed.
*   **Link:** [Modified Natural Gradient](55-modified-natural-gradient.md).

## Background
Originating from the need to optimize discrete distributions in inverse rendering for X-ray computed tomography, these strategies address the limitations of standard Euclidean optimization on probability simplices [S1]. The specific formulations and comparisons are detailed in "Inverse Rendering for Discrete X-Ray Computed Tomography" [S1]. The work builds on earlier foundations in natural gradient descent [Amari 2016] and efficient simplex projection algorithms [Wang and Carreira-Perpiñán 2013] [S1]. The modified natural gradient was proposed to resolve the convergence issues observed with standard natural gradients and projected gradients when using adaptive optimizers [S1].

## Sources
[S1] Inverse Rendering for Discrete X-Ray Computed Tomography, https://doi.org/10.1145/3811391, fetched 2026-11-03
