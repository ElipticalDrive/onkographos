# Propagation of Affine Forms (PAF)

Also called: Probabilistic Affine Forms (PAF) Propagation, Uncertainty Propagation, Uncertainty Propagation through INRs

## Overview
Propagation of Affine Forms (PAF) is a technique for estimating the output value distribution of Implicit Neural Representations (INRs) over a spatial input region by tracking probabilistic affine forms through network layers [S1]. It solves the problem of overly conservative bounds in traditional Range Analysis (RA) by generating "soft" probabilistic bounds, which improves the efficiency of hierarchical iso-surface extraction [S1]. Unlike its sibling [Range Analysis with Uniform Assumption](18690-range-analysis-with-uniform-assumption.md), PAF performs probability estimation at each layer's activation function approximation, allowing for the calculation of exact estimation error variance and resulting in a more accurate output distribution estimate [S1].

## How it works
**Inputs:**
- An Implicit Neural Representation (INR) $f_\theta$ with $k$ layers [S1].
- A 3D bounding box defined by lower corner $\mathbf{x}_l$ and upper corner $\mathbf{x}_u$ [S1].
- A confidence interval threshold hyperparameter $t$ [S1].
- An iso-surface value $c$ [S1].

**Outputs:**
- A set $A$ of active cells (sub-regions) containing the iso-surface [S1].
- Or an empty set $\emptyset$ if the region is determined to not contain the surface [S1].

**Data Structures:**
- **Probabilistic Affine Form (PAF):** A random variable $\hat{X}$ represented as an affine combination of unit random variables:
  $$ \hat{X} = x_0 + \sum_{i=1}^{N} x_i Z_i $$
  where $x_0$ is the mean, $x_i$ are coefficients, and $Z_i$ are unit random variables with $E(Z_i)=0$ and $Var(Z_i)=1$ [S1].
- **Input Region Representation:** A 3D bounding box is represented as a vector of PAFs $\hat{\mathbf{V}}_0$ [S1]. For a box with center $\mathbf{x}_c$ and diagonal extents, the PAF vector is constructed using a diagonal matrix $\mathbf{V}$ of orthogonal axes coefficients and a vector $\boldsymbol{\epsilon}$ of unit random variables:
  $$ \hat{\mathbf{V}}_0 = \mathbf{x}_c + \mathbf{V}\boldsymbol{\epsilon} $$
  The coefficients in $\mathbf{V}$ normalize the uniform random variables to have unit standard deviation [S1]. For a uniform distribution on $[-x_1, x_1]$, the standard deviation is $x_1/\sqrt{3}$, so the coefficient is $x_1/\sqrt{3}$ [S1].

**Numbered Steps:**

1.  **Initialize Input PAF:**
    Calculate the center $\mathbf{x}_c = (\mathbf{x}_l + \mathbf{x}_u)/2$ [S1].
    Construct the diagonal matrix $\mathbf{V} = \text{Diag}(\frac{1}{\sqrt{3}}(\mathbf{x}_u - \mathbf{x}_c))$ [S1].
    Define the input PAF vector $\hat{\mathbf{X}} = \mathbf{x}_c + \mathbf{V}\boldsymbol{\epsilon}$, where $\boldsymbol{\epsilon}$ is a vector of independent unit random variables [S1].

2.  **Propagate Through INR:**
    Pass $\hat{\mathbf{X}}$ through the INR layers sequentially [S1]. For each layer, apply linear transformations and activation functions using the rules below to obtain the output PAF $\hat{\mathbf{Y}}$ [S1].

3.  **Linear Function Rule:**
    For a linear function $f(\hat{X}) = \alpha \hat{X} + \beta$, the PAF is transformed exactly:
    $$ f(\hat{X}) = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i Z_i $$
    The mean becomes $\alpha x_0 + \beta$ and the coefficients are scaled by $\alpha$ [S1].

4.  **Nonlinear Activation Function Rule:**
    For a nonlinear function $f(\hat{X})$, approximate it with a linear function $\bar{f}(\hat{X}) = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i Z_i$ and introduce a new random variable $\gamma Z_{N+1}$ to denote the approximation error [S1].
    The application is converted to:
    $$ f(\hat{X}) = \bar{f}(\hat{X}) + \gamma Z_{N+1} = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i Z_i + \gamma Z_{N+1} $$
    where $\gamma$ is the standard deviation of the approximation error, ensuring $Var(Z_{N+1})=1$ [S1].
    
    **Calculating $\gamma$:**
    The linear approximation is determined using the least squares method to minimize the Mean Squared Error (MSE) between the nonlinear function and the linear approximation over the input Gaussian distribution [S1].
    The MSE is decomposed into error variance and squared bias: $MSE = \gamma^2 + [E(Z_{N+1})]^2$ [S1].
    The least squares method ensures the solution is unbiased ($E(Z_{N+1})=0$), so minimizing MSE is equivalent to minimizing $\gamma^2$ [S1].
    The variance $\gamma^2$ is calculated by minimizing the integral of the squared error weighted by the input PDF $g(x|\mu, \sigma^2)$ [S1]. Analytical solutions exist for common activations like ReLU, ELU, and Sine [S1].

5.  **Extract Distribution Parameters:**
    After propagation through $k$ layers, the output PAF $\hat{\mathbf{Y}}$ is approximated as a Gaussian distribution using the Lindeberg Central Limit Theorem (CLT) [S1].
    The mean $\mu$ is the zeroth-order coefficient $y_0$ of $\hat{\mathbf{Y}}$ [S1].
    The variance $\sigma^2$ is the sum of the squares of the higher-order coefficients $y_i$:
    $$ \sigma^2 = \sum_{i=1}^{M} y_i^2 $$
    where $M$ is the number of random variables in the output PAF [S1].

6.  **Decision and Recursion:**
    Check if the region contains the iso-surface using the soft bound:
    If $\mu + t\sigma < c$ or $\mu - t\sigma > c$, return $\emptyset$ [S1].
    Else, if the maximum depth is reached, return the current box $\{(\mathbf{x}_l, \mathbf{x}_u)\}$ [S1].
    Else, split the box along the widest dimension into $\mathbf{x}'_l, \mathbf{x}'_u$ and $\mathbf{x}''_l, \mathbf{x}''_u$ [S1].
    Recursively call the procedure for both sub-boxes and return the union of the results [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def propagate_affine_forms(f_theta, x_l, x_u, c, t, max_depth, current_depth=0):
    """
    Propagates Affine Forms through an INR to determine if a bounding box contains an iso-surface.
    
    Args:
        f_theta: List of layer dictionaries with keys 'W' (weights), 'b' (bias), 'act' (activation function).
        x_l: Lower corner of the bounding box (array).
        x_u: Upper corner of the bounding box (array).
        c: Iso-surface value.
        t: Confidence interval threshold.
        max_depth: Maximum recursion depth.
        current_depth: Current recursion depth.
        
    Returns:
        A set of active cells (bounding boxes) or an empty set.
    """
    # Step 1: Initialize Input PAF
    x_c = (x_l + x_u) / 2.0
    V_diag = (x_u - x_c) / np.sqrt(3.0)
    
    # PAF state: (mean_vector, coeffs_matrix)
    # coeffs_matrix shape: (num_components, num_random_vars)
    num_components = len(x_l)
    num_random_vars = num_components
    coeffs_matrix = np.diag(V_diag)
    paf_mean = x_c.copy()
    paf_coeffs = coeffs_matrix
    
    # Step 2: Propagate Through INR
    for layer in f_theta:
        # Linear transformation
        W = layer['W']
        b = layer['b']
        paf_mean = W @ paf_mean + b
        paf_coeffs = W @ paf_coeffs
        
        # Nonlinear activation
        act = layer['act']
        # Compute linear approximation parameters analytically per [S1]
        # alpha, beta are computed to minimize MSE over the input Gaussian distribution
        alpha, beta = compute_linear_params(act, paf_mean, paf_coeffs)
        
        # Apply linear approximation to PAF
        paf_mean = alpha * paf_mean + beta
        paf_coeffs = alpha * paf_coeffs
        
        # Compute approximation error standard deviation gamma
        gamma = compute_error_std(act, paf_mean, paf_coeffs)
        
        # Append new random variable Z_{N+1} with coefficient gamma
        paf_coeffs = np.hstack([paf_coeffs, gamma])
        
    # Step 5: Extract Distribution Parameters using CLT
    mu = paf_mean[0]  # Scalar output for iso-surface check
    sigma_sq = np.sum(paf_coeffs**2)
    sigma = np.sqrt(sigma_sq)
    
    # Step 6: Decision
    if mu + t * sigma < c or mu - t * sigma > c:
        return set()
    
    if current_depth >= max_depth:
        return {(tuple(x_l), tuple(x_u))}
    
    # Split along widest dimension
    dims = x_u - x_l
    widest_idx = np.argmax(dims)
    mid = (x_l[widest_idx] + x_u[widest_idx]) / 2.0
    
    x_l_left = x_l.copy()
    x_u_left = x_u.copy()
    x_l_left[widest_idx] = mid
    
    x_l_right = x_l.copy()
    x_u_right = x_u.copy()
    x_u_right[widest_idx] = mid
    
    A_left = propagate_affine_forms(f_theta, x_l_left, x_u_left, c, t, max_depth, current_depth + 1)
    A_right = propagate_affine_forms(f_theta, x_l_right, x_u_right, c, t, max_depth, current_depth + 1)
    
    return A_left.union(A_right)

def compute_linear_params(act, mean, coeffs):
    """
    Computes alpha and beta for the linear approximation f_bar(x) = alpha*x + beta
    using the least squares method to minimize MSE over the input Gaussian distribution [S1].
    Analytical solutions exist for ReLU, ELU, and Sine [S1].
    """
    # [G] The exact analytical formulas for alpha and beta depend on the activation function
    # and the input distribution parameters (mean, std). They are derived in the appendix of [S1].
    # This function returns the analytical least-squares coefficients.
    pass

def compute_error_std(act, mean, coeffs):
    """
    Computes gamma, the standard deviation of the approximation error.
    gamma^2 is the minimized MSE, which equals the error variance since the least squares solution is unbiased [S1].
    """
    # [G] gamma^2 is calculated by integrating the squared error weighted by the input PDF g(x|mu, sigma^2) [S1].
    # This function returns the analytical error standard deviation.
    pass
```

**Parameters:**
- $t$: Confidence interval threshold. Typical values are not given in the sources.
- $Z_i$: Unit random variables with $E(Z_i)=0$ and $Var(Z_i)=1$ [S1].
- Assumption: $Z_i$ are independent [S1].

**Edge Cases and Pitfalls:**
- The approximation of the PAF distribution with a Gaussian distribution via CLT is an approximation and may introduce inaccuracy, though the source states this inaccuracy is not introduced by the linear function itself [S1].
- The method relies on the analytical solution for the linear approximation of activation functions. If an activation function does not have an analytical least-squares solution, this method may not be directly applicable without numerical approximation [S1].

## Subtopics

### [Linear Approximation of Activation Functions for Probabilistic Affine Forms](18691-linear-approximation-of-activation-functions-for-probabilist.md)
This method approximates nonlinear activation functions with linear functions to enable the analytical propagation of probabilistic affine forms (PAFs) through Implicit Neural Representations (INRs). It solves the least-squares optimization problem analytically to determine the slope and intercept of the linear approximation, allowing uncertainty to be propagated efficiently without the conservative bounds associated with range analysis. It is distinct from range analysis by maintaining efficiency and accuracy for periodic functions like Sine, where range analysis suffers from high approximation error.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The source states that range analysis bounds are "too conservative, resulting in poor efficiency when used for hierarchical iso-surface extraction" [S1]. PAF is expected to have a "more accurate output distribution estimate" compared to RA-UA [S1].
- **Strengths:** More accurate output distribution estimate than RA-UA; efficient for periodic functions like Sine; generates "soft" bounds for adaptive subdivision [S1].
- **Limitations:** Relies on CLT approximation; requires analytical solutions for activation function approximations [S1].
- **When to use:** When hierarchical iso-surface extraction on INRs requires efficient pruning of empty regions and high accuracy for periodic activations [S1].
- **When not to use:** When exact bounds are required instead of probabilistic bounds, or when activation functions do not have analytical least-squares approximations [S1].

## Background
- **Origin:** Proposed in "Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation" [S1].
- **History:** Probabilistic affine forms were previously proposed by Bouissou et al. [25, 26] for general distributions and dependencies, but this work adapts them for simpler explanation and specific application to INRs [S1].
- **Usage:** Used for hierarchical iso-surface extraction from Implicit Neural Representations (INRs) [S1].

## Sources
[S1] Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation, https://doi.org/10.1109/tvcg.2024.3365089, fetched 2026-10-26
