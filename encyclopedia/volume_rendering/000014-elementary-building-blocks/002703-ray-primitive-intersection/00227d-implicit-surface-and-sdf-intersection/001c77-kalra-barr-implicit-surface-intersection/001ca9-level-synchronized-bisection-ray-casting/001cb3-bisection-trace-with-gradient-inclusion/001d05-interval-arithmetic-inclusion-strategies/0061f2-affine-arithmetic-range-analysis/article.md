# Affine Arithmetic Range Analysis

Also called: Applying Range Analysis to INRs, Range Analysis, Range Analysis via Affine Arithmetic

## Overview
Affine Arithmetic Range Analysis is a technique for computing guaranteed interval bounds of a function's output over a given input domain by decomposing value intervals into affine combinations of independent unit intervals, called affine forms [S1]. It is applied to Implicit Neural Representations (INRs) and other complex functions to bound output ranges for tasks such as hierarchical iso-surface extraction [S1]. Unlike standard interval arithmetic, it explicitly tracks correlations between input variables through independent noise symbols, but introduces new uncertainty terms for nonlinear approximations, which can make bounds overly conservative for high-frequency features [S1].

## How it works
**Inputs:**
*   An implicit function $f: \mathbb{R}^D \to \mathbb{R}$, typically an INR composed of linear layers and nonlinear activation functions [S1].
*   An input spatial region $\mathcal{B}$, represented as a hyper-rectangle (e.g., a 3D cuboid) defined by its center and extents [S1].

**Outputs:**
*   An output affine form $\hat{y}$ representing the estimated range of $f(\mathbf{x})$ for all $\mathbf{x} \in \mathcal{B}$ [S1].
*   The scalar interval $[y_-, y_+]$ derived from $\hat{y}$, used to determine if the zero-level set intersects $\mathcal{B}$ [S1].

**Data Structures:**
*   **Affine Form:** A tuple $(x_0, \alpha_1, \alpha_2, \dots, \alpha_N)$ representing the value $\hat{x} = x_0 + \sum_{i=1}^{N} \alpha_i \epsilon_i$ [S1].
    *   $x_0 \in \mathbb{R}$: The interval center [S1].
    *   $\alpha_i \in \mathbb{R}$: The coefficient scaling the $i$-th unit interval symbol [S1].
    *   $N$: The total number of noise symbols [S1].
*   **Noise Symbols:** Independent unit intervals $\epsilon_i \in [-1, 1]$ representing distinct sources of uncertainty or variation in the input [S1].

**Formulas:**
*   **Affine Expansion:** $\hat{x} = x_0 + \sum_{i=1}^{N} x_i \epsilon_i$, where $x_0$ is the center, $x_i$ are coefficients, and $\epsilon_i \in [-1, 1]$ [S1].
*   **Range Calculation:** $\text{range}(\hat{x}) = [x_0 - r, x_0 + r]$, where $r = \sum_{i=1}^{N} |x_i|$ [S1].
*   **Linear Propagation:** For $f(\hat{x}) = \alpha \hat{x} + \beta$, the output is $f(\hat{x}) = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i \epsilon_i$ [S1].
*   **Nonlinear Approximation:** $f(\hat{x}) = \bar{f}(\hat{x}) + \gamma \epsilon_{N+1} = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i \epsilon_i + \gamma \epsilon_{N+1}$, where $\gamma$ bounds the approximation error and $\epsilon_{N+1}$ is a new unit interval [S1].

**Steps:**
1.  **Rewrite Input Region:** Convert the input region $\mathcal{B}$ into affine form [S1]. For a 2D rectangle centered at $x_0, y_0$ with width $2x_1$ and length $2y_1$, the affine form vector is $(\hat{x}, \hat{y})$ where $\hat{x} = x_0 + x_1 \epsilon_1$ and $\hat{y} = y_0 + y_1 \epsilon_2$ [S1]. This extends to 3D cuboids by assigning one $\epsilon_i$ per dimension [S1].
2.  **Propagate Linear Layers:** Propagate the input affine form vector $\hat{\mathbf{v}}_0$ through the INR layers using affine arithmetic rules for linear functions [S1]. For each linear transformation, apply the linear propagation formula to update the center and scale all existing coefficients by the transformation weights [S1].
3.  **Approximate Nonlinear Functions:** For each nonlinear activation function, obtain a linear approximation $\bar{f}(x) \approx f(x) := \alpha x + \beta$ [S1]. Calculate the maximum error $\gamma = \max_{x \in \text{range}(\hat{x})} |f(x) - \bar{f}(x)|$ using Chebyshev polynomials to minimize $\gamma$ [S1]. Rewrite the output as $f(\hat{x}) = \bar{f}(\hat{x}) + \gamma \epsilon_{N+1}$, introducing a new independent noise symbol $\epsilon_{N+1}$ to bound the error [S1].
4.  **Read Output Bounds:** After propagating through all layers, read the estimated scalar value bound from the final output affine form $\hat{y}$ [S1]. Compute the range using the range formula and compare it against the target iso-value to decide whether to prune the region [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def affine_form_range(center, coeffs):
    """Compute the scalar interval [y_-, y_+] from an affine form."""
    r = sum(abs(c) for c in coeffs)
    return center - r, center + r

def affine_form_linear_combine(affine_forms, weights, bias):
    """Apply a linear transformation y = Wx + b to a vector of affine forms."""
    new_forms = []
    for i, row in enumerate(weights):
        new_center = bias[i]
        # Initialize coefficients list to match the length of input affine forms
        new_coeffs = [0.0] * len(affine_forms[0][1])
        for j, w in enumerate(row):
            c, cs = affine_forms[j]
            new_center += w * c
            for k in range(len(cs)):
                new_coeffs[k] += w * cs[k]
        new_forms.append((new_center, new_coeffs))
    return new_forms

def affine_form_nonlinear(affine_form, linear_approx_func, gamma):
    """Apply a nonlinear function using linear approximation and error bound."""
    c, cs = affine_form
    alpha, beta = linear_approx_func(c)
    new_center = alpha * c + beta
    # Scale existing coefficients by the linear approximation slope
    new_coeffs = [alpha * coeff for coeff in cs]
    # Append new noise symbol epsilon_{N+1} scaled by the error bound gamma
    new_coeffs.append(gamma)
    return (new_center, new_coeffs)

def propagate_inr(input_affine_forms, layers):
    """Propagate affine forms through an INR layer sequence."""
    current_forms = input_affine_forms
    for layer in layers:
        if layer['type'] == 'linear':
            current_forms = affine_form_linear_combine(
                current_forms, layer['weights'], layer['bias']
            )
        elif layer['type'] == 'nonlinear':
            new_forms = []
            for form in current_forms:
                # [G] The source does not specify the exact Chebyshev minimization algorithm.
                # A standard linear approximation over the range [x_min, x_max] is used here.
                x_min, x_max = affine_form_range(*form)
                alpha = (form[0] - (x_min + x_max) / 2) / ((x_max - x_min) / 2 + 1e-8)
                beta = form[0] - alpha * form[0]
                # [G] compute_gamma would evaluate max|f(x) - (alpha*x + beta)| over [x_min, x_max]
                gamma = layer['gamma'] 
                new_forms.append(affine_form_nonlinear(form, lambda x: (alpha, beta), gamma))
            current_forms = new_forms
    return current_forms
```

**Parameters:**
*   $\epsilon_i$: Independent unit intervals in $[-1, 1]$ representing distinct sources of uncertainty or variation in the input [S1].
*   $\gamma$: The bound on the approximation error between the true nonlinear function and its affine approximation [S1].
*   Chebyshev Polynomials: Used to approximate nonlinear functions to minimize the maximum error $\gamma$ [S1].

**Edge Cases and Pitfalls:**
*   **Conservatism:** The estimated bounds are often too large (conservative) for complex scientific data with high-frequency features, leading to poor efficiency in skipping non-active regions [S1].
*   **Nonlinear Error:** Output bounds from affine forms are looser than real output intervals because new uncertainty terms $\epsilon_{N+1}$ are introduced in the approximation to the nonlinear function [S1].
*   **Complexity:** The number of noise symbols $N$ grows with the depth of the network and the number of nonlinear activations, potentially increasing computational cost [S1].

## Subtopics

### [Propagation of Affine Forms (PAF)](18502-propagation-of-affine-forms-paf.md)
Propagates probabilistic affine forms to generate "soft" bounds, improving efficiency over conservative affine arithmetic bounds.

### [Range Analysis with Uniform Assumption](18690-range-analysis-with-uniform-assumption.md)
Treats error terms as uniformly distributed to reduce pessimism compared to standard affine arithmetic.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of layers and the size of the affine forms (number of noise symbols) [S1]. Each layer requires arithmetic operations on the coefficients [S1].
*   **Memory Complexity:** Proportional to the number of noise symbols $N$, which increases with the depth of the network and the number of nonlinear activations [S1].
*   **Performance:** Provides guaranteed bounds, ensuring correctness, but the bounds can be overly conservative for high-frequency functions, reducing pruning efficiency compared to tighter but potentially less rigorous methods [S1].
*   **Strengths:** Exact bounds for linear operations; handles dependencies between input variables explicitly [S1].
*   **Limitations:** Overestimation for nonlinear functions; computational cost increases with the number of noise symbols [S1].
*   **When to use:** When guaranteed bounds are required for INR-based iso-surface extraction and the function has significant linear components or correlated inputs [S1].
*   **When not to use:** For functions with very high-frequency oscillations where affine arithmetic bounds become too loose to be useful for pruning [S1].

## Background
Affine Arithmetic Range Analysis is a general technique for bounding function output ranges over a given input range [S1]. It is applied to Implicit Neural Representations (INRs) to increase efficiency for geometric query tasks including hierarchical iso-surface extraction [S1]. The method was developed to address the issue that standard interval arithmetic is too conservative, and that affine arithmetic, while better, still produced bounds that were too large for complex scientific data [S1]. The use of Chebyshev polynomials for nonlinear approximation is cited from general mathematical literature [S1].

## Sources
[S1] Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation, https://doi.org/10.1109/tvcg.2024.3365089, fetched 2026-10-26
