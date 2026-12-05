# Affine Arithmetic Range Analysis

Also called: Applying Range Analysis to INRs, Range Analysis, Range Analysis via Affine Arithmetic

## Overview
Affine Arithmetic Range Analysis is a technique for bounding the output range of a function over a given input domain by decomposing value intervals into affine combinations of unit intervals, known as affine forms [S1]. It estimates inclusion bounds for implicit functions, particularly Implicit Neural Representations (INRs), to enable skipping of non-active regions during hierarchical iso-surface extraction [S1]. Unlike its parent [Interval Arithmetic Inclusion Strategies](1410-interval-arithmetic-inclusion-strategies.md), which trades off generality for bound tightness, and its sibling [Forward Linear Inclusion Function](1714-forward-linear-inclusion-function.md), which relies on local gradients, Affine Arithmetic tracks distinct sources of uncertainty via independent unit interval symbols to guarantee that the true output range is contained within the computed bounds [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field function $f: \mathbb{R}^d \rightarrow \mathbb{R}$ (e.g., an INR) and an input spatial region defined as a hyper-rectangle [S1].
*   **Output:** An affine form representing the estimated range of $f$ over the input region, from which the interval bound $[x_0 - r, x_0 + r]$ is derived [S1].

**Data Structures:**
*   **Affine Form ($\hat{x}$):** An object storing a center scalar $x_0$ and a list of coefficients $[x_1, \dots, x_N]$ [S1]. It represents the interval $\hat{x} = x_0 + \sum_{i=1}^{N} x_i \epsilon_i$, where each $\epsilon_i \in [-1, 1]$ is an independent unit interval symbol [S1].
*   **Range Calculation:** The interval bound is computed as $\text{range}(\hat{x}) = [x_0 - r, x_0 + r]$, where $r = \sum_{i=1}^{N} |x_i|$ [S1].

**Numbered Steps:**

1.  **Rewrite Input Region in Affine Form:**
    Convert the input spatial region into an affine form vector $\hat{\mathbf{v}}_0$ [S1]. For a 2D rectangle centered at $x_0, y_0$ with width $2x_1$ and length $2y_1$, the affine form vector is $(\hat{x}, \hat{y})$ where $\hat{x} = x_0 + x_1 \epsilon_1$ and $\hat{y} = y_0 + y_1 \epsilon_2$ [S1]. This extends to 3D cuboids with corresponding $\epsilon$ symbols [S1].

2.  **Propagate Through Linear Layers:**
    For each linear layer, apply the affine arithmetic rule for linear functions [S1]. For $f(\hat{x}) = \alpha \hat{x} + \beta$, the output affine form is $f(\hat{x}) = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i \epsilon_i$ [S1].

3.  **Approximate Nonlinear Functions:**
    For each nonlinear activation function $f$, obtain a linear approximation $\bar{f}(x) \approx f(x) := \alpha x + \beta$ [S1]. Calculate the maximum error $\gamma = \max_{x \in \text{range}(\hat{x})} |f(x) - \bar{f}(x)|$ using Chebyshev polynomials to minimize $\gamma$ [S1]. Rewrite the function as an affine form including a new error term: $f(\hat{x}) = \alpha x_0 + \beta + \sum_{i=1}^{N} \alpha x_i \epsilon_i + \gamma \epsilon_{N+1}$, where $\epsilon_{N+1} \in [-1, 1]$ is a new independent unit interval symbol [S1].

4.  **Repeat Propagation:**
    Repeat steps 2 and 3 for all layers in the function [S1].

5.  **Read Output Bound:**
    Read the estimated scalar value bound from the final output affine form $\hat{v}'_{k-1}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class AffineForm:
    def __init__(self, center, coeffs):
        self.center = center
        self.coeffs = list(coeffs)

    def get_range(self):
        radius = sum(abs(c) for c in self.coeffs)
        return (self.center - radius, self.center + radius)

def affine_form_from_cuboid(center, extents):
    # center: (cx, cy, cz), extents: (ex, ey, ez)
    # Returns a vector of affine forms for x, y, z dimensions
    ax = AffineForm(center[0], [extents[0], 0.0, 0.0])
    ay = AffineForm(center[1], [0.0, extents[1], 0.0])
    az = AffineForm(center[2], [0.0, 0.0, extents[2]])
    return (ax, ay, az)

def propagate_linear(input_affine, weight, bias):
    # f(x) = weight * x + bias
    new_center = weight * input_affine.center + bias
    new_coeffs = [weight * c for c in input_affine.coeffs]
    return AffineForm(new_center, new_coeffs)

def propagate_nonlinear(input_affine, activation_func):
    # 1. Compute input range for approximation domain
    radius = sum(abs(c) for c in input_affine.coeffs)
    x_min = input_affine.center - radius
    x_max = input_affine.center + radius
    # 2. Obtain linear approximation and error bound using Chebyshev polynomials [G]
    # alpha, beta, gamma = fit_chebyshev_approximation(activation_func, x_min, x_max)
    # For implementation, assume these are computed:
    alpha, beta, gamma = 1.0, 0.0, 0.0 
    # 3. Apply linear part to input affine form
    new_center = alpha * input_affine.center + beta
    new_coeffs = [alpha * c for c in input_affine.coeffs]
    # 4. Add new error term epsilon_{N+1}
    new_coeffs.append(gamma)
    return AffineForm(new_center, new_coeffs)

def propagate_inr(input_affine_vector, inr_layers):
    current = input_affine_vector
    for layer in inr_layers:
        if layer.is_linear:
            # Apply linear transformation to the vector affine form
            # For vector inputs, matrix multiplication of affine forms is required [G]
            new_affine = propagate_linear(current[0], layer.weight, layer.bias)
            current = (new_affine,)
        else:
            new_affine = propagate_nonlinear(current[0], layer.activation)
            current = (new_affine,)
    return current[0]

def get_output_bound(affine_form):
    return affine_form.get_range()
```

**Parameters:**
*   $\epsilon_i$: Independent unit intervals with domain $[-1, 1]$, representing distinct sources of uncertainty [S1].
*   $\gamma$: The bound on the approximation error between the true nonlinear function and its affine approximation [S1].
*   Chebyshev polynomials: Used to approximate nonlinear functions to minimize $\gamma$ [S1].

**Edge Cases and Pitfalls:**
*   **Conservatism:** The estimated bounds are often too large (conservative), especially for complex scientific data with high-frequency features, leading to poor efficiency in skipping non-active regions [S1].
*   **Looser Bounds:** Output bounds from affine forms are looser than real output intervals because new uncertainty terms $\epsilon_{N+1}$ are introduced in the approximation to the nonlinear function [S1].
*   **High-Frequency Features:** Scalar fields from scientific simulations have more value oscillations and high-frequency features compared to signed distance functions, leading to large errors between the affine approximation and the true function [S1].

## Subtopics

### [Propagation of Affine Forms (PAF)](18502-propagation-of-affine-forms-paf.md)
Propagates probabilistic affine forms to generate "soft" bounds, improving efficiency over conservative affine arithmetic bounds.

### [Range Analysis with Uniform Assumption](18690-range-analysis-with-uniform-assumption.md)
Treats error terms in affine forms as uniformly distributed random variables to generate less pessimistic bounds than vanilla range analysis.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Propagating affine forms involves arithmetic operations proportional to the number of coefficients, which grows with each nonlinear layer due to the introduction of new error terms $\epsilon_{N+1}$ [S1].
*   **Memory Complexity:** Not given in the sources. Storage requires storing the center and all coefficients, which increases with the depth of the network and the number of nonlinear operations [S1].
*   **Strengths:** Guarantees exact output bounds through linear functions for linear parts [S1].
*   **Limitations:** Bounds can be overly conservative for complex, high-frequency functions, reducing the efficiency of region skipping [S1]. The introduction of new error terms for nonlinearities leads to looser bounds than the true output interval [S1].
*   **When to use:** Hierarchical iso-surface extraction on INRs to skip regions where the iso-value is outside the bound [S1].
*   **When not to use:** Functions with high-frequency oscillations where the affine approximation error $\gamma$ becomes large, leading to excessive conservatism [S1].

## Background
Affine Arithmetic Range Analysis was introduced to improve the efficiency of iso-surface extraction on Implicit Neural Representations (INRs) [S1]. It builds on the general technique of range analysis, which uses interval arithmetic or affine arithmetic to bound function output ranges [S1]. The method addresses the issue that standard interval arithmetic bounds are often too loose, while affine arithmetic provides tighter bounds by tracking dependencies, though it can still be conservative for complex INRs [S1]. The use of Chebyshev polynomials for nonlinear approximation is cited from [23] in the source [S1].

## Sources
[S1] Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation, https://doi.org/10.1109/tvcg.2024.3365089, fetched 2026-10-26
