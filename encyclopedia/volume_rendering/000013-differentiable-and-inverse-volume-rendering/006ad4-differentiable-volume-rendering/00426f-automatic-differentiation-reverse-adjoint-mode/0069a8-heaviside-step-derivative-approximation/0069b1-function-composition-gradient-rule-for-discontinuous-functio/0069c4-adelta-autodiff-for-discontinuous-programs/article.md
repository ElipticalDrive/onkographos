# Adelta (Autodiff for Discontinuous Programs)

Also called: Autodiff for Discontinuous Programs, Aδ Language, Ours, Pre-filtering with 1D Box Kernel for Gradient Approximation

## Overview
Adelta is a compiler-based approach that extends reverse-mode automatic differentiation (AD) to arbitrary programs involving discontinuities by approximating the prefiltered gradient over a 1D box kernel oriented along a sampling axis [S1]. Unlike traditional AD which ignores gradients at discontinuities, or finite difference which scales linearly with parameter count, Adelta handles discontinuities with $O(1)$ complexity relative to the number of parameters [S1]. It differs from [Function Composition Gradient Rule for Discontinuous Functions](20428-function-composition-gradient-rule-for-discontinuous-functio.md) by providing a concrete implementation via a domain-specific language (DSL) and specific gradient rules for Dirac parameters, and from [Smoothing Function for Discontinuity Handling](20528-smoothing-function-for-discontinuity-handling.md) by using a 1D box kernel convolution rather than general smoothing functions [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A procedural program (written in Adelta's DSL) containing discontinuous operators (e.g., Heaviside steps, min/max) dependent on parameters $\vec{\theta}$ (Dirac parameters) and spatial variables $x$ [S1].
*   **Output:** Gradient programs compatible with TensorFlow, PyTorch, or Halide, and GLSL shaders for rendering [S1].

**Data Structures:**
*   **Sampling Axis:** A 1D orientation (e.g., time, image axis) along which the box kernel is applied [S1].
*   **Dirac Parameters:** Input parameters $\vec{\theta}$ with respect to which partial derivatives contain Dirac deltas [S1].
*   **Kernel Support:** Defined by constants $\alpha, \beta \ge 0$ such that $\alpha + \beta > 0$, controlling the box's location and width $\epsilon$ [S1].

**Assumptions:**
1.  **A1:** There is at most one discontinuity between each sample and its nearest neighbor along the sampling axis (a sample pair) [S1].
2.  **A2:** Function values and partial derivatives at a sample pair can be used to estimate gradients at locations between the pair [S1].
3.  **A3:** Most discontinuities can be projected to the sampling axis [S1].

**Method Steps:**
1.  **Identify Discontinuities:** Locate discontinuities in the arbitrary functions within the program [S2].
2.  **Convolve with Box Kernel:** Convolve the discontinuities with a 1D Box kernel function $\phi(x)$ to convert Dirac delta function gradients into regular functions [S2]. The pre-filtered function $\hat{f}$ is computed as:
    $$ \hat{f}(x, \vec{\theta}; \epsilon) = \frac{1}{(\alpha + \beta)\epsilon} \int_{x-\alpha\epsilon}^{x+\beta\epsilon} f(x', \vec{\theta}) \, dx' $$
    [S1]
3.  **Locate Discontinuities via Samples:** Place two samples at each end of the kernel support, denoted as $f^+$ and $f^-$, which approximate the right and left limits of $f$ when $\epsilon$ is small [S1].
4.  **Approximate Gradient:** Use the finite difference between $f^+$ and $f^-$ and the function/gradient values at the sample pair to estimate the gradient [S1].
5.  **Handle Branching (Sub-surface Differentiation):** For functions composed of sub-surfaces (e.g., via min/max), if a ray hits an intersection of $f_0$ and $f_1$:
    *   Apply AD to the original function $f$ (equivalent to differentiating the chosen sub-surface $f_0$) [S1].
    *   To differentiate the alternative sub-surface $f_1$, find the condition $c^*$ with the minimum absolute difference on both sides of the comparison [S1].
    *   If $c^*$ evaluates to branch $f_0$, invert every condition where $f_0$ gets chosen to force evaluation of $f_1$ [S1].
6.  **Add Noise (Optional):** Add per-pixel random noise to Dirac parameters to make discontinuities observable in more pixel locations during optimization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adelta_gradient(f, x, theta, epsilon, alpha, beta):
    # Step 1: Define kernel bounds along the sampling axis
    x_left = x - alpha * epsilon
    x_right = x + beta * epsilon
    
    # Step 2: Sample at the ends of the kernel support
    # f_plus and f_minus approximate the right and left limits of f
    f_plus = f(x_right, theta)
    f_minus = f(x_left, theta)
    
    # Step 3: Compute pre-filtered function value
    kernel_width = (alpha + beta) * epsilon
    f_hat = (f_plus + f_minus) / 2.0
    
    # Step 4: Estimate gradient using finite difference and AD
    # Compute gradients of the samples with respect to theta using standard reverse-mode AD [G]
    grad_f_plus = compute_ad_gradient(f_plus, theta)
    grad_f_minus = compute_ad_gradient(f_minus, theta)
    
    # Approximate the gradient of the pre-filtered function
    # Based on Assumption A2 and finite difference approximation [S1]
    grad_f_hat = (grad_f_plus + grad_f_minus) / 2.0
    
    return grad_f_hat

def compute_ad_gradient(value, params):
    # Standard reverse-mode automatic differentiation [G]
    # Returns partial derivatives of value with respect to params
    return [value.gradient(p) for p in params]

def handle_branching(f, theta, conditions):
    # Identify the chosen sub-surface f0 by current branching
    f0 = evaluate_branch(f, theta, conditions)
    
    # Apply AD to f (equivalent to differentiating f0)
    grad_f0 = compute_ad_gradient(f0, theta)
    
    # Find the condition c* with minimum absolute difference on both sides [S1]
    c_star = find_closest_decision(conditions)
    
    # If c* evaluates to branch f0, invert every condition where f0 gets chosen
    if evaluates_to(c_star, f0):
        inverted_conditions = invert_conditions(conditions, f0)
        f1 = evaluate_branch(f, theta, inverted_conditions)
        grad_f1 = compute_ad_gradient(f1, theta)
        return grad_f0, grad_f1
        
    return grad_f0, None

def evaluate_branch(f, theta, conditions):
    # Evaluates f by applying current boolean conditions to select branches
    return f(x, theta)

def find_closest_decision(conditions):
    # Finds condition c* with minimum absolute difference on both sides of comparison [S1]
    min_diff = float('inf')
    c_star = None
    for cond in conditions:
        diff = abs(cond.left_val - cond.right_val)
        if diff < min_diff:
            min_diff = diff
            c_star = cond
    return c_star

def evaluates_to(condition, branch):
    return condition.result == branch

def invert_conditions(conditions, branch):
    return [~cond if cond.result == branch else cond for cond in conditions]
```

**Parameters:**
*   $\epsilon$: Kernel width. Small enough for $f^+$ and $f^-$ to approximate limits [S1].
*   $\alpha, \beta$: Non-negative constants for kernel location, $\alpha + \beta > 0$ [S1].
*   $N$: Number of min/max operators, determining search complexity $O(N)$ for finding $c^*$ [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** $\epsilon$ must be small enough for the approximation to hold, as the error is first-order in the step size for sufficiently small steps [S1].
*   **Branching Artifacts:** Setting values to infinity/negative infinity to force branch switching introduces artifacts if the value is used elsewhere [S1].
*   **Random Variables:** Combining random variables with the RaymarchingLoop primitive violates key assumptions (tangency/zero set) and generates large variance, making the specialized rule invalid [S1].

## Subtopics

### AD-based sub-surface differentiation with compiler branch modification
This variant handles differentiation through branching operations (min/max) in sub-surface rendering [S1]. It identifies the chosen sub-surface $f_0$ and applies AD to it [S1]. To differentiate the intersecting sub-surface $f_1$, it finds the condition $c^*$ with the minimum absolute difference and inverts conditions where $f_0$ is chosen to force evaluation of $f_1$ [S1]. This avoids artifacts from clamping values and has a search complexity of $O(N)$ where $N$ is the number of min/max operators [S1].

## Operating characteristics
*   **Time Complexity:** $O(1)$ with respect to the number of parameters $n$ when combined with reverse-mode AD, similar to standard AD but distinct from Finite Difference which is $O(n)$ [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Outperforms baselines in convergence and efficiency for procedural shader programs [S1].
*   **Strengths:** Handles arbitrary programs including non-invertible functions and discontinuity compositions, which TEG cannot handle without manual inversion [S1]. First-order correctness guarantee for a broad class of functions [S1].
*   **Limitations:** Relies on assumptions A1-A3; may fail if discontinuities are not projected to sampling axes or if sample frequency is too low [S1].
*   **When to Use:** When optimizing parameters for procedural shaders with discontinuities, especially when the program contains non-invertible functions or complex discontinuity compositions [S1].
*   **When Not to Use:** When random variables are combined with the RaymarchingLoop primitive, as it violates key assumptions and generates large variance [S1].

## Background
Adelta was introduced by Yuting Yang, Connelly Barnes, Andrew Adams, and Adam Finkelstein in 2022 [S1]. It was developed to address the limitations of traditional AD in graphics, which ignores discontinuities, and other methods like TEG, which require differentiable/invertible functions [S1]. The method is implemented in a compiler targeting Halide, TensorFlow, and PyTorch, and outputs GLSL shaders for interactive editing [S1]. It is used in procedural shader optimization to match target images [S1].

## Sources
[S1] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
[S2] 基于物理的可微渲染综述, https://www.cjig.cn/zh/article/doi/10.11834/jig.230715/, fetched 2026-10-30
