# Function Composition Gradient Rule for Discontinuous Functions

Also called: Heaviside composition rule, Two-branch composition gradient

## Overview
This method provides a gradient approximation for composite functions $f = h(g)$ where $h$ is continuous but $g$ is discontinuous, addressing the failure of standard automatic differentiation at discontinuity boundaries [S1]. It sets itself apart from the parent [Heaviside Step Derivative Approximation](20427-heaviside-step-derivative-approximation.md) by generalizing the two-sided sampling principle to arbitrary continuous outer functions $h$, rather than limiting the approximation to the Heaviside step function itself [S1].

## How it works
**Inputs and Outputs:**
- Input: A composite function $f(\mathbf{x}, \boldsymbol{\theta}) = h(g(\mathbf{x}, \boldsymbol{\theta}))$, where $g$ is discontinuous with respect to parameters $\boldsymbol{\theta}$ and $h$ is continuous [S1].
- Output: The approximate gradient $\frac{\partial \hat{f}}{\partial \theta_i}$ for each parameter $\theta_i$ [S1].

**Data Structures:** Not given in the sources.

**Parameters:**
- $\alpha, \beta$: Kernel boundary weights defining the sampling offsets [S1].
- $\varepsilon$: Filtering kernel width or sampling step size [S1].
- Typical values are Not given in the sources.

**Steps:**
1. Identify composition $f = h(g)$ where $h$ is continuous and $g$ is discontinuous [S1].
2. Sample $g$ at the left and right boundaries of the filtering kernel centered at the current evaluation point $x$: $g^+ = g(x + \beta\varepsilon)$ and $g^- = g(x - \alpha\varepsilon)$ [S1].
3. Compute $f^+ = h(g^+)$ and $f^- = h(g^-)$ [S1].
4. Calculate the standard pre-filtered gradient of the inner discontinuous function $\frac{\partial \hat{g}}{\partial \theta_i}$ [S1].
5. Approximate the gradient as $\frac{\partial \hat{f}}{\partial \theta_i} \approx \frac{f^+ - f^-}{g^+ - g^-} \cdot \frac{\partial \hat{g}}{\partial \theta_i}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def function_composition_gradient_rule(g_func, h_func, x, theta, epsilon, alpha=0.5, beta=0.5):
    # Step 2: Sample boundaries
    g_plus = g_func(x + beta * epsilon, theta)
    g_minus = g_func(x - alpha * epsilon, theta)
    
    # Step 3: Evaluate outer function
    f_plus = h_func(g_plus)
    f_minus = h_func(g_minus)
    
    # Step 4: Compute inner gradient d(g_hat)/d(theta)
    # The sources do not specify how to compute the pre-filtered gradient of g.
    # This value is obtained from the parent Heaviside Step Derivative Approximation method.
    grad_g = 0.0  # The sources do not specify the implementation for the pre-filtered gradient of g; it is obtained from the parent method.
    
    # Step 5: Approximate composite gradient
    denom = g_plus - g_minus
    if abs(denom) < 1e-9:
        # Fallback when denominator vanishes (no discontinuity crossed or degenerate)
        # [G] Use standard chain rule at center point if g is continuous here
        g_center = g_func(x, theta)
        h_prime = (h_func(g_center + 1e-5) - h_func(g_center - 1e-5)) / 2e-5
        grad_f = h_prime * grad_g
    else:
        grad_f = (f_plus - f_minus) / denom * grad_g
        
    return grad_f
```

**Edge Cases and Pitfalls:**
- **Naive AD Bias:** Naively applying the standard AD chain rule to $f = H(x + \theta)^2$ yields $\frac{\partial f}{\partial \theta} = 2H(x + \theta)\frac{\partial H}{\partial \theta}$, which is biased to one branch and incorrect at the discontinuity [S1].
- **Denominator Zero:** If $g^+ = g^-$, the denominator vanishes, which occurs if the discontinuity is not within the kernel or if the function is locally constant [S1].
- **Higher-Order Roots:** Discontinuities with roots of order $n \ge 2$ are excluded from the domain of correctness for this first-order approximation [S1].

## Subtopics

### [Adelta (Autodiff for Discontinuous Programs)](20434-adelta-autodiff-for-discontinuous-programs.md)
Adelta is a compiler-based approach that extends reverse-mode automatic differentiation to arbitrary programs involving discontinuities by approximating the prefiltered gradient over a 1D box kernel oriented along a sampling axis. Unlike traditional AD which ignores gradients at discontinuities, or finite difference which scales linearly with parameter count, Adelta handles discontinuities with $O(1)$ complexity relative to the number of parameters. It differs from this method by providing a concrete implementation via a domain-specific language (DSL) and specific gradient rules for Dirac parameters, and from [Smoothing Function for Discontinuity Handling](20528-smoothing-function-for-discontinuity-handling.md) by using a 1D box kernel convolution rather than general smoothing functions.

### [Smoothing Function for Discontinuity Handling](20528-smoothing-function-for-discontinuity-handling.md)
This method replaces discontinuous Boolean checks, such as occlusion tests and convergence criteria in ray tracing, with continuous, differentiable approximations to enable gradient-based optimization. It differs from [Adelta (Autodiff for Discontinuous Programs)](20434-adelta-autodiff-for-discontinuous-programs.md) by modifying the forward function itself via parameterized smoothing rather than using a specialized backward pass or delta-rule approximation for the gradient.

### Ternary Select Operator Gradient Rule
A gradient approximation rule for the ternary select operator $F = \text{select}(B, l, r)$ where $B$ is a Boolean condition [S1]. It handles branching in shaders by sampling Boolean values at kernel boundaries and identifying the active discontinuity clause [S1]. The number of inequality clauses $n$ decomposing $B$ determines the complexity, with no fixed limit imposed [S1]. If the Boolean condition is statically determined to be $C^0$ continuous (no runtime branching), the gradient rule falls back to standard automatic differentiation through the branching [S1].

## Operating characteristics
Not given in the sources.

## Background
The method originates from the "A $\delta$" paper, which introduces a framework for automatic differentiation of discontinuous programs [S1]. It was developed to address the limitations of standard reverse-mode AD in graphics and ray tracing, where discontinuities are common due to visibility tests, surface intersections, and branching logic [S1]. The specific composition rule is derived from the induction results for unary operators involving Heaviside steps and continuous atomic functions, ensuring first-order correctness at discontinuity points [S1].

## Sources
[S1] A $\delta$, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
