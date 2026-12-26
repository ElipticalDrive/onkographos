# Forward-Mode Automatic Differentiation

Also called: Forward Differentiation, Forward mode differentiation, Tangent Mode AD, Tape-based Automatic Differentiation, Tracing (Automatic Differentiation), Wengert tape, computation graph

## Overview
Forward-mode automatic differentiation (AD) computes derivatives by propagating tangent vectors from input parameters to output variables through the computational graph, evaluating the chain rule locally at each operation [S1, S2][S6, unofficial]. It solves the problem of obtaining exact gradients without the truncation errors of finite differences or the symbolic explosion of symbolic differentiation [S3, unofficial][S1]. Unlike reverse-mode AD (backpropagation), which is efficient for high-dimensional inputs and scalar outputs, forward-mode is efficient when the input dimension is low and the output dimension is high, making it suitable for optimizing a few scene parameters (e.g., camera pose) but infeasible for high-dimensional fields like transfer functions or volumetric densities [S1, S2][S6, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A primal computational graph representing a function $f: \mathbb{R}^d \to \mathbb{R}^m$, where $d$ is the number of input parameters and $m$ is the number of outputs [S1].
- **Output:** The primal values of the outputs and their derivatives (Jacobian rows) with respect to the selected input parameters [S1].

**Data Structures:**
The core data structure is the **forward variable** (or dual number), which wraps a primal value and its derivative(s) [S2][S3, unofficial].
- **Dual Number Structure:** A struct `dual<Scalar, Dimension>` containing:
  - `value_`: The primal scalar value.
  - `grad_`: A vector of size `Dimension` storing the partial derivatives with respect to each input parameter [S3, unofficial].
- **Tape/Graph:** In tracing-based implementations, a Wengert tape records the sequence of operations and dependencies [S5]. The tape ignores control flow constructs, storing unrolled versions of loops and taken branches [S5].

**Parameters:**
- $p$: The number of parameters for which derivatives are computed. The derivative vector size is $p$ [S2][S6, unofficial].
- $d$: The total number of input variables in the function [S1].

**Algorithm Steps:**
1. **Initialization:**
   - Constant variables are initialized with zero derivative: $\tilde{x}_{\text{const}} = \langle x_{\text{const}}, \mathbf{0} \rangle$ [S2].
   - Parameters of interest are initialized with unit derivative: $\tilde{w} = \langle w, 1 \rangle$ [S2]. For multiple parameters, derivative vectors are initialized with 1 at the corresponding index and 0 elsewhere (e.g., $dx_0 = \{1, 0\}$) [S1].
   - If computing derivatives for multiple parameters, the derivative vector is extended to size $p$ [S2].

2. **Primal Evaluation & Derivative Propagation:**
   - Traverse the computational graph from inputs to outputs [S1].
   - For each operation $c = f(a, b)$, compute the primal value and the derivative simultaneously using the chain rule:
     $$ \tilde{c} = \tilde{f}(\tilde{a}, \tilde{b}) = \left\langle f(a, b), \frac{\partial f}{\partial a} \frac{da}{dw} + \frac{\partial f}{\partial b} \frac{db}{dw} \right\rangle $$
     [S2]
   - Elementary operations are implemented via operator overloading or specific derivative functions:
     - **Addition:** $\tilde{c} = \tilde{a} + \tilde{b} \implies c = a + b, \quad \frac{dc}{dw} = \frac{da}{dw} + \frac{db}{dw}$ [S3, unofficial].
     - **Multiplication:** $\tilde{c} = \tilde{a} \cdot \tilde{b} \implies c = a \cdot b, \quad \frac{dc}{dw} = a \frac{db}{dw} + b \frac{da}{dw}$ [S3, unofficial].
     - **Division:** $\tilde{c} = \tilde{a} / \tilde{b} \implies c = a / b, \quad \frac{dc}{dw} = \frac{b \frac{da}{dw} - a \frac{db}{dw}}{b^2}$ [S3, unofficial].
     - **Elementary Functions:** e.g., $\tilde{c} = \sin(\tilde{a}) \implies c = \sin(a), \quad \frac{dc}{dw} = \cos(a) \frac{da}{dw}$ [S3, unofficial].

3. **Latent Variable Handling (Optional):**
   - If scene parameters depend on other latent variables, gradients must be propagated from the latent variable to the parameters before rendering to ensure the computational graph is correctly traced [S7, S8].
   - Use flags like `dr.ADFlag.ClearEdges` to ensure gradient values are kept in all variables during traversal, preventing leaf nodes from having their gradients zeroed out if they depend on other differentiable parameters [S8].

4. **Result Extraction:**
   - The final derivatives are extracted from the output forward variables, which contain the accumulated derivatives with respect to the inputs [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Definition of Forward Variable
class fvar:
    def __init__(self, value, derivatives):
        self.value = value
        self.derivatives = derivatives # Vector of size p

    def __add__(self, other):
        # Addition: c = a + b
        new_value = self.value + other.value
        new_derivs = [self.derivatives[i] + other.derivatives[i] for i in range(len(self.derivatives))]
        return fvar(new_value, new_derivs)

    def __mul__(self, other):
        # Multiplication: c = a * b
        # Chain rule: dc/dw = a * db/dw + b * da/dw
        new_value = self.value * other.value
        new_derivs = [self.value * other.derivatives[i] + other.value * self.derivatives[i] for i in range(len(self.derivatives))]
        return fvar(new_value, new_derivs)

    def sin(self):
        # Sine: c = sin(a)
        # Chain rule: dc/dw = cos(a) * da/dw
        new_value = math.sin(self.value)
        new_derivs = [math.cos(self.value) * self.derivatives[i] for i in range(len(self.derivatives))]
        return fvar(new_value, new_derivs)

# Example: Differentiating f(x) = x * sin(x) with respect to x
# Initialize x with derivative 1 (assuming single parameter)
x_val = 1.5
x_derivs = [1.0] # Derivative of x w.r.t x
x = fvar(x_val, x_derivs)

# Compute primal and derivative
y = x * x.sin() # y = x * sin(x)

# Result
print(y.value)   # Primal result
print(y.derivatives) # Derivative result: sin(x) + x*cos(x)
```

**Edge Cases and Pitfalls:**
- **High Dimensionality:** Forward mode becomes unfeasible for high-dimensional inputs (e.g., 3D volumetric fields, large transfer functions) because the number of parameters $p$ is large, requiring the process to be repeated for each parameter or significantly extending the derivative array [S2][S6, unofficial].
- **Control Flow:** Differentiating long-running loops can be challenging in tracing-based AD, as the trace unrolls loops, potentially causing memory issues or excessive compilation time [S5].
- **Visualization:** Gradient values are not necessarily within $[0, 1]$. Directly displaying them as RGB floats will clip or distort the image; use colormaps and clamp display ranges [S7, S8].
- **Latent Variables:** If gradients of latent variables are not propagated to scene parameters before rendering, the loop tracing may destroy parts of the computational graph, resulting in incorrect gradients [S8].

## Subtopics

### [Dual Number Automatic Differentiation for Scalar Fields](5494-dual-number-automatic-differentiation-for-scalar-fields.md)
This method computes the exact gradient of a scalar field $f(\mathbf{p})$ at a point $\mathbf{p}$ by evaluating the field using forward-mode AD with dual numbers. It serves as an alternative to finite differences, providing exact derivatives without truncation error. It is particularly useful for scalar fields where the computational cost of the field evaluation is low relative to the derivative computation overhead.

### [Tracing-based Automatic Differentiation with Dynamic Compilation](11558-tracing-based-automatic-differentiation-with-dynamic-compila.md)
This method ingests computation via tracing (Wengert tape) but combines it with dynamic compilation and function-level differentiation to produce output resembling source transformation AD. It solves the problem of high compilation overhead and poor runtime performance in dynamic dispatch scenarios common in differentiable rendering by dynamically specializing differential algorithms to the scene and problem statement while removing redundant steps introduced by the AD transformation.

### Attached Derivatives via Ray Jacobians
A mechanism to handle scene parameters that affect path geometry (attached derivatives) [S9, unofficial]. A perturbation of a surface shifts intersection points, changing incident/outgoing directions and shifting subsequent vertices [S9, unofficial]. PRB handles this using forward-mode differentiation over a local parameterization of each ray segment [S9, unofficial]. At each vertex during the primal pass, forward-mode AD yields a local Jacobian $J_i^{\text{ray}} = \frac{\tilde{p}_{i+1}}{\tilde{p}_i} \tilde{R}^{4 \times 4}$, describing how a perturbation of the current ray segment shifts the next one [S9, unofficial]. The accumulated Jacobian is built incrementally during the primal pass by a single matrix multiplication per vertex, requiring only one 4x4 matrix of running storage [S9, unofficial].

## Operating characteristics
- **Time Complexity:** $O(d)$ times the time complexity of the original algorithm, where $d$ is the number of input variables [S1]. Computational complexity scales linearly with the number of parameters $p$ [S2][S6, unofficial].
- **Memory Complexity:** $O(np)$, where $n$ is the size of intermediate results (e.g., $W \times H \times 4$ for RGB$\alpha$ images) and $p$ is the number of parameters [S2][S6, unofficial]. In ray tracing contexts with attached derivatives, only one 4x4 matrix of running storage is required for the accumulated Jacobian [S9, unofficial].
- **Performance:** Efficient for functions with few input variables (e.g., camera pose optimization with 2-6 parameters) [S1, S2][S6, unofficial]. Inefficient for high-dimensional inputs like transfer functions or volumetric fields [S2][S6, unofficial].
- **Strengths:** Exact derivatives without truncation error; simpler implementation than source transformation; suitable for visualization of individual parameter effects [S1, S7].
- **Limitations:** Unfeasible for high-dimensional inputs; runtime overheads dominate in scalar programs; tracing overheads in iterative computations [S5][S6, unofficial].
- **When to Use:** When the number of input parameters is small and the number of outputs is large (e.g., optimizing camera position, visualizing parameter sensitivity) [S1, S2, S7].
- **When Not to Use:** When the number of input parameters is large (e.g., optimizing a 3D volume or large transfer function) [S2][S6, unofficial].

## Background
Forward-mode automatic differentiation was introduced as a method to compute derivatives by recursively applying the chain rule to elementary operations, using intermediate values to factor common subexpressions [S1]. It is historically used in optimal control (linear quadratic regulators, trajectory optimization) and robotics toolboxes [S4]. In the context of differentiable rendering, it has been applied to direct volume rendering for viewpoint selection and scalar field gradient computation [S2][S6, unofficial]. The tracing-based approach, popularized by tools like PyTorch, allows for dynamic differentiation of complex control flows [S1, S5].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] Differentiable Direct Volume Rendering, https://arxiv.org/abs/2107.12672v1, fetched 2026-10-26
[S3] planaria/dmc, https://github.com/planaria/dmc, fetched 2026-10-26 (unofficial)
[S4] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S5] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S6] (PDF) Differentiable Direct Volume Rendering - ResearchGate, https://www.researchgate.net/publication/353510271_Differentiable_Direct_Volume_Rendering, fetched 2026-10-30 (unofficial)
[S7] Forward inverse rendering, https://mitsuba.readthedocs.io/en/stable/src/inverse_rendering/forward_inverse_rendering.html, fetched 2026-10-29
[S8] Forward inverse rendering, https://mitsuba.readthedocs.io/en/latest/src/inverse_rendering/forward_inverse_rendering.html, fetched 2026-10-29
[S9] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)
