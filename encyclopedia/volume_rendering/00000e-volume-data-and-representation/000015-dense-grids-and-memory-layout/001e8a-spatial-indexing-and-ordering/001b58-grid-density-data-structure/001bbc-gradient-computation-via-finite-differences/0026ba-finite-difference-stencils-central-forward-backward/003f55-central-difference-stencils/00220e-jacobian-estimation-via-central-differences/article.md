# Jacobian Estimation via Central Differences

Also called: Central Difference Jacobian, Finite Difference Jacobian

## Overview
This method estimates the 3x3 Jacobian matrix of a deformation field by computing central finite differences of the function's output with respect to its spatial inputs [S1, unofficial]. It serves as the foundational linear approximation for transforming gradients and normals between computational and physical spaces in volume rendering and mesh deformation [S2, unofficial]. It builds on [Central Difference Stencils](9968-central-difference-stencils.md) and is distinguished from forward or backward differences by its symmetric sampling, which reduces bias at the cost of requiring two function evaluations per dimension [G].

## How it works
**Inputs:**
- A differentiable vector-valued function $f: \mathbb{R}^3 \to \mathbb{R}^3$, often denoted as `simpleBrush` in implementation contexts [S1, unofficial].
- A query point $p \in \mathbb{R}^3$ [G].
- Additional parameters required by $f$ (e.g., `force`), collectively denoted as $\theta$ [S1, unofficial].
- A scalar step size $\epsilon$ (EPSILON) [S1, unofficial].

**Outputs:**
- A $3 \times 3$ Jacobian matrix $J \in \mathbb{R}^{3 \times 3}$, where the columns are the partial derivatives of $f$ with respect to $x, y, z$ at $p$ [S1, unofficial].

**Data Structures:**
- The matrix $J$ is typically stored as a column-major or row-major array of 9 floats [G]. In the reference implementation, it is constructed from three column vectors `grad_x`, `grad_y`, `grad_z` [S1, unofficial].

**Steps:**
1. Define the perturbation vectors for each axis:
   $$ \delta_x = (\epsilon, 0, 0) $$
   $$ \delta_y = (0, \epsilon, 0) $$
   $$ \delta_z = (0, 0, \epsilon) $$
2. Evaluate the function at the perturbed points:
   $$ f_{+x} = f(p + \delta_x, \theta) $$
   $$ f_{-x} = f(p - \delta_x, \theta) $$
   $$ f_{+y} = f(p + \delta_y, \theta) $$
   $$ f_{-y} = f(p - \delta_y, \theta) $$
   $$ f_{+z} = f(p + \delta_z, \theta) $$
   $$ f_{-z} = f(p - \delta_z, \theta) $$
3. Compute the central difference approximations for the partial derivatives (columns of the Jacobian):
   $$ \text{grad}_x = \frac{f_{+x} - f_{-x}}{2\epsilon} $$
   $$ \text{grad}_y = \frac{f_{+y} - f_{-y}}{2\epsilon} $$
   $$ \text{grad}_z = \frac{f_{+z} - f_{-z}}{2\epsilon} $$
4. Construct the Jacobian matrix $J$ using these vectors as columns [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __truediv__(self, scalar): return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)

class Mat3:
    def __init__(self, col_x, col_y, col_z):
        self.col_x, self.col_y, self.col_z = col_x, col_y, col_z

def estimate_jacobian_central_diff(f, pos, params, epsilon):
    # Define perturbation vectors
    dx = Vec3(epsilon, 0.0, 0.0)
    dy = Vec3(0.0, epsilon, 0.0)
    dz = Vec3(0.0, 0.0, epsilon)
    
    # Evaluate function at perturbed points
    f_pos_plus_x = f(pos + dx, params)
    f_pos_minus_x = f(pos - dx, params)
    
    f_pos_plus_y = f(pos + dy, params)
    f_pos_minus_y = f(pos - dy, params)
    
    f_pos_plus_z = f(pos + dz, params)
    f_pos_minus_z = f(pos - dz, params)
    
    # Compute central differences
    grad_x = (f_pos_plus_x - f_pos_minus_x) / (2.0 * epsilon)
    grad_y = (f_pos_plus_y - f_pos_minus_y) / (2.0 * epsilon)
    grad_z = (f_pos_plus_z - f_pos_minus_z) / (2.0 * epsilon)
    
    # Construct matrix from columns
    J = Mat3(grad_x, grad_y, grad_z)
    
    return J
```

**Parameters:**
- $\epsilon$ (EPSILON): The step size for finite differences [S1, unofficial]. The optimal value balances truncation error (decreasing with smaller $\epsilon$) and round-off error (increasing with smaller $\epsilon$) [G]. Typical values depend on the scale of the input domain and floating-point precision [G]. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Singularity:** If the deformation field is non-differentiable at $p$, the central difference will converge to a subgradient or noisy estimate [G].
- **Precision Loss:** If $\epsilon$ is too small, $f(p+\delta) - f(p-\delta)$ may suffer from catastrophic cancellation in floating-point arithmetic [G].
- **Boundary Conditions:** If $p$ is near the boundary of the domain where $f$ is defined, $p \pm \delta$ may fall outside valid bounds [G].

## Subtopics

### [Jacobian Normalization for ODE Step](2946-jacobian-normalization-for-ode-step.md)
This variant computes the normalized direction vector for an Ordinary Differential Equation (ODE) solver by applying the inverse of the estimated Jacobian matrix to a base direction vector. It differs from raw Jacobian estimation by performing the matrix inversion and vector normalization required for stable stepping [G]. It is chosen when tracing paths through a deformation field where the local scaling and rotation must be accounted for to maintain step consistency.

### [Flow Jacobian Decomposition](10525-flow-jacobian-decomposition.md)
Flow Jacobian Decomposition splits the 3x3 Jacobian matrix of a displacement field into symmetric and antisymmetric parts to isolate local geometric deformation (strain) from rigid-body rotation. It is chosen when analyzing the physical nature of the flow or deformation, separating stretching/compression from rotation.

### Jacobian Approximation via Central Differences
This variant approximates the Jacobian using central differences of adjacent vertices in computational and physical space [S2, unofficial]. It is used in the context of resampling scalar values on regular grids with sliding interfaces, where the computational space is regular but the physical space is deformed [S2, unofficial]. It differs from the point-wise estimation by operating on discrete grid vertices to facilitate grid traversal and interpolation [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per evaluation, requiring 6 function evaluations of $f$ and 6 vector additions/subtractions [G].
- **Memory Complexity:** $O(1)$, storing only the perturbed positions and the resulting matrix [G].
- **Accuracy:** Not given in the sources.
- **Strengths:** Symmetric error distribution, higher accuracy for smooth fields, simple implementation [G].
- **Limitations:** Requires 6x more function evaluations than forward differences; sensitive to $\epsilon$ selection; fails for non-differentiable functions [G].
- **When to use:** When high accuracy is needed for smooth deformation fields and function evaluation cost is moderate [G].
- **When not to use:** When function evaluations are extremely expensive (consider forward differences or analytical gradients); when the function is non-smooth [G].

## Background
The method originates from the application of finite difference methods to estimate derivatives of deformation fields in computer graphics and volume rendering [G]. It is explicitly used in the `ntsl-graphics` project to estimate the Jacobian of a `simpleBrush` function for deformation [S1, unofficial]. It is also referenced in the context of interactive volume rendering with ray tracing, where the Jacobian is approximated using central differences of adjacent vertices to transform between computational and physical space for resampling [S2, unofficial].

## Sources
[S1] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
