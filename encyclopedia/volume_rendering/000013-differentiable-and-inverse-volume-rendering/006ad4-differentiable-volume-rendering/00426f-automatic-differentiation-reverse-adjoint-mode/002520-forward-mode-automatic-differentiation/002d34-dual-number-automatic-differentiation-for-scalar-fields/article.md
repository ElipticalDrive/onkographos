# Dual Number Automatic Differentiation for Scalar Fields

Also called: Exact Normals via Forward Automatic Differentiation, Forward-mode AD via dual numbers, dual_object gradient computation

## Overview
This method computes the exact gradient of a scalar field $f(\mathbf{p})$ at a point $\mathbf{p}$ by evaluating the field using forward-mode automatic differentiation (AD) with dual numbers [S1, S2, unofficial]. It serves as an alternative to finite differences, providing exact derivatives without truncation error [S2, unofficial].

## How it works
**Inputs:** A point $\mathbf{p} = (x, y, z)$ and a scalar field function $f: \mathbb{R}^3 \to \mathbb{R}$ [S1, S2, unofficial].
**Outputs:** The normalized gradient vector $\mathbf{n} = \nabla f(\mathbf{p}) / \|\nabla f(\mathbf{p})\|$ [S2, unofficial].

**Data Structures:**
The method relies on a dual number type `dual_type` (or `autodiff::Real<1, T>`) which stores a value and a gradient vector [S1, S2, unofficial].
*   `value`: The scalar result of the field evaluation.
*   `gradient`: A 3D vector storing partial derivatives with respect to the input coordinates.
*   The base class `object<Scalar>` declares pure virtual methods `value_grad()` returning `dual_type` and `value()` returning `scalar_type` [S1, unofficial]. Derived classes use the Curiously Recurring Template Pattern (CRTP) via `derived()` to implement these [S1, unofficial].

**Steps:**
1.  Construct three dual numbers representing the point $\mathbf{p}$ perturbed along each axis [S1, S2, unofficial]:
    *   $dx = \text{dual}(p.x, (1, 0, 0))$
    *   $dy = \text{dual}(p.y, (0, 1, 0))$
    *   $dz = \text{dual}(p.z, (0, 0, 1))$
2.  Pack the dual numbers into a dual vector $\mathbf{dp}$ and pass it to the scalar field evaluation function [S1, unofficial]. Source [S2, unofficial] alternatively passes them individually as wrapped types to an AD API.
3.  Evaluate the scalar field $f$ using the dual number inputs [S1, S2, unofficial]. The AD engine propagates the derivative information through the arithmetic operations of $f$ [S1, unofficial].
4.  Extract the partial derivatives from the gradient components of the result using the AD API [S2, unofficial]:
    *   $n_x = \text{derivative}(f, \text{wrt}(x), \text{at}(x, y, z))$
    *   $n_y = \text{derivative}(f, \text{wrt}(y), \text{at}(x, y, z))$
    *   $n_z = \text{derivative}(f, \text{wrt}(z), \text{at}(x, y, z))$
5.  Normalize the gradient vector [S2, unofficial]:
    $$ \mathbf{n} = \frac{(n_x, n_y, n_z)}{\sqrt{n_x^2 + n_y^2 + n_z^2}} $$
6.  Return $\mathbf{n}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_normal(p, field_func):
    x, y, z = p
    # Step 1: Construct dual numbers for each axis
    dx = Dual(x, (1.0, 0.0, 0.0))
    dy = Dual(y, (0.0, 1.0, 0.0))
    dz = Dual(z, (0.0, 0.0, 1.0))
    
    # Step 2 & 3: Pack dual numbers and evaluate the scalar field
    # The field_func must propagate derivatives via operator overloading
    dp = (dx, dy, dz)
    res = field_func(dp)
    
    # Step 4: Extract partial derivatives from the gradient component of the result
    nx = res.gradient[0]
    ny = res.gradient[1]
    nz = res.gradient[2]
    
    # Step 5: Normalize
    norm_sq = nx*nx + ny*ny + nz*nz
    if norm_sq == 0.0:
        return (0.0, 0.0, 0.0) # [G] Default fallback for zero gradient
    nn = 1.0 / math.sqrt(norm_sq)
    return (nx * nn, ny * nn, nz * nn)

class Dual: # [G] Standard forward-mode AD dual number implementation
    def __init__(self, value, gradient):
        self.value = value
        self.gradient = gradient
    def __add__(self, other):
        if isinstance(other, Dual):
            return Dual(self.value + other.value, (self.gradient[0]+other.gradient[0], self.gradient[1]+other.gradient[1], self.gradient[2]+other.gradient[2]))
        return Dual(self.value + other, self.gradient)
    def __radd__(self, other): return self.__add__(other)
    def __mul__(self, other):
        if isinstance(other, Dual):
            return Dual(self.value * other.value, (self.gradient[0]*other.value + self.value*other.gradient[0], self.gradient[1]*other.value + self.value*other.gradient[1], self.gradient[2]*other.value + self.value*other.gradient[2]))
        return Dual(self.value * other, (self.gradient[0]*other, self.gradient[1]*other, self.gradient[2]*other))
    def __rmul__(self, other): return self.__mul__(other)
    def __pow__(self, n):
        if isinstance(n, int):
            return Dual(self.value ** n, (n * self.value**(n-1) * self.gradient[0], n * self.value**(n-1) * self.gradient[1], n * self.value**(n-1) * self.gradient[2]))
        raise NotImplementedError
```

**Parameters:**
*   `VertexProperty("normal", fname="compute_normal", dtype="T", shape=("dim",))`: Registers the computed normal as a vertex property in the rendering pipeline [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** If $\|\nabla f\| = 0$, normalization fails [G].
*   **Discontinuities:** Standard forward-mode AD assumes differentiability and fails for discontinuous functions because it treats the function as continuous locally [S3].

## Subtopics

### Multiplication Rule for Discontinuous Functions
A specialized derivative rule for the product of two discontinuous functions, such as $H(x+\theta) \times H(x+\theta)$, where $H$ is the Heaviside step function [S3]. Standard AD fails here because it treats the function as continuous, leading to incorrect results (zero or $1/\epsilon$) due to bias toward one side of the branch [S3]. This rule samples on both sides of the discontinuity to handle singularities robustly [S3]. The formula is:
$$ \frac{\partial \hat{f}}{\partial \theta} = \frac{H_+ + H_-}{2} \frac{1}{|2\epsilon|} = \frac{1}{2|2\epsilon|} $$
where $H_+$ and $H_-$ are the Heaviside values on either side of the discontinuity [S3]. This rule assumes at most one discontinuity in the local region; interactions between intermediate values depending on the same discontinuity can lead to multiplications where both arguments are discontinuous, which remains problematic [S3].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance: Not given in the sources.
Strengths: Exact derivatives, no need for step-size tuning (unlike finite differences), compatible with complex scalar field implementations via operator overloading [S1, S2, unofficial].
Limitations: Fails for discontinuous functions without special handling (see Subtopics) [S3]. Requires the scalar field function to be implemented with AD-compatible types [S1, S2, unofficial].
When to use: When exact normals are required for differentiable volume rendering or ray marching, and the scalar field is smooth [S1, S2, unofficial].
When not to use: When the scalar field contains discontinuities and the special multiplication rule is not implemented [S3].

## Background
The method originates from the use of forward-mode automatic differentiation for computing vertex normals in implicit surface rendering [S2, unofficial]. It is implemented in libraries such as `cupmb` (CUDA-based) and `dmc` (planaria/dmc) [S1, S2, unofficial]. The approach leverages the CRTP pattern for efficient dual number implementation [S1, unofficial]. The challenge of discontinuities in AD for rendering was further explored in work on differentiable rendering with discontinuous functions, highlighting the need for specialized rules like the multiplication rule for step functions [S3].

## Sources
[S1] planaria/dmc, https://github.com/planaria/dmc, fetched 2026-10-26 (unofficial)
[S2] keckj/cupmb, https://github.com/keckj/cupmb, fetched 2026-10-28 (unofficial)
[S3] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
