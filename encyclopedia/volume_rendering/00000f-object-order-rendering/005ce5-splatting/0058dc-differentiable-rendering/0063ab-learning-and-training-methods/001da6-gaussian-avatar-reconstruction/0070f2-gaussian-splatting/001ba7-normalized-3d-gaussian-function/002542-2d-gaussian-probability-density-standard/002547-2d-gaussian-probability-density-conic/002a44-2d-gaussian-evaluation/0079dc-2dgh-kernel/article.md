# 2DGH Kernel

Also called: Gaussian-Hermite Splatting Kernel

## Overview
The 2DGH kernel is a rendering primitive used in differentiable Gaussian splatting that replaces the standard isotropic Gaussian function with a product of a Gaussian envelope and a sum of Hermite polynomials [S1]. It solves the problem of poor geometry fitting and blurry edges inherent in standard 2D Gaussians by allowing sharper edge features and better representation of anisotropic shapes like mesh triangles [S1]. Unlike standard 2D Gaussian Evaluation which uses a single scalar opacity, the 2DGH kernel introduces optimizable coefficients for Hermite terms, enabling higher-fidelity shape reconstruction [S1].

## How it works
The kernel evaluates the contribution of a 2D Gaussian primitive at a given 2D point $\mathbf{x}$ in the projected plane [G]. It builds on [2D Gaussian Evaluation](4728-2d-gaussian-evaluation.md) by computing the exponent term $u(\mathbf{x})$ and $v(\mathbf{x})$ and then applying the Hermite expansion [G].

**Inputs and Outputs:**
- $\mathbf{x} = (u, v)$: The 2D coordinates in the local basis of the Gaussian, where $u$ and $v$ are the projections of the point onto the principal axes of the 2D Gaussian covariance [G].
- $c_{mn}$: A set of optimizable coefficients for the Hermite expansion [S1].
- $N, M$: The maximum rank numbers in the orthogonal directions [S1].
- Output: $f(\mathbf{x})$: The scalar value of the kernel at $\mathbf{x}$, representing the density or opacity contribution [S1].

**Data Structures:**
- Coefficients $c_{mn}$: Stored as a 2D array or flattened list of size $(M+1) \times (N+1)$ [G]. The indices correspond to the order of the Hermite polynomials in the $u$ and $v$ directions [G].
- Hermite Polynomials: Computed on-the-fly using the recurrence relation [S1].

**Numbered Steps:**
1. Compute the Gaussian envelope $\exp(-(u^2 + v^2)/2)$ [S1].
2. Compute Hermite polynomials $H_m(u)$ and $H_n(v)$ for $m \in [0, M]$ and $n \in [0, N]$ using the recurrence relation [S1].
3. Sum the products of the coefficients and Hermite polynomials: $\sum_{m=0}^M \sum_{n=0}^N c_{mn} H_m(u) H_n(v)$ [S1].
4. Multiply the envelope by the Hermite sum to obtain $f(\mathbf{x})$ [S1].

**Formulas:**
The kernel function is defined as [S1]:
$$f(\mathbf{x}) = \exp\left(-\frac{u^2 + v^2}{2}\right) \times \left( \sum_{m=0}^M \sum_{n=0}^N c_{mn} H_m(u) H_n(v) \right)$$
Where:
- $u, v$ are the normalized coordinates in the local basis [G].
- $H_k(x)$ is the $k$-th probabilist's Hermite polynomial [G].
- $c_{mn}$ are the learnable coefficients [S1].

**Hermite Polynomial Computation:**
The Hermite polynomials are computed using the recurrence relation [S1]:
$$H_{n+1}(x) = x H_n(x) - n H_{n-1}(x)$$
Base cases [S1]:
$$H_0(x) = 1$$
$$H_1(x) = x$$
Explicit forms for low orders [S1]:
- $H_0(x) = 1$
- $H_1(x) = x$
- $H_2(x) = x^2 - 1$
- $H_3(x) = x^3 - 3x$
- $H_4(x) = x^4 - 6x^2 + 3$
- $H_5(x) = x^5 - 10x^3 + 15x$
- $H_6(x) = x^6 - 15x^4 + 45x^2 - 15$
- $H_7(x) = x^7 - 21x^5 + 105x^3 - 105x$
- $H_8(x) = x^8 - 28x^6 + 210x^4 - 420x^2 + 105$

**Parameters:**
- Rank Configuration: The method uses a square arrangement where $N = M$ [S1].
- Default Setting: $N = M = 3$ [S1]. This results in $(3+1) \times (3+1) = 16$ coefficients per primitive [S1].
- The square arrangement ($N=M$) is chosen over the conventional pyramidal arrangement (where $N+M$ is constant) because it is found to be more efficient for a similar number of coefficients [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_2dgh_kernel(u: float, v: float, coeffs: list, max_rank: int) -> float:
    """
    Computes the 2DGH kernel value at point (u, v).
    
    Args:
        u (float): Normalized coordinate in u direction.
        v (float): Normalized coordinate in v direction.
        coeffs (list of lists): 2D array of coefficients c[m][n] of size (max_rank+1) x (max_rank+1).
        max_rank (int): The maximum rank N=M.
        
    Returns:
        float: The kernel value f(x).
    """
    # 1. Compute Gaussian envelope
    envelope = math.exp(-(u*u + v*v) / 2.0)
    
    # 2. Compute Hermite polynomials for u and v up to max_rank
    h_u = [0.0] * (max_rank + 1)
    h_v = [0.0] * (max_rank + 1)
    
    # Base cases for u
    h_u[0] = 1.0
    if max_rank >= 1:
        h_u[1] = u
        for i in range(2, max_rank + 1):
            h_u[i] = u * h_u[i-1] - (i-1) * h_u[i-2]
            
    # Base cases for v
    h_v[0] = 1.0
    if max_rank >= 1:
        h_v[1] = v
        for i in range(2, max_rank + 1):
            h_v[i] = v * h_v[i-1] - (i-1) * h_v[i-2]
            
    # 3. Compute the sum of Hermite products weighted by coefficients
    hermite_sum = 0.0
    for m in range(max_rank + 1):
        for n in range(max_rank + 1):
            hermite_sum += coeffs[m][n] * h_u[m] * h_v[n]
            
    # 4. Final result
    return envelope * hermite_sum
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The kernel is defined over the entire 2D plane, but in rasterization, it is typically clamped to the bounding box of the splat [G]. The Gaussian envelope ensures values decay rapidly, but the Hermite terms can introduce negative values or overshoots near the edges, which is the intended feature for sharp edges [S1].
- **Degenerate Input:** If $u$ and $v$ are very large, the exponential envelope dominates, and the value approaches 0 [G]. If the Gaussian is degenerate (zero variance), the projection step in [2D Gaussian Evaluation](4728-2d-gaussian-evaluation.md) must handle the singularity [G].

## Subtopics

### [2D Gaussian-Hermite Splatting](24304-2d-gaussian-hermite-splatting.md)
The broader rendering framework that utilizes the 2DGH kernel for rasterization. It differs from standard splatting by integrating the Hermite expansion into the alpha blending process [G].

### [2D Gaussian Evaluation (Conic)](4729-2d-gaussian-evaluation-conic.md)
An alternative evaluation method using conic matrices for inverse covariance, which may be used in conjunction with the 2DGH kernel for efficient bounding box culling [G].

### [2D Gaussian Evaluation (Rotated/Anisotropic)](12462-2d-gaussian-evaluation-rotated-anisotropic.md)
The method for computing the $u, v$ coordinates in the local basis, which is a prerequisite for the 2DGH kernel [G].

## Operating characteristics
- **Time Complexity:** The evaluation requires computing Hermite polynomials up to rank $N$ and $M$, which is $O(N+M)$, and summing $(N+1)(M+1)$ terms [G]. With $N=M=3$, this is a constant but higher cost than standard Gaussian evaluation [G].
- **Memory Complexity:** Requires storing $(N+1)(M+1)$ coefficients per primitive [G]. For $N=M=3$, this is 16 floats per primitive, compared to 1 opacity scalar for standard Gaussians [G].
- **Performance:** The method provides significantly better geometry fitting for sharp edges and anisotropic shapes compared to standard 2D Gaussians [S1]. However, it requires more memory and computation per primitive [S1].
- **Strengths:** Captures sharp edge features and complex shapes that standard Gaussians blur. Scalable to higher ranks for increased fit capacity [S1].
- **Limitations:** Increased memory footprint and computational cost. Potential for oscillatory artifacts if high ranks are used without proper regularization [G].
- **When to use:** When high-fidelity geometry reconstruction is required, especially for scenes with sharp edges or thin structures [S1].
- **When not to use:** When computational resources are limited or when the scene consists of smooth, isotropic objects where standard Gaussians suffice [G].

## Background
The 2DGH kernel was introduced in the paper "2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features" [S1]. It draws inspiration from the theory of orthogonal polynomials and the quantum harmonic oscillator [S1]. The method addresses the limitations of standard Gaussian Splatting in representing sharp geometric features by incorporating Hermite polynomials into the kernel function. The square rank configuration ($N=M$) was found to be more efficient than the conventional pyramidal arrangement for a similar number of coefficients [S1].

## Sources
[S1] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
