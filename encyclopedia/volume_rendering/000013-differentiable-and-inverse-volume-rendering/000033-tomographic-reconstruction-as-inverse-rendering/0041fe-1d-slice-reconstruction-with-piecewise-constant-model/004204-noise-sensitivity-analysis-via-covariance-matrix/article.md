# Noise Sensitivity Analysis via Covariance Matrix

Also called: Covariance-based Noise Sensitivity, Parameter Noise Analysis

## Overview
This method analyzes the sensitivity of the reconstructed parameter vector to noise present in the input projection data using the computed covariance matrix [S1, unofficial]. It builds on [1D Slice Reconstruction with Piecewise Constant Model](10645-1d-slice-reconstruction-with-piecewise-constant-model.md) by evaluating parameter stability after the inverse rendering step [S1, unofficial]. Unlike [Regularization of Non-Differentiable Quadratic Criterion](10680-regularization-of-non-differentiable-quadratic-criterion.md), which modifies the optimization criterion to handle non-differentiability during reconstruction, this method operates post-reconstruction to quantify uncertainty [S1, unofficial].

## How it works
**Inputs:**
- The reconstructed parameter vector $\mathbf{p} \in \mathbb{R}^n$ obtained from the parent reconstruction method [S1, unofficial].
- The covariance matrix $\mathbf{C}_{\mathbf{p}}$ of the parameter vector [S1, unofficial].

**Outputs:**
- A sensitivity analysis of $\mathbf{p}$ with respect to input data noise [S1, unofficial].

**Data Structures:**
- $\mathbf{C}_{\mathbf{p}}$: An $n \times n$ symmetric matrix where $n$ is the number of parameters in the slice model [S1, unofficial]. The element $C_{ij}$ represents the covariance between parameter $i$ and parameter $j$ [G].

**Steps:**
1. Determine the covariance matrix $\mathbf{C}_{\mathbf{p}}$ of the parameter vector after reconstruction [S1, unofficial].
2. Analyze the sensitivity of the reconstructed parameter vector to noise present in the input data using the computed covariance matrix [S1, unofficial].

**Formulas:**
Not given in the sources [G].

**Parameters:**
- $n$: Number of parameters in the 1D piecewise constant model [S1, unofficial].

**Edge Cases and Pitfalls:**
- The source does not specify precision requirements or boundary conditions for the covariance computation [S1, unofficial]. If the covariance matrix is singular or ill-conditioned, sensitivity analysis may fail [G].

## Subtopics

### [Contraction process](24565-contraction-process.md)
The contraction process is a topological operation applied to non-normal boundary curves on a tetrahedron to transform them into normal curves. It solves the problem of analyzing the intersection properties of complex, non-normal surface configurations by reducing them to simpler, normal cases where intersection proofs are established. Unlike the reverse operation, which generates complexity, contraction strictly reduces the "non-normality" of a curve by eliminating scoops, preserving the intersection-free property of the underlying surface throughout the transformation.

### Inverse Estimation via Linear Recurrence
Recovers constant absorption ($\sigma$) and source ($q$) parameters from a sequence of intensity measurements by fitting a linear recurrence relation $I_{k+1} = a I_k + b$ [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def inverse_estimation_linear_recurrence(intensity, ds):
    if len(intensity) < 3 or ds <= 0:
        return None  # Invalid input
    n = len(intensity) - 1
    sum_x = 0.0
    sum_y = 0.0
    sum_xx = 0.0
    sum_xy = 0.0
    for k in range(len(intensity) - 1):
        x = intensity[k]
        y = intensity[k+1]
        sum_x += x
        sum_y += y
        sum_xx += x * x
        sum_xy += x * y
    determinant = n * sum_xx - sum_x * sum_x
    if abs(determinant) <= 1e-14:
        return None  # Singular system
    a = (n * sum_xy - sum_x * sum_y) / determinant
    b = (sum_y - a * sum_x) / n
    if not (0 < a < 1 + 1e-10):
        return None  # Invalid a range
    sigma = -math.log(a) / ds
    if abs(1.0 - a) < 1e-8:
        q = b / ds
    else:
        q = sigma * b / (1.0 - a)
    transition_rmse = math.sqrt(sum((a * intensity[k] + b - intensity[k+1])**2 for k in range(len(intensity) - 1)) / (len(intensity) - 1))
    # reconstruction_rmse = rmse_constant_model(intensity, ds, sigma, q)  # Not given in the sources.
    valid = math.isfinite(sigma) and math.isfinite(q) and sigma >= 0 and q >= 0
    return {"sigma": sigma, "q": q, "transition_rmse": transition_rmse, "valid": valid}
```

**Pitfalls:**
- If $a$ is not in range $(0, 1 + 1e-10)$, return invalid result [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].
- **When to use:** Not given in the sources [G].
- **When not to use:** Not given in the sources [G].

## Background
The method originates from research on reconstructing objects from a small number of views [S1, unofficial]. The author proposed analyzing the sensitivity of the parameter vector to noise after determining its covariance matrix, as part of a broader approach involving regularization of non-differentiable quadratic criteria and iterative reconstruction [S1, unofficial].

## Sources
[S1] Reconstruction tomographique à partir d'un petit nombre de vues, https://openalex.org/W650467298, fetched 2026-10-29 (unofficial)
[S2] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
