# Regression Methods

Also called: 3D/4D regression, Weighted/Unweighted regression

## Overview
Regression methods estimate the continuous gradient $\nabla f(\mathbf{v})$ by fitting a local linear model to discrete scalar samples, solving a least-squares problem to minimize reconstruction error [S1]. Unlike averaging methods which generally yield higher accuracy on high-quality meshes, regression adapts better to low-quality or irregular meshes, though unweighted variants are highly sensitive to mesh irregularity [S1].

## Shared principles
Builds on [Gradient Reconstruction and Estimation](22163-gradient-reconstruction-and-estimation.md) [G].

## Subtopics

### [Fixed-Size Neighborhood Reconstruction](23574-fixed-size-neighborhood-reconstruction.md)
Approximates the gradient using a fixed number $K$ of neighbors to enable efficient GPU texture-based computation for dynamic meshes. Choose when memory layout constraints or dynamic data prevent full-connectivity storage.

## Background
Tested on meshes from CFD and finite-element simulations, these methods treat gradient estimation as a regression problem, fitting a plane to cell values [S1]. 3D regression fits a plane to cell values, while 4D regression includes an additional dimension (typically a constant term or bias) [S1]. Weighted regression variants, such as inverse distance weighting, significantly improve accuracy over unweighted regression on irregular meshes, while adding negligible computational cost [S1]. Unweighted regression is highly sensitive to mesh irregularity, producing poor reconstructions that manifest as visible creases, folds, and artificial flatness in volume rendering [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_gradient(values, positions, query_point):
    """
    Estimates gradient at query_point using linear combination of neighbors.
    values: list of scalar values f(v_i)
    positions: list of coordinates v_i
    query_point: coordinates v
    """
    grad = [0.0, 0.0, 0.0]
    for val, pos in zip(values, positions):
        # Compute weight vector w from basis filter derivative [G]
        w = [0.0, 0.0, 0.0]
        grad[0] += w[0] * val
        grad[1] += w[1] * val
        grad[2] += w[2] * val
    return grad
```

## Sources
[S1] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
