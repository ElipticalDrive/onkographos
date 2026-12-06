# Regression Methods

Also called: 3D/4D regression, Weighted/Unweighted regression

## Overview
Regression methods approximate the continuous gradient $\nabla f(\mathbf{v})$ by fitting a local polynomial model (typically a plane) to the scalar values of neighboring voxels [S1]. Unlike averaging methods which are generally more accurate on high-quality meshes, regression methods are chosen for their adaptability to low-quality, irregular, or adaptive meshes where uniform weighting fails [S1].

## Shared principles
Builds on [Gradient Reconstruction and Estimation](22163-gradient-reconstruction-and-estimation.md) [G]. The family computes the gradient as a linear combination of scalar values from a selected subset of neighbors, solving a least-squares problem to minimize reconstruction error [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_fixed_size(vertex_pos, neighbor_indices, scalar_field, neighbor_positions, K):
    # Retrieve neighbor positions and scalar values
    A = []
    b = []
    ref_val = scalar_field[neighbor_indices[0]]
    for i in range(K):
        idx = neighbor_indices[i]
        pos = neighbor_positions[idx]
        val = scalar_field[idx]
        displacement = [pos[j] - vertex_pos[j] for j in range(3)]
        A.append(displacement)
        b.append(val - ref_val)
    # [G] Solve least squares: g = (A^T A)^-1 A^T b
    gradient = solve_least_squares(A, b)
    return gradient

def select_neighbors(vertex_pos, all_neighbor_indices, neighbor_positions, K, method='inverse_distance'):
    if method == 'unsorted':
        return all_neighbor_indices[:K]
    elif method == 'distance':
        dists = []
        for idx in all_neighbor_indices:
            pos = neighbor_positions[idx]
            dist = sum((pos[j] - vertex_pos[j])**2 for j in range(3))
            dists.append((dist, idx))
        dists.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in dists[:K]]
    elif method == 'inverse_distance':
        dists = []
        for idx in all_neighbor_indices:
            pos = neighbor_positions[idx]
            dist = sum((pos[j] - vertex_pos[j])**2 for j in range(3))
            dists.append((dist, idx))
        dists.sort(key=lambda x: x[0])
        return [idx for _, idx in dists[:K]]
    return all_neighbor_indices[:K]
```

## Subtopics

### [Fixed-Size Neighborhood Reconstruction](23574-fixed-size-neighborhood-reconstruction.md)
A gradient reconstruction method that uses a fixed number of neighbors ($K$) instead of all connectivity neighbors, allowing for efficient GPU encoding and on-the-fly computation for dynamic meshes. It solves the problem of encoding irregular vertex-to-vertex connectivity in GPU texture memory, enabling efficient on-the-fly computation for dynamic or time-varying meshes. Unlike full-connectivity methods, it trades off some accuracy for regular memory access patterns and reduced storage overhead.

## Background
Regression-based gradient estimation originated in computational fluid dynamics (CFD) and finite-element analysis, where unstructured meshes are common [G]. It was adapted for volume rendering on unstructured meshes to handle cases where traditional averaging methods degrade due to mesh irregularity [S1]. The method is categorized by the dimensionality of the regression model: 3D regression fits a plane to cell values, estimating the gradient components directly [S1]. 4D regression includes an additional dimension, typically a constant term or bias, in the model [S1]. Weighted regression variants, such as inverse centroid distance weighting, are preferred over unweighted regression because unweighted versions are highly sensitive to mesh irregularity [S1]. On highly irregular or low-quality meshes, unweighted regression produces poor gradient reconstructions that manifest as visible creases, folds, and artificial flatness in volume rendering [S1]. Weighting adds negligible computational cost compared to unweighted regression while significantly improving accuracy [S1]. While averaging methods (such as Green-Gauss or inverse centroid distance) generally provide the most accurate gradient reconstruction on high-quality, regular meshes, regression methods adapt better to low-quality or adaptive meshes [S1].

## Sources
[S1] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
