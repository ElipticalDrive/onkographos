# 2D Gradient-Based Transfer Function

Also called: 2D Separable Transfer Function, Scalar-Gradient Transfer Function

## Overview
A 2D gradient-based transfer function maps volume data using two dimensions: the scalar value (intensity) and the gradient magnitude (rate of change) [S1, unofficial]. It solves the limitation of 1D transfer functions by allowing distinct materials with similar intensities but different surface characteristics to be visualized separately [G]. It sets itself apart from its parent [2D Transfer Function with Gradient Magnitude](5491-2d-transfer-function-with-gradient-magnitude.md) by explicitly treating the mapping as a separable function of scalar and gradient, often implemented via a 2D lookup table or weighted opacity, whereas siblings like [Multivariate Gradient Magnitude](5652-multivariate-gradient-magnitude.md) may incorporate additional vector fields or local statistical measures [G].

## Shared principles
The core mechanism relies on the assumption that the transfer function $T$ can be decomposed into a product or combination of a scalar component $T_v(v)$ and a gradient component $T_g(g)$, where $v$ is the voxel value and $g$ is the gradient magnitude [G].

The gradient magnitude $g$ at a voxel is computed as the Euclidean norm of the gradient vector $\nabla v$:
$$
g = \|\nabla v\| = \sqrt{\left(\frac{\partial v}{\partial x}\right)^2 + \left(\frac{\partial v}{\partial y}\right)^2 + \left(\frac{\partial v}{\partial z}\right)^2}
$$ [G].

In the separable formulation, the opacity $\alpha$ is weighted by the gradient magnitude to highlight boundaries:
$$
\alpha = T_v(v) \cdot T_g(g)
$$ [S1, unofficial].

For depicting isosurfaces, the opacity is high when the gradient is large (indicating a boundary) and the scalar matches the target isovalue [S1, unofficial]. The color is usually determined solely by the scalar value $v$, while the opacity is modulated by $g$ [G]. This allows the visualization of "concentric isovalue contour surfaces" [S1, unofficial].

## Subtopics

### 2D Separable Transfer Function
A specific implementation where the transfer function is explicitly separable into scalar and gradient components [G]. It is chosen when the goal is to emphasize surface boundaries (high gradient) of specific material densities (scalar value) [G]. It differs from [Rectangular Classification Widget](5634-rectangular-classification-widget.md) by using continuous gradient weighting rather than discrete rectangular bins [G]. See 2D Separable Transfer Function [G].

## Background
The concept was pioneered by Marc Levoy in 1988, who used gradient magnitude-weighted opacity to visualize concentric isovalue contour surfaces in electron density maps and CT data boundaries [S1, unofficial]. The method was later formalized and applied in various visualization toolkits, such as Design Galleries [S1, unofficial]. The thesis [S1, unofficial] explicitly identifies the scalar-gradient transfer function as a pivotal contribution for expanding the feature space of volume rendering.

## Sources
[S1] Transferring Transfer Function (TTF): A Guided Approach to Transfer Function Optimization in Volume Visualization, https://doi.org/10.11575/prism/43331, fetched 2026-10-30 (unofficial)
