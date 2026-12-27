# Proximal Algorithm
Also called: Proximal Methods
## Overview
Proximal algorithms are a family of iterative optimization methods designed to solve non-smooth, constrained, distributed, or large-scale optimization problems by decomposing complex objectives into simpler sub-problems via proximal operators [S1]. The family splits optimization problems into smaller sub-problems called proximal operators, each solved independently [S1]. They are distinguished from direct solvers by their iterative convergence and from gradient descent by their ability to handle non-differentiable functions through proximity-based updates [G]. See also [FISTA](18227-fista-fast-iterative-shrinkage-thresholding-algorithm.md) and [Non-linear Chambolle-Pock algorithm](23993-non-linear-chambolle-pock-algorithm.md).
## Shared principles
The core mechanism of the family is the **proximal operator**, which generalizes the concept of projection onto convex sets [G]. For a function $H(\cdot)$ and a reference point $u \in \mathbb{R}^n$, the proximal operator with regularization parameter $\lambda \in \mathbb{R}$ is defined as [S1]:
$$
\text{prox}_{\lambda H}(u) = \arg \min_{v} \left( H(v) + \frac{1}{2\lambda} \|v - u\|^2 \right)
$$
This operator finds a point $v$ that minimizes the function $H(v)$ while staying close to the reference point $u$, controlled by $\lambda$ [S1]. The term $\frac{1}{2\lambda} \|v - u\|^2$ acts as a proximity penalty; a smaller $\lambda$ places more weight on minimizing $H$, while a larger $\lambda$ keeps the result closer to $u$ [S1].
The family relies on the property that many common functions (e.g., L1 norm, indicator functions for constraints) have closed-form proximal operators [S1]. Complex optimization problems, typically formulated as composite minimization or saddle-point problems, are split into sub-problems where each sub-problem applies a specific proximal operator [S1]. These operators are combined in iterative schemes (such as primal-dual or splitting methods) to converge to the global minimum of the original objective function [S1].
## Subtopics

### [FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)](18227-fista-fast-iterative-shrinkage-thresholding-algorithm.md)
An accelerated gradient-based method that uses Nesterov momentum to speed up convergence for smooth data fidelity terms combined with non-smooth regularizers like L1 sparsity. Choose this when the problem can be decomposed into a smooth gradient step and a simple proximal step, and fast convergence is prioritized over strict primal-dual guarantees.

### [Non-linear Chambolle-Pock algorithm](23993-non-linear-chambolle-pock-algorithm.md)
A primal-dual method that extends the standard Chambolle-Pock framework to handle non-linear forward operators and learned proximal operators. Choose this for ill-posed inverse problems where the forward model is non-linear or where data-driven priors (e.g., learned wavelet coefficients) need to be incorporated into the proximal steps while maintaining convergence guarantees.

## Background
The proximal algorithm framework was introduced as a powerful and flexible tool for numerical optimization, particularly in the context of tomographic reconstruction for cryo-electron tomography (Cryo-ET) [S1]. The approach leverages the modularity of proximal operators to solve complex inverse problems by splitting them into manageable sub-problems [S1]. The theoretical foundation relies on the existence of closed-form solutions for the proximal operators of convex functions, enabling the solution of non-smooth optimization problems that traditional gradient-based methods cannot handle directly [S1]. The family includes variants such as the Linearized Alternating Direction Method of Multipliers (LADMM) [S1].
## Sources
[S1] GPU Accelerated 3D Tomographic Reconstruction and Visualization From Noisy Electron Microscopy Tilt-Series., https://doi.org/10.1109/tvcg.2022.3230445, fetched 2026-10-28
