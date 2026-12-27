# Error-state Camera Optimization

Also called: Camera Parameterization, SE(3) Error-state Optimization, Tangent Plane Camera Optimization, Tangent space camera update

## Overview
Error-state camera optimization refines camera poses and intrinsic parameters by optimizing residual corrections in the tangent space of the SE(3) manifold rather than updating the full transformation directly [S1, unofficial]. It builds on [Lie Algebra (Tangent Plane) Pose Optimization](14005-lie-algebra-tangent-plane-pose-optimization.md) by specifically handling both extrinsic pose errors and intrinsic focal length perturbations within a differentiable rendering framework [S1, unofficial]. This approach linearizes the update around a fixed initialization to handle residual odometry errors [S1, unofficial].

## How it works
**Inputs and Outputs:**
Inputs: fixed odometry initialization $\mathbf{T}_c^{w,(0)}$, initial focal lengths $\mathbf{f}^{(0)}$, fixed principal point $(c_x, c_y)$, pixel coordinates $(u, v)$, and rendered/observed images $\mathbf{C}, \mathbf{C}^*$ [S1, unofficial]. Outputs: optimized error states $\boldsymbol{\xi}$ (pose) and $\boldsymbol{\phi}_f$ (focal lengths) [S1, unofficial].

**Data Structures:**
Pose error state: $\boldsymbol{\xi} = [\boldsymbol{\xi}_r, \boldsymbol{\xi}_t] \in \mathbb{R}^6$, where $\boldsymbol{\xi}_r \in \mathbb{R}^3$ is the rotation perturbation and $\boldsymbol{\xi}_t \in \mathbb{R}^3$ is the translation perturbation [S1, unofficial].
Focal error state: $\boldsymbol{\phi}_f \in \mathbb{R}^2$, representing the log-space correction for focal lengths [S1, unofficial].
Intrinsic matrix: $\mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ [S1, unofficial].

**Steps:**
1. Initialize fixed odometry $\mathbf{T}_c^{w,(0)}$ and initial focal lengths $\mathbf{f}^{(0)}$, fixing principal point $(c_x, c_y)$ [S1, unofficial].
2. Compute camera-space ray direction for pixel $(u, v)$: $\mathbf{r}^{\text{cam}} \propto \mathbf{K}^{-1} [u, v, 1]^\top$ [S1, unofficial].
3. Update intrinsics from log-space focal estimate: $\mathbf{f} = \exp(\log \mathbf{f}^{(0)} + \boldsymbol{\phi}_f)$ [S1, unofficial].
4. Compute pose: $\mathbf{T}_c^w = \exp(\boldsymbol{\xi}^\wedge) \mathbf{T}_c^{w,(0)}$ [S1, unofficial].
5. Render image $\mathbf{C}$ using $\mathbf{T}_c^w$ and $\mathbf{K}$ [S1, unofficial].
6. Compute photometric loss: $\mathcal{L}_{\text{cam}} = \mathcal{L}_{\text{rgb}}(\mathbf{C}, \mathbf{C}^*) + \lambda \dots$ (The specific regularization term is truncated in the source [S1, unofficial]).
7. Backpropagate loss through differentiable renderer to compute gradients with respect to $\boldsymbol{\xi}$ and $\boldsymbol{\phi}_f$ [S1, unofficial].
8. Update error states $\boldsymbol{\xi}$ and $\boldsymbol{\phi}_f$ using an optimizer (e.g., Levenberg-Marquardt or Adam) [S1, unofficial].
9. Reconstruct final pose and intrinsics from error states and fixed initialization [S1, unofficial].

**Formulas:**
- Pose update: $\mathbf{T}_c^w = \exp(\boldsymbol{\xi}^\wedge) \mathbf{T}_c^{w,(0)}$, where $\exp(\cdot)$ is the exponential map from se(3) to SE(3) and $(\cdot)^\wedge$ maps $\mathbb{R}^6$ to se(3) [S1, unofficial].
- Intrinsic matrix: $\mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ [S1, unofficial].
- Log-space focal optimization: $\log \mathbf{f} = \log \mathbf{f}^{(0)} + \boldsymbol{\phi}_f$, where $\mathbf{f}^{(0)}$ is the initialization and $\boldsymbol{\phi}_f \in \mathbb{R}^2$ is the log-space focal error state optimized for numerical stability [S1, unofficial].
- Ray direction: $\mathbf{r}^{\text{cam}} \propto \mathbf{K}^{-1} [u, v, 1]^\top$ [S1, unofficial].

**Parameters:**
- $\lambda$: Weight for regularization terms (Not given in the sources).
- $\mathbf{T}_c^{w,(0)}$: Fixed odometry initialization.

**Edge Cases and Pitfalls:**
- Numerical stability: Focal lengths are optimized in log-space to ensure positivity and stability [S1, unofficial].
- Fixed initialization: The method assumes initial poses $\mathbf{T}_c^{w,(0)}$ are metrically plausible [S1, unofficial].
- Principal point: The principal point $(c_x, c_y)$ remains fixed at its initialized value and is not optimized [S1, unofficial].

## Operating characteristics
- Complexity: Depends on the differentiable renderer and the number of pixels/voxels [S1, unofficial].
- Strengths: Handles residual odometry errors effectively; provides dense gradients for camera parameters via differentiable rendering; numerically stable focal length optimization [S1, unofficial].
- Limitations: Relies on good initialization; principal point cannot be optimized; assumes a shared pinhole model per intrinsic group [S1, unofficial].
- When to Use: When refining poses and focal lengths in a differentiable volume rendering pipeline (e.g., SpaRV) where initial poses are known but have small errors [S1, unofficial].

## Background
Error-state camera optimization is used in systems like SpaRV (Sparse Radiance Voxels) for scalable geometrically consistent LiDAR-visual mapping and rendering [S1, unofficial]. It alternates camera optimization with map training to sharpen textures [S1, unofficial]. The method leverages the tangent space of SE(3) to handle pose corrections, a technique common in visual odometry and SLAM [S1, unofficial].

## Sources
[S1] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
