# Gaussian and Density Specific Regularization
## Overview
This family applies targeted penalty terms to the training objective to stabilize optimization and prevent overfitting in differentiable volume rendering and radiance field optimization [G]. Unlike sibling methods that enforce perceptual or photometric consistency, these techniques directly constrain the scalar density/opacity outputs, raw decoder parameters, or Gaussian splat structural properties [G].
## Shared principles
## Subtopics

### [Output Noise Regularization](928-output-noise-regularization.md)
A training-time technique that improves novel view synthesis by injecting Gaussian noise into predicted density ($\sigma$) or opacity values [G]. It encourages the network to learn a robust density field less sensitive to small perturbations [G]. Unlike sibling methods targeting geometric consistency, this operates directly on the radiance field's scalar output before activation [G].

### [Model Regularization](2912-model-regularization.md)
Applies penalties to the raw parameters of a neural scene representation (such as residual rotations or spherical harmonics coefficients) to prevent instability and overfitting [G]. It distinguishes itself from output-based regularizations by constraining internal latent variables or decoder outputs directly, ensuring predicted attributes remain within stable bounds [G].

### [Regularised Gaussian Fitting Loss](3104-regularised-gaussian-fitting-loss.md)
Defines the objective for optimizing a set of $K$ Gaussian splats to reconstruct a target volume, combining data fidelity with structural regularization [G]. It differs from standard reconstruction losses by explicitly penalizing extreme splat amplitudes and extents to prevent overfitting [G]. It is typically used in single-pass benchmarks for differentiable volume rendering [G].

### [Multi-Task Differentiable Loss for 3D Gaussian Splatting](3263-multi-task-differentiable-loss-for-3d-gaussian-splatting.md)
Defines a composite differentiable loss function used to optimize 3D Gaussians from video input [G]. It solves the problem of shape reconstruction by combining segmentation mask supervision, photometric color fidelity, and optical flow consistency [G].

### [Masked Opacity Regularization](11046-masked-opacity-regularization.md)
A technique used in differentiable volume rendering to prevent large Gaussians from interfering with visibility tests and causing gradient explosion [G]. It differs from conventional mask regularization by only penalizing opacity outside a specified binary mask, leaving opacity inside the mask unconstrained, thereby avoiding the degradation of BRDF parameter training and visibility accuracy [G].

### Density Loss for Volume Density Regularization
**Definition:** A regularization term to address inaccurate volume density predictions caused by small camera motion and lack of multi-view information, which leads to incorrect scene geometry representation [S1].
**Step:** Set the volume density of 3D points to 0 for all points before the ray reaches the scene boundary [S1].
**Formula:**
$$
\mathcal{L}_{\text{density}} = \sum_{\tau \in [1,N]} \sum_{\mathbf{x} \in \mathcal{X}_f(\tau)} \|\sigma_\tau(\mathbf{x})\|_1
$$
where $\tau$ is the video frame index, $N$ is the total number of frames, $\mathcal{X}_f(\tau)$ is the set of 3D points located before the object boundary at time $\tau$, and $\sigma_\tau(\mathbf{x})$ is the predicted volume density [S1].
**Comparison:** The density loss focuses on the surface of the scene, while the rendering weight loss allows for more precise geometry representation; they complement each other [S1].

## Background
The "Density Loss for Volume Density Regularization" originates from dynamic view synthesis research addressing small camera motion videos, where sparse multi-view cues cause standard NeRF methods to misrepresent scene geometry [S1]. Other techniques in this family, such as output noise injection and parameter constraints, are adapted from general neural network training stability practices to prevent gradient explosion and unstable appearance coefficients in radiance fields and Gaussian splatting [G].
## Sources
[S1] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
