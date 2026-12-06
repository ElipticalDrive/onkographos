# Motion Compensation and Dynamic Reconstruction
## Overview
This family covers methods that jointly estimate a 3D volume and its temporal motion state from time-resolved or coded projection data [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md][18912-codex.md]. It includes parametric displacement field reconstruction [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md], coded exposure deblurring [18912-codex.md], and inverse warp field modeling [S1].

## Shared principles

## Subtopics

### [Dynamic Tomographic Reconstruction with Motion Identification (DynTomo)](7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md)
DynTomo is a staggered iterative method for reconstructing deforming 3D volumes from 2D projection data acquired over time, simultaneously identifying the full 2D space-time displacement field [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md]. It solves the problem of motion artifacts in tomography by alternating between algebraic volume reconstruction (DynART) and projection-based digital volume correlation (PDVC) for motion identification [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md]. Unlike standard Algebraic Reconstruction Techniques (ART) which produce blurry or split reconstructions under large displacements, DynTomo corrects for motion to yield sharp edges and accurate gray levels [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md]. It builds on [Tomographic reconstruction as inverse rendering](45-tomographic-reconstruction-as-inverse-rendering.md) by incorporating a parametric displacement model into the optimization loop [7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md].

### [CodEx](18912-codex.md)
CodEx is a modular framework for joint temporal de-blurring and tomographic reconstruction that inverts motion blur introduced in sparse-view fly-scanning by encoding acquisition with a known binary code and using a non-convex Bayesian reconstruction algorithm [18912-codex.md]. It differs from linear deconvolution methods by handling sparse view sampling without aliasing issues, and differs from previous iterative methods like Cant et al. and Ching et al. by not requiring dense view samples [18912-codex.md].

### Warping Fields
#### definition
- [S1] A technique using a template RGBα volume $T(\mathbf{x})$ and a warp volume $W^{-1}(\mathbf{x})$ to alter effective voxel resolution and model motion, where $W^{-1}$ maps output positions to template sample locations.

#### step
- [S1] Compute final volume value: First evaluate the value of the inverse warp $W^{-1}(\mathbf{x})$, then sample the template volume $T$ at the resulting warped point. Formally:
$$
\mathbf{V}_{\text{RGB}\alpha}(\mathbf{x}) = \mathbf{T}_{\text{RGB}\alpha}(\mathbf{W}^{-1}(\mathbf{x}))
$$
where $\mathbf{x}$ is a 3D point in the output (rendering) space and the result is a 3D point in the RGBα template space [S1].

#### pitfall
- [S1] Forward warps cannot represent resolution-increasing transformations without additional memory; inverse warps map small output areas to larger template areas, allowing higher resolution details while remaining well-defined everywhere for usable gradients [S1].

## Background
The concept of using warping fields for dynamic volume representation was introduced in the context of neural rendering, where inverse warps are used to model non-rigid deformations and resolution changes [S1].

## Sources
[S1] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
