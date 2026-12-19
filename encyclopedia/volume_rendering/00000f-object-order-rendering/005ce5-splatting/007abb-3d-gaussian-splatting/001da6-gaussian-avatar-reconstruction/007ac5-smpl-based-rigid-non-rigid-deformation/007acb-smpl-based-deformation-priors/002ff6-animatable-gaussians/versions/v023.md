# Animatable Gaussians
## Overview
Animatable Gaussians reconstructs animatable 3D human avatars using 3D Gaussian Splatting driven by the SMPL-X rig [S1, unofficial]. It generates dynamic models by applying explicit pose-conditioned offsets to Gaussian primitives rather than learned neural deformation fields [S1, unofficial].

## How it works
**Inputs:** Video sequence of a human subject; SMPL-X mesh template [G].
**Outputs:** A set of 3D Gaussians $\{g_i\}$ with attributes: position $\mathbf{p}_i$, covariance $\mathbf{\Sigma}_i$, opacity $\alpha_i$, spherical harmonics coefficients $\mathbf{c}_i$, and deformation parameters [G].

**Data Structures:**
Each Gaussian $i$ stores:
- $\mathbf{p}_i \in \mathbb{R}^3$: Base position in SMPL-X rest pose.
- $\mathbf{q}_i \in \mathbb{R}^4$: Rotation quaternion.
- $\mathbf{s}_i \in \mathbb{R}^3$: Scale vector.
- $\alpha_i \in \mathbb{R}$: Opacity.
- $\mathbf{c}_i$: SH coefficients for view-dependent color.
- $\mathbf{d}_i$: Explicit deformation offset parameters [S1, unofficial].

**Steps:**
1. **Initialization:** Place Gaussians on the SMPL-X mesh surface, typically one per triangle, in tangent space [S1, unofficial].
2. **Rig Binding:** Associate each Gaussian with SMPL-X skinning weights and joint indices [G].
3. **Deformation:** For a target pose $\theta$ and expression $\psi$, compute the deformed position $\mathbf{p}_i'(\theta, \psi) = \mathbf{p}_i + \Delta \mathbf{p}_i(\theta, \psi)$, where $\Delta \mathbf{p}_i$ is an explicit pose- and expression-conditioned offset [S1, unofficial]. Rotation and scale are updated via standard SMPL-X skinning transforms [G].
4. **Rendering:** Rasterize the deformed Gaussians using differentiable 3D Gaussian Splatting [S1, unofficial].
5. **Training:** Optimize Gaussian attributes and explicit offsets by minimizing photometric loss against captured video frames [S1, unofficial].

**Formulas:**
$$ \mathbf{p}_i'(\theta, \psi) = \mathbf{p}_i + \Delta \mathbf{p}_i(\theta, \psi) $$
where $\mathbf{p}_i$ is the rest-pose position, $\theta$ is the pose parameter vector, $\psi$ is the expression parameter vector, and $\Delta \mathbf{p}_i(\theta, \psi)$ is the explicit offset function [S1, unofficial].

**Parameters:** Not given in the sources.
**Edge Cases:** Not given in the sources.

## Subtopics

### [GSMs](7832-gsms.md)
Gaussian Shell Maps (GSMs) is a method for generating animatable 3D humans by combining CNN-based generators with 3D Gaussian Splatting (3DGS) to recreate virtual humans with sophisticated details such as clothing and accessories. It builds multi-layer shells from the SMPL template and binds 3D Gaussians to these shells. By utilizing the differentiable rendering of 3DGS and the generative adversarial network of StyleGAN2, animatable 3D humans are efficiently generated. It is distinguished from sibling methods like GAvatar, which attaches Gaussians to SMPL-X primitives, and HumanGaussian, which initializes Gaussians via random sampling.

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance: Not given in the sources.
Scaling: Not given in the sources.
Strengths and limitations: Not given in the sources.
When to use it: Not given in the sources.
When not: Not given in the sources.

## Background
Origin: Part of the evolution of Gaussian Splatting for avatar reconstruction [S1, unofficial].
History and development: Introduced as a variant using the SMPL-X rig with explicit pose-conditioned offsets [S1, unofficial].
Where it is used: Virtual humans and animation [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
