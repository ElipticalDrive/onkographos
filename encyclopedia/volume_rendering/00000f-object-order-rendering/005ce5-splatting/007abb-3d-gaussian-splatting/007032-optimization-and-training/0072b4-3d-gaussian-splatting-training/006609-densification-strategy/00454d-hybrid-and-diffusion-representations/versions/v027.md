# Hybrid and Diffusion Representations


## Overview
Hybrid and Diffusion Representations encompass methods that generate or refine 3D Gaussian Splatting (3DGS) representations from non-3D inputs (single images, text prompts) or specialized volumetric formats. Unlike standard densification strategies that optimize an existing point cloud, these methods synthesize initial Gaussian sets or modify the generation process to address multi-view inconsistency, floating artifacts, and the inability of standard diffusion to handle sparse, zero-filled volumes.

## Shared principles

## Subtopics

### [TriplaneGaussian](7558-triplanegaussian.md)
TriplaneGaussian generates a valid set of 3D Gaussians from a single input image by combining a tri-plane representation with 3D Gaussian Splatting attributes. It solves single-image 3D reconstruction by mapping 2D image features into a structured 3D spatial representation, explicitly decoupling coarse point cloud generation from attribute encoding via tri-planes rather than relying solely on diffusion-based latent sampling. It is chosen when a single image input must be converted into a high-fidelity 3DGS scene without iterative optimization from scratch. See [TriplaneGaussian](7558-triplanegaussian.md) for implementation details.

### [GaussianDiffusion](9190-gaussiandiffusion.md)
GaussianDiffusion is a 3D generation method that trains a diffusion model to produce 3D Gaussian fields from non-3DGS inputs. It solves multi-view inconsistency (the "Janus problem") and floating artifacts by incorporating structured noise from multiple viewpoints and applying variational 3DGS principles. It is distinct from GaussianCube, which instead trains a diffusion model on a voxelized representation converted via optimal transport. It is chosen when multi-view consistency or text-to-3D generation of Gaussian fields is required. See [GaussianDiffusion](9190-gaussiandiffusion.md) for implementation details.

### Text2Immersion
Text2Immersion is a scene generation method similar to LucidDreamer that removes outliers in the point cloud and uses two-stage 3DGS optimization (coarse training and refinement) [S1]. It is chosen for text-to-3D scene generation where initial point cloud quality requires post-processing to remove artifacts before final optimization [G].

### Atomic-Continuous Prior
Atomic-Continuous Prior is a probabilistic prior for VDB volumes that models the data as a mixture of a discrete atomic component (exact zeros for empty space) and a continuous component (real density values) [S2]. It solves the problem where plain Gaussian diffusion smooths away faint wisps and leaks density into empty regions due to the mix of exact zeros and heavy-tailed densities [S2]. The probability distribution is defined as:
$$
p(x) = \pi_0\delta_0(x) + (1-\pi_0)p_{ac}(x)
$$
where $\pi_0$ is the probability mass at zero, $\delta_0(x)$ is the Dirac delta function at zero, and $p_{ac}(x)$ is the continuous probability density function for non-zero values [S2]. Implementation involves:
1. **Amplitude companding:** Applying a reversible log mapping to rebalance the training signal, boosting the gradient on faint, low-density structures by a factor of $(1 + \lambda\tilde{x})^{-1}$ to prevent thin wisps from being smoothed away [S2].
2. **Atomic mass supervision:** Enforcing sparsity by using a soft occupancy target to recover coarse shape and applying a leakage penalty that pushes density to exactly zero outside the boundary [S2].
3. **Temporal conditioning:** For sequences, stacking the previous frame onto the input as an extra channel to learn motion without 4D attention [S2].

### 3D Mask Representation
3D Mask Representation uses explicit 3D mask grids with trilinear interpolation instead of MLPs for representing the 3D mask, due to stability and optimization speed [S3]. It is chosen for 3D segmentation tasks (e.g., Segment Anything in 3D) where rapid convergence and stable optimization are required for cross-view self-prompting [S3]. The default grid resolution is $320^3$, though resolutions down to $40^3$ show negligible influence on segmentation outcomes (mIoU ~90%) [S3]. Using an MLP significantly hampers performance due to unstable optimization and intertwined parameters [S3].

## Background
Standard 3D Gaussian Splatting requires an initial point cloud, typically from Structure-from-Motion, and iterative optimization [G]. Single-image or text-to-3D generation lacks this initial structure, leading to inconsistencies and artifacts [G]. Methods like TriplaneGaussian [S1] and GaussianDiffusion [S1][S2] synthesize initial Gaussian sets or refine generation. The Atomic-Continuous Prior [S2] targets visual effects volume generation where sparsity and fine details are critical. The 3D Mask Representation [S3] improves 3D segmentation stability within radiance field and Gaussian splatting frameworks.

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] VfxDB: A Visual Effects Volume Dataset and Benchmark for ..., https://vfxdb-official.github.io/VfxDB/, fetched 2026-10-28
[S3] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
