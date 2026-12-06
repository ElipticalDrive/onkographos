# Hybrid and Diffusion Representations

Also called: TriplaneGaussian, GaussianDiffusion, Text2Immersion, Atomic-Continuous Prior, 3D Mask Representation

## Overview
Hybrid and Diffusion Representations map non-3D inputs (single images, text prompts, or multi-view images) to 3D Gaussian fields $\{g_k\}$ using structured implicit representations or diffusion probabilistic models [S1][S2]. Unlike standard densification strategies that optimize an existing point cloud, these methods synthesize the initial Gaussian set or refine the generation process to address multi-view inconsistency, floating artifacts, and the inability of plain diffusion to handle sparse, zero-filled volumes [S1][S2].

## Shared principles
The family maps non-3D input data to a set of 3D Gaussians $\{g_k\}$ defined by center $\mathbf{c}_k$, covariance $\mathbf{\Sigma}_k$, opacity $\alpha_k$, and spherical harmonic coefficients $\mathbf{c}_{SH}$ [S1][G]. The core mechanisms involve:
1.  **Implicit-to-Explicit Mapping:** Using intermediate representations (tri-planes, voxel grids, or diffusion latents) to encode 3D structure before decoding into explicit Gaussian attributes [S1][S2].
2.  **Consistency Enforcement:** Incorporating multi-view constraints or structured noise to ensure geometric coherence across viewpoints, addressing the inconsistency inherent in single-view or text-to-3D generation [S1][S2].
3.  **Sparsity Handling:** Specialized techniques to handle the mixture of exact zeros (empty space) and non-zero density values, which standard Gaussian diffusion fails to preserve, leading to smoothed-out details or density leakage [S2].

## Subtopics

### [TriplaneGaussian](7558-triplanegaussian.md)
TriplaneGaussian generates a valid set of 3D Gaussians from a single input image by combining a tri-plane representation with 3D Gaussian Splatting attributes. It solves single-image 3D reconstruction by mapping 2D image features into a structured 3D spatial representation, explicitly decoupling coarse point cloud generation from attribute encoding via tri-planes rather than relying solely on diffusion-based latent sampling. It is chosen when a single image input must be converted into a high-fidelity 3DGS scene without iterative optimization from scratch. See [TriplaneGaussian](7558-triplanegaussian.md) for implementation details.

### [GaussianDiffusion](9190-gaussiandiffusion.md)
GaussianDiffusion is a 3D generation method that trains a diffusion model to produce 3D Gaussian fields from non-3DGS inputs. It solves multi-view inconsistency (the "Janus problem") and floating artifacts by incorporating structured noise from multiple viewpoints and applying variational 3DGS principles. It is distinct from GaussianCube [256], which instead trains a diffusion model on a voxelized representation converted via optimal transport. It is chosen when multi-view consistency or text-to-3D generation of Gaussian fields is required. See [GaussianDiffusion](9190-gaussiandiffusion.md) for implementation details.

### Text2Immersion
Text2Immersion is a scene generation method similar to LucidDreamer but with outlier removal and two-stage optimization [S1]. It removes outliers in the point cloud and performs 3DGS optimization in two stages: training coarse 3DGS and refinement [S1]. It is chosen for text-to-3D scene generation where initial point cloud quality needs post-processing to remove artifacts before final optimization [G].

### Atomic-Continuous Prior
Atomic-Continuous Prior is a probabilistic prior for VDB volumes that models the data as a mixture of a discrete atomic component (exact zeros for empty space) and a continuous component (real density values) [S2]. It solves the problem where plain Gaussian diffusion smooths away faint wisps and leaks density into empty regions due to the mix of exact zeros and heavy-tailed densities [S2]. It is chosen for generating sparse, high-fidelity volumetric data (e.g., for VFX) where preserving empty space and thin structures is critical [G]. The probability distribution is defined as:
$$
p(x) = \pi_0\delta_0(x) + (1-\pi_0)p_{ac}(x)
$$
where $\pi_0$ is the probability mass at zero, $\delta_0(x)$ is the Dirac delta function at zero, and $p_{ac}(x)$ is the continuous probability density function for non-zero values [S2]. Implementation involves:
1.  **Amplitude companding:** Applying a reversible log mapping to rebalance the training signal, boosting the gradient on faint, low-density structures by a factor of $(1 + \lambda\tilde{x})^{-1}$ to prevent thin wisps from being smoothed away [S2].
2.  **Atomic mass supervision:** Enforcing sparsity by using a soft occupancy target to recover coarse shape and applying a leakage penalty that pushes density to exactly zero outside the boundary [S2].
3.  **Temporal conditioning:** For sequences, stacking the previous frame onto the input as an extra channel to learn motion without 4D attention [S2].

### 3D Mask Representation
3D Mask Representation uses explicit 3D mask grids with trilinear interpolation instead of MLPs for representing the 3D mask, due to stability and optimization speed [S3]. It is chosen for 3D segmentation tasks (e.g., Segment Anything in 3D) where rapid convergence and stable optimization are required for cross-view self-prompting [S3]. The default grid resolution is $320^3$, though resolutions down to $40^3$ show negligible influence on segmentation outcomes (mIoU ~90%) [S3]. Using an MLP significantly hampers performance due to unstable optimization and intertwined parameters [S3].

## Background
Standard 3D Gaussian Splatting requires an initial point cloud (often from Structure-from-Motion) and iterative optimization [G]. Single-image or text-to-3D generation lacks this initial structure, leading to inconsistencies and artifacts [G]. TriplaneGaussian [S1] and GaussianDiffusion [S1][S2] address these gaps by synthesizing initial Gaussian sets or refining generation. The Atomic-Continuous Prior [S2] targets visual effects volume generation where sparsity and fine details are critical. The 3D Mask Representation [S3] improves 3D segmentation stability within radiance field and Gaussian splatting frameworks.

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] VfxDB: A Visual Effects Volume Dataset and Benchmark for ..., https://vfxdb-official.github.io/VfxDB/, fetched 2026-10-28
[S3] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
