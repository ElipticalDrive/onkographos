# Regularization and Geometry Constraints


## Overview
Regularization and Geometry Constraints encompass training-time techniques for 3D Gaussian Splatting that prevent over-reconstruction, suppress high-frequency artifacts, and enforce geometric consistency by modifying the loss function or Gaussian parameters [G]. These methods set themselves apart from sibling methods like [Physical Parameter Optimization](4111-physical-parameter-optimization.md) by focusing on reconstruction stability rather than physical accuracy, and from [Densification Strategy](6234-densification-strategy.md) by actively penalizing or correcting geometric errors during optimization [G].

## Shared principles

## Subtopics

### [Frequency Regularization](6130-frequency-regularization.md)
[Frequency Regularization](6130-frequency-regularization.md) minimizes the discrepancy between the frequency spectrum of rendered and ground truth images to alleviate over-reconstruction and improve Gaussian densification. It sets itself apart by operating in the Fourier domain to explicitly disentangle frequency components, rather than relying on spatial or geometric domain constraints. Choose this method when naive pixel-wise L1 loss yields small gradients in over-reconstructed regions, preventing effective densification.

### [Smoothed 2D Supervision](7213-smoothed-2d-supervision.md)
[Smoothed 2D Supervision](7213-smoothed-2d-supervision.md) enhances robustness by applying a scheduled 2D Gaussian blur to target images, restricting the spectrum of the learned 3D scene and producing smoother image gradients. It sets itself apart from frequency regularization methods by operating directly on the 2D image domain supervision signal rather than modifying positional encoding frequencies or loss weights. Choose this method when optimizing against raw, high-resolution training images causes instability in camera alignment or overfitting to high-frequency noise.

### [3D Half-Gaussian Splatting Covariance Transformation and Regularization](9150-3d-half-gaussian-splatting-covariance-transformation-and-reg.md)
[3D Half-Gaussian Splatting Covariance Transformation and Regularization](9150-3d-half-gaussian-splatting-covariance-transformation-and-reg.md) enforces a "half-Gaussian" shape by cutting ellipsoids with a plane aligned to the surface normal, effectively modeling sharp transitions between object surfaces and empty space. It sets itself apart from standard full ellipsoids by directly addressing blurry boundaries and artifacts at object edges. Choose this method when standard 3D Gaussian Splatting produces soft or artifact-prone object boundaries.

### [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md)
[Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) prevents detail loss and blurred appearance by decoupling the optimization of Gaussian positions and opacities from their shape parameters. It sets itself apart from standard depth regularization that updates all parameters by freezing shape parameters (scale and rotation) and using two distinct depth renders to independently update center positions ("Hard") and opacities ("Soft"). Choose this method when forcing anisotropic Gaussian shapes to fit smooth monocular depth estimates degrades complex color appearance.

### [FreGS](9212-fregs.md)
[FreGS](9212-fregs.md) addresses over-reconstruction and high-frequency artifacts by applying progressive frequency regularization to the Gaussian primitives. It sets itself apart from sibling methods that focus on pixel-level gradients or geometric depth consistency by operating in the frequency domain to suppress noise and prevent the model from fitting high-frequency training data noise. Choose this method when over-reconstruction persists despite standard photometric loss.

### [Cross-scale geometric adaptation](10796-cross-scale-geometric-adaptation.md)
[Cross-scale geometric adaptation](10796-cross-scale-geometric-adaptation.md) is a self-adaptive regularization method that uses reprojection errors across multiple voxel scales to guide geometry learning without requiring explicit depth ground truth. It sets itself apart from sibling methods like [Frequency Regularization](6130-frequency-regularization.md) and [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) by dynamically selecting pseudo-labels based on geometric consistency across views rather than relying on fixed depth priors or frequency-domain constraints. Choose this method when explicit depth priors are unavailable and floaters or convergence quality need improvement across scales.

### Wild-GS
- [S1] A method that aligns pixel appearance features from image triplanes directly to 3D Gaussians and uses depth regularization and visibility maps to mitigate transient effects and constrain geometry.

### Source Feature Extrapolation
- [S2] A technique to improve extrapolation capabilities beyond source view frustums by padding source images and adding positional encoding channels for padded regions, preventing smearing artifacts in regions not visible by source images.
- Apply border padding to source images $I^{(i)}$ [S2].
- Create a channel $\Gamma$ containing pixel-wise positional encodings for padded regions: $\Gamma[u,v] = \gamma(u,v)$ if $(u,v)$ is not in $I^{(i)}$, else $0$ [S2]. Concatenate $I_{pad}$ and $\Gamma$ to form $I'(i) = \text{concatenate}(I_{pad}, \Gamma)$ [S2].
- $\gamma(\cdot)$ denotes positional encoding with exponential frequencies [S2].

### SDF-Regularized 3DGS
- [S3] Methods to improve geometric fidelity in 3DGS by imposing physical constraints, such as Signed Distance Fields (SDFs), monocular depth priors, or multi-view geometric constraints, during optimization.
- Introduce a regularization term to minimize the difference between an ideal SDF and the SDF calculated from Gaussians [S3].
- Use a dual-branch framework with GS- and SDF-branches, jointly optimized to provide mutual guidance [S3].
- Incorporate geometric regularization such as monocular depth priors or multi-plane Gaussian optimization [S3].

### MVG-Splatting
- [S4] A method that employs a depth map to enforce geometric consistency, specifically applying geometric consistency only in the near and far regions of the scene to effectively mitigate under-reconstruction in these critical regions while avoiding the risk of over-reconstruction.

### Shape Energy Constraint
- [S5] An energy term defined as the combination of opacity energy and boundary energy, used to preserve the shape, opacity, and unitized colors (spherical harmonics) of Gaussian radiance fields during deformation.
- Relying solely on feature energy is insufficient to preserve opacity and unitized colors; gray Gaussians with SH values close to zero appear and their size becomes uncontrolled because they cannot be constrained by feature energy alone [S5].
- Without $E_{shape}$, the optimization process becomes unstable and artifacts appear; with $E_{shape}$, the process stabilizes and these artifacts are mitigated [S5].

## Background
The need for regularization in 3D Gaussian Splatting arises from the tendency of the method to produce unstructured density clouds that do not represent valid surfaces when optimized solely for photometric loss [S3]. To recover high-quality geometry, methods impose physical constraints during optimization, such as integrating Signed Distance Fields (SDFs) to minimize the difference between an ideal SDF and the SDF calculated from Gaussians [S3]. Other approaches incorporate geometric regularization like monocular depth priors [S3], or employ depth maps to enforce geometric consistency specifically in near and far scene regions to mitigate under-reconstruction [S4]. Additional techniques address deformation stability through shape energy constraints combining opacity and boundary energy [S5], and improve extrapolation beyond source view frustums by padding source images with positional encoding channels to prevent smearing artifacts [S2].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] DINER: Depth-aware Image-based NEural Radiance fields, https://doi.org/10.1109/cvpr52729.2023.01198, fetched 2026-10-29
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S4] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S5] As-Rigid-As-Possible Deformation of Gaussian Radiance Fields, https://doi.org/10.1109/TVCG.2025.3555404, fetched 2026-10-30
