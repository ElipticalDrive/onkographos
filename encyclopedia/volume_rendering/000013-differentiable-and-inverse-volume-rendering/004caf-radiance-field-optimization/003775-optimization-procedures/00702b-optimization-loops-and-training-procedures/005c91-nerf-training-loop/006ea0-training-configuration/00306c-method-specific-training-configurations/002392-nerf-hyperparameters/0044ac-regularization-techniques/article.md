# Regularization Techniques
## Overview
Regularization techniques in radiance field optimization are training strategies designed to mitigate artifacts such as floaters, blur, and geometric inconsistencies, particularly in sparse-view or ill-posed scenarios [S1, S6]. Unlike standard photometric loss which only enforces pixel-level color accuracy, these methods impose structural, perceptual, or consistency constraints on the volume density, normals, or final image features to guide the optimizer toward physically plausible solutions [S1, S3]. They set themselves apart from sibling configuration methods (e.g., [NeRF Initialization Strategies](8674-nerf-initialization-strategies.md) or [Sampling and Rendering Pipeline Configuration](15626-sampling-and-rendering-pipeline-configuration.md)) by directly modifying the loss landscape or gradient flow rather than the data pipeline or network architecture [S1, S3].

## Shared principles
The family shares the mechanism of adding auxiliary terms to the total optimization objective $\mathcal{L}_{\text{total}}$ or restricting the parameter space during training to prevent overfitting to noise or sparse correspondences [S1, S3]. Common mathematical structures include:
1.  **Weighted Sums:** The total loss is typically a linear combination of the photometric reconstruction loss $\mathcal{L}_{\text{photo}}$ and one or more regularization terms $\mathcal{L}_{\text{reg}}$, scaled by hyperparameters $\lambda$:
    $$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{photo}} + \sum_k \lambda_k \mathcal{L}_{\text{reg}, k} $$
    [S1, S6].
2.  **Curriculum or Conditional Application:** Some techniques are applied only during specific training phases (e.g., early epochs) or under specific conditions (e.g., black/white pixels) to stabilize initial convergence [S1, S2].
3.  **Implicit vs. Explicit Constraints:** Methods either operate on explicit geometric quantities (normals, depth) [S3, S4] or implicit statistical properties (density distributions, feature spaces) [S1, S5].

## Subtopics

### [Spherical Harmonics Regularization](8693-spherical-harmonics-regularization.md)
A training strategy for voxel-based radiance fields that mitigates high-frequency overfitting by restricting the maximum degree of Spherical Harmonics (SH) coefficients during early training stages. It sets itself apart by employing a curriculum schedule that gradually unlocks higher-frequency components, preventing optimization ambiguity between view-independent diffuse reflectance and view-dependent specularities. Choose this when optimizing voxel grids with SH color representations to stabilize geometry and reduce high-frequency artifacts.

### [Bilateral Edge-Aware Constraint](16372-bilateral-edge-aware-constraint.md)
A geometric regularization term that uses photometric differences between neighboring rays to dynamically weight geometric smoothness, preserving discontinuities at roofs, walls, and shadow transitions while suppressing local noise. It distinguishes itself from standard smoothness constraints by adapting weights based on both spatial proximity and albedo similarity, addressing the lack of fixed connectivity in implicit NeRF representations. Choose this when precise edge preservation is required in scenes with sharp geometric boundaries.

### [Appearance Regularization](21795-appearance-regularization.md)
A technique that encourages rendered images to appear correct by using learned perceptual priors from a pre-trained CNN or GAN discriminator, thereby reducing unstructured artifacts. It sets itself apart from homogeneity and sparsity regularizations by operating on the final image level rather than enforcing statistical properties on volume density or sample points. Choose this when perceptual quality is prioritized over strict photometric fidelity or when dealing with complex textures.

### Simple-RF Loss Function
A composite loss function used to train Simple-RF models, combining multiple regularization terms to mitigate floaters and improve geometry in sparse input scenarios [S1]. It imposes specific terms ($L_m, L_a, L_{sd}$) for the first 10k iterations, then adds $L_{aug}$ and $L_{cfc}$ after [S1]. The total loss is $L = \lambda_m L_m + \lambda_a L_a + \lambda_{sd} L_{sd} + \lambda_{aug} L_{aug} + \lambda_{cfc} L_{cfc} + \lambda_{mc} L_{mc}$ [S1]. Hyperparameters are $\lambda_{sd}=0.1, \lambda_{aug}=0.1, \lambda_{cfc}=0.1, \lambda_{mc}=0$ [S1]. $L_{cfc}$ and $L_{mc}$ are imposed only for main NeRF and augmented TensoRF models respectively [S1].

### Density Loss with Black and White Prior
A regularization technique that minimizes the density of early samples along a ray to suppress background misplaces and floaters, adapted with a black/white prior for uniform backgrounds [S2]. When a pixel value is black or white, it minimizes the density of the first $M+10$ samples (instead of $M$) [S2]. On the DTU dataset (3/6/9 views), RING-NeRF with this loss and continuous coarse-to-fine achieves 16.18/20.47/23.19 PSNR, 0.713/0.808/0.847 SSIM, 0.200/0.127/0.085 LPIPS [S2]. Using only density loss yields correct metrics but less precise 3D reconstruction and lower stability compared to the combination with continuous coarse-to-fine [S2].

### Hierarchical Sampling Consistency
A regularization technique to prevent blur in rendered images caused by inconsistencies between coarse and fine NeRF depth estimates in few-shot settings [S3]. It drives the two NeRFs to be consistent by imposing an MSE loss between their depths: $L_{cfc} = \mathbb{1}_{\{m_{cfc}=1\}} \odot \|z_c - \tau(z_f)\|^2 + \mathbb{1}_{\{m_{cfc}=-1\}} \odot \|\tau(z_c) - z_f\|^2$, where $z_c, z_f$ are depths, $\tau$ is a transformation, and $m_{cfc}$ is a reliability mask [S3]. Without this loss, dense sampling may not be employed around the object surface, leading to blur [S3]. Disabling $L_{cfc}$ increases training time by almost 2× [S3].

### Asymmetric Predicted Normal Loss
A method that applies an asymmetric predicted normal loss to tie predicted normals $\tilde{\mathbf{n}}$ to geometry normals $\mathbf{n}$ and rendering weights $w$, allowing separate multipliers for gradients [S4]. The loss is $\mathcal{L}_{\text{pred}} = \lambda_n \mathcal{L}_p(w, \mathbf{n}, \text{sg}(\tilde{\mathbf{n}})) + \lambda_{\tilde{n}} \mathcal{L}_p(\text{sg}(w), \text{sg}(\mathbf{n}), \tilde{\mathbf{n}})$, where $\mathcal{L}_p(w, \mathbf{n}, \tilde{\mathbf{n}}) = \sum w^{(i)} \|\mathbf{n}^{(i)} - \tilde{\mathbf{n}}^{(i)}\|^2$ and $\text{sg}(\cdot)$ is stop-gradient [S4]. $\lambda_n$ is typically $10^{-3}$ [S4]. Standard symmetric loss tends to oversmooth or underconstrain geometry [S4].

### MixNeRF Regularization
A method that models input rays with mixture density models to achieve promising results with sparse inputs [S5]. It minimizes the negative log-likelihood (NLL) to learn the density distribution effectively [S5]. The mixture coefficient is $\pi_i = \frac{w_i}{\sum_{m=1}^{M} w_m} = \frac{T_i(1-\exp(-\sigma_i \delta_i))}{\sum_{m=1}^{M} T_m(1-\exp(-\sigma_m \delta_m))}$, where $w_i$ is alpha blending weight, $\delta_i$ is sample interval, $T_i$ is transmittance, and $\sigma_i$ is volume density [S5].

### Occlusion Regularization
A term to prevent 'floater' or 'walls' artifacts in sparse-view training by constraining near-camera density to zero [S6]. It operates effectively where geometry regularization cannot due to missing correspondences [S6]. The total loss is $L(\theta, t) = L_{color}(\theta) + L_{geo}(\theta, t) + \lambda_{occ} L_{occ}(\theta)$ [S6]. The weight $\lambda_{occ}$ is set to 0.01 across experiments [S6].

### NeRF Path Regularization
A term enforcing 3D consistency by matching the model output to the original NeRF path, implemented by subsampling pixels and comparing them against NeRF-generated rays [S7, unofficial]. The loss is $L_{\text{NeRF-path}} = \frac{1}{|S|} \sum_{(i,j) \in S} (I_w^{\text{Approx}}[i,j] - I_w^{\text{NeRF}}[i,j])^2$ [S7, unofficial]. The weight $\beta$ is set to 0.2 [S7, unofficial].

### EWC with NeRF
A regularization approach for continual learning in NeRF that penalizes changes to important weights (Elastic Weight Consolidation) [S8]. The regularization loss weight is $10^8$, making it approximately 10% of the photometric loss in vanilla NeRF [S8].

## Background
Regularization in NeRFs emerged as a response to the instability and artifacts (floaters, blur) inherent in optimizing implicit radiance fields from sparse or noisy inputs. Early works like FreeNeRF introduced density loss to suppress background noise [S2, S6]. Subsequent research focused on consistency between coarse and fine depth estimates (Hierarchical Sampling Consistency [S3]), geometric priors ([Bilateral Edge-Aware Constraint](16372-bilateral-edge-aware-constraint.md), [Asymmetric Predicted Normal Loss](#asymmetric-predicted-normal-loss)), and perceptual quality ([Appearance Regularization](21795-appearance-regularization.md)). The Simple-RF family [S1, S3] unified several of these techniques (augmentation, consistency) to create robust baselines for few-shot settings. MixNeRF [S5] introduced probabilistic modeling for density, while StyleNeRF [S7, unofficial] and SCARF [S8] applied regularization for high-resolution synthesis and continual learning, respectively.

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
[S2] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30
[S3] SimpleNeRF: Regularizing Sparse Input Neural Radiance Fields with Simpler Solutions, https://doi.org/10.1145/3610548.3618188, fetched 2026-10-26
[S4] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S5] FlipNeRF: Flipped Reflection Rays for Few-shot Novel View Synthesis, https://doi.org/10.1109/iccv51070.2023.02092, fetched 2026-10-29
[S6] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
[S7] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S8] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
