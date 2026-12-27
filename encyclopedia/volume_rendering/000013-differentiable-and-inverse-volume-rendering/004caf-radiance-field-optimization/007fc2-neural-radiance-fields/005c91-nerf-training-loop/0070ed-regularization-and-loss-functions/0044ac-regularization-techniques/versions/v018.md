# Regularization Techniques
## Overview
Regularization techniques in NeRF training are loss terms or constraints added to the optimization objective to mitigate artifacts such as floaters, overfitting to noise, and geometric inconsistencies, particularly in sparse-view or few-shot scenarios [S1, S2, S6]. Unlike standard photometric loss which only minimizes pixel-wise color differences, these methods enforce structural priors (smoothness, coplanarity, density sparsity) or perceptual realism [S1, S2, S6]. They are distinct from sibling methods like [NeRF Initialization Strategies](8674-nerf-initialization-strategies.md) (which set starting parameters) or [Model Architecture Modifications](11313-model-architecture-modifications.md) (which change network capacity); instead, they guide the optimization trajectory through the loss landscape [G].

## Shared principles
The family shares the mechanism of augmenting the primary photometric loss $\mathcal{L}_{photo}$ with additional regularization terms $\mathcal{L}_{reg}$:
$$ \mathcal{L}_{total} = \mathcal{L}_{photo} + \sum_k \lambda_k \mathcal{L}_{reg}^{(k)} $$
where $\lambda_k$ are hyperparameters balancing the influence of each term [S1, S6]. The core principle is to constrain the solution space to one that is not only photometrically accurate but also geometrically plausible or perceptually realistic [S1, S2, S6]. Common strategies include:
1. **Frequency Control:** Restricting high-frequency components in view-dependent representations (e.g., Spherical Harmonics) to prevent overfitting to noise [S1, S2].
2. **Geometric Priors:** Enforcing constraints such as normal consistency or density sparsity to suppress floaters and ensure coherent surfaces [S2, S4, S6].
3. **Density Priors:** Encouraging sparse density in empty space or near the camera to eliminate background artifacts [S2, S6].
4. **Perceptual/Adversarial Losses:** Using pre-trained networks to ensure rendered images match natural image statistics [S1][S7, unofficial].

## Subtopics

### [Spherical Harmonics Regularization](8693-spherical-harmonics-regularization.md)
A training strategy that restricts the maximum degree of Spherical Harmonics (SH) during early training stages to prevent high-frequency overfitting and stabilize geometry reconstruction. It addresses the ambiguity where optimization speeds of different parameters diverge, particularly in harsh input conditions or few-shot scenarios. Unlike sibling methods that enforce spatial smoothness, this method specifically controls the *frequency content* of the view-dependent radiance representation through a curriculum schedule.

### [Bilateral Edge-Aware Constraint](16372-bilateral-edge-aware-constraint.md)
A geometric regularization term used in NeRF training to preserve sharp structural discontinuities (such as building roofs and walls) while suppressing high-frequency noise on continuous surfaces. Unlike standard smoothness constraints that blur boundaries, this method dynamically weights geometric consistency based on both spatial proximity and photometric similarity, ensuring that rays with similar colors are enforced to be coplanar while those with significant color differences are allowed to diverge.

### [Appearance Regularization](21795-appearance-regularization.md)
A technique that guides the radiance field optimization by enforcing perceptual correctness on the rendered images, rather than relying solely on pixel-wise photometric errors. It addresses the ambiguity of inverse volume rendering where photometric loss alone may result in unstructured artifacts or implausible textures. Unlike sibling methods such as Spherical Harmonics Regularization or Bilateral Edge-Aware Constraints which focus on geometric smoothness or local consistency, appearance regularization leverages pre-trained generative models to distinguish between realistic and synthetic image distributions.

### Simple-RF Loss Function
- **Definition:** The total loss function used to train the Simple-RF models, combining multiple regularization terms to mitigate floaters and improve geometry in sparse input scenarios [S1].
- **Step:** During the first 10k iterations of training, only impose $L_m$, $L_a$, and $L_{sd}$. Do not impose $L_{aug}$ and $L_{cfc}$ [S1]. After 10k iterations, impose all loss terms including $L_{aug}$ and $L_{cfc}$ [S1].
- **Formula:** $L = \lambda_m L_m + \lambda_a L_a + \lambda_{sd} L_{sd} + \lambda_{aug} L_{aug} + \lambda_{cfc} L_{cfc} + \lambda_{mc} L_{mc}$ [S1].
- **Parameter:** $\lambda_{sd}$: Weight for the smoothness/depth loss. Value: 0.1 [S1]. $\lambda_{aug}$: Weight for the augmentation loss. Value: 0.1 [S1]. $\lambda_{cfc}$: Weight for the consistency/contrastive loss (main NeRF only). Value: 0.1 [S1].
- **Pitfall:** $L_{cfc}$ and $L_{mc}$ are imposed only for the main NeRF and augmented TensoRF models respectively, not for all variants simultaneously in the same way [S1].

### Density Loss with Black and White Prior
- **Definition:** A regularization technique that minimizes the density of early samples along a ray to suppress background misplaces and floaters, adapted with a black/white prior for uniform backgrounds [S2].
- **Step:** When a pixel value is either black or white, minimize the density of the first $M+10$ samples along the ray instead of the first $M$ samples [S2].
- **Number:** On the DTU dataset (3/6/9 views), RING-NeRF with density loss and continuous coarse-to-fine achieves 16.18/20.47/23.19 PSNR, 0.713/0.808/0.847 SSIM, 0.200/0.127/0.085 LPIPS [S2].
- **Comparison:** Using only the density loss yields correct metrics but produces a slightly less precise 3D reconstruction and lower stability compared to using continuous coarse-to-fine alone. The combination of both provides the best trade-off between 3D reconstruction and novel view synthesis quality [S2].

### Hierarchical Sampling Consistency
- **Definition:** A regularization technique to prevent blur in rendered images caused by inconsistencies between coarse and fine NeRF depth estimates in few-shot settings. It drives the two NeRFs to be consistent in their solutions [S3].
- **Formula:** $L_{cfc} = \mathbb{1}_{\{m_{cfc}=1\}} \odot \|z_c - \tau(z_f)\|^2 + \mathbb{1}_{\{m_{cfc}=-1\}} \odot \|\tau(z_c) - z_f\|^2$, where $z_c$ and $z_f$ are depths estimated by coarse and fine NeRFs, $\tau$ is a transformation function, and $m_{cfc}$ is a mask determined by reliability estimation [S3].
- **Pitfall:** Without this loss, dense sampling may not be employed around the region where the fine NeRF predicts the object surface, leading to blur in rendered images [S3].
- **Number:** Disabling $L_{cfc}$ leads to a drop in performance and increases training time by almost 2× due to the inclusion of augmentations for the fine NeRF [S3].

### Asymmetric Predicted Normal Loss
- **Definition:** Apply an asymmetric predicted normal loss to tie predicted normals $\tilde{\mathbf{n}}$ to geometry normals $\mathbf{n}$ and rendering weights $w$, allowing separate multipliers for gradients flowing from geometry normals and weights to predicted normals, and vice versa [S4].
- **Formula:** Compute asymmetric loss $L_{pred} = \lambda_n L_p(w, \mathbf{n}, \text{sg}(\tilde{\mathbf{n}})) + \lambda_{\tilde{n}} L_p(\text{sg}(w), \text{sg}(\mathbf{n}), \tilde{\mathbf{n}})$, where $L_p(w, \mathbf{n}, \tilde{\mathbf{n}}) = \sum w^{(i)} \|\mathbf{n}^{(i)} - \tilde{\mathbf{n}}^{(i)}\|^2$ and $\text{sg}(\cdot)$ is stop-gradient [S4].
- **Parameter:** $\lambda_n$: Multiplier for the term tying predicted normals to geometry normals. Typical value: $10^{-3}$ [S4].
- **Pitfall:** Using standard symmetric predicted normal loss tends to oversmooth or underconstrain geometry, preventing normal vectors from converging to the correct solution [S4].

### MixNeRF Regularization
- **Definition:** A regularization method that models input rays with mixture density models to achieve promising results with sparse inputs [S5].
- **Step:** Minimize the negative log-likelihood (NLL) to learn the density distribution effectively with sparse inputs [S5].
- **Formula:** Mixture coefficient $\pi_i = w_i / \sum_{m=1}^{M} w_m = T_i(1-\exp(-\sigma_i \delta_i)) / \sum_{m=1}^{M} T_m(1-\exp(-\sigma_m \delta_m))$, where $w_i$ is alpha blending weight, $\delta_i$ is sample interval, $T_i$ is transmittance, $\sigma_i$ is volume density, and $M$ is number of samples [S5].

### Occlusion Regularization
- **Definition:** A regularization term to prevent 'floater' or 'walls' artifacts in sparse-view training by constraining near-camera density to zero. It operates effectively where geometry regularization cannot due to missing correspondences [S6].
- **Formula:** Total loss: $L(\theta, t) = L_{color}(\theta) + L_{geo}(\theta, t) + \lambda_{occ} L_{occ}(\theta)$, where $\lambda_{occ}$ is a pre-defined weighting factor [S6].
- **Parameter:** Occlusion regularization weight ($\lambda_{occ}$): 0.01 across all experiments [S6].

### NeRF Path Regularization
- **Definition:** A regularization term enforcing 3D consistency by matching the model output to the original NeRF path, implemented by subsampling pixels and comparing them against NeRF-generated rays [S7, unofficial].
- **Parameter:** $\beta$: Weight for the NeRF path regularization term in the total loss, set to 0.2 [S7, unofficial].

### EWC with NeRF
- **Definition:** A regularization approach for continual learning in NeRF that penalizes changes to important weights [S8].
- **Parameter:** Regularization loss weight: 108 (multiplied to make it ~10% of photometric loss) [S8].

## Background
Regularization in NeRF training emerged as a critical component for handling sparse inputs and noisy data [G]. Early NeRF implementations relied heavily on photometric loss, which often led to "floaters" (spurious geometry in empty space) and overfitting to noise [G]. The Simple-RF family [S1, S3] introduced simpler solutions and augmentation losses to mitigate these issues, particularly in few-shot settings. RING-NeRF [S2] incorporated density losses with specific priors (black/white) to handle uniform backgrounds common in datasets like DTU. FreeNeRF [S6] popularized occlusion regularization to suppress near-camera artifacts. Other works like MixNeRF [S5] and FlipNeRF [S5] used mixture density models to better represent complex distributions with sparse data. StyleNeRF [S7, unofficial] introduced path regularization to maintain consistency with original NeRF outputs during high-resolution synthesis. Continual learning approaches for NeRF penalize changes to important weights to prevent catastrophic forgetting [S8].

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
[S2] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30
[S3] SimpleNeRF: Regularizing Sparse Input Neural Radiance Fields with Simpler Solutions, https://doi.org/10.1145/3610548.3618188, fetched 2026-10-26
[S4] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S5] FlipNeRF: Flipped Reflection Rays for Few-shot Novel View Synthesis, https://doi.org/10.1109/iccv51070.2023.02092, fetched 2026-10-29
[S6] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
[S7] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S8] SCARF: Scalable Continual Learning Framework for Memory‐efficient Multiple Neural Radiance Fields, https://doi.org/10.1111/cgf.15255, fetched 2026-10-26
