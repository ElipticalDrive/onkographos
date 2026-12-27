# Regularization and Priors
## Overview
Regularization and Priors augment the primary photometric reconstruction loss with auxiliary terms or modify sampling distributions to resolve inverse rendering ambiguities such as scale ambiguity, geometric inconsistency, and sparse-view artifacts [G]. This family stabilizes training by focusing on the structural and statistical properties of the learned field, distinguishing it from optimization loop configurations that target convergence speed [G].

## Shared principles
The core mechanism is the augmentation of the primary photometric loss $\mathcal{L}_{photo}$ with additional terms $\mathcal{L}_{reg}$ derived from domain-specific priors:
$$
\mathcal{L}_{total} = \mathcal{L}_{photo} + \sum_i \lambda_i \mathcal{L}_{reg}^{(i)}
$$
where $\lambda_i$ are hyperparameters balancing the influence of each prior [G]. These priors typically target one of three aspects:
1. **Geometric Consistency:** Enforcing smoothness or physical plausibility on depth, normals, or density distributions to prevent artifacts like "painted wall" effects or floating geometry [G].
2. **Intrinsic Decomposition:** Decoupling view-dependent effects (shading) from view-independent properties (reflectance) to resolve scale ambiguities [G].
3. **Sampling Distribution:** Modifying the proposal distribution of sampled points along rays to ensure adequate coverage of complex geometry or to encourage exploration [S1].

## Subtopics

### [Multi-scale Joint Training Parameters](2967-multi-scale-joint-training-parameters.md)
Multi-scale joint training parameters balance loss components across different spatial resolutions or training stages to address optimization instability. It reinforces scene features while minimizing view-dependent noise by enforcing consistent learning across a hierarchy of scales. Choose this method when training involves dynamic network growth or multi-resolution representations where different scales may converge at different rates. See [Multi-scale Joint Training Parameters](2967-multi-scale-joint-training-parameters.md).

### [Reflectance and Shading Decomposition Priors](4624-reflectance-and-shading-decomposition-priors.md)
This method decomposes rendered radiance into reflectance (material) and shading (illumination) components to resolve the scale ambiguity where scaling reflectance by $k$ and shading by $1/k$ yields the same image. It constrains reflectance magnitude and enforces shading smoothness. Choose this when disentangling material properties from lighting is required, particularly in scenes with complex illumination. See [Reflectance and Shading Decomposition Priors](4624-reflectance-and-shading-decomposition-priors.md).

### [Surface Smoothness Regularization](12970-surface-smoothness-regularization.md)
Surface Smoothness Regularization imposes piece-wise smoothness constraints on rendered depth from unobserved rays to stabilize joint optimization of blur kernels and radiance fields in sparse-view DeRF. It integrates "hidden rays" derived from the estimated blur kernel alongside "unseen rays" from constrained camera poses, specifically targeting the coupled uncertainty of geometry and defocus. Choose this for deblurring NeRFs where blur and geometry are optimized simultaneously. See [Surface Smoothness Regularization](12970-surface-smoothness-regularization.md).

### [Perceptual Distillation Module](13792-perceptual-distillation-module.md)
The Perceptual Distillation Module (PDM) transfers high-frequency texture information from a 2D deblurring network to the implicit 3D radiance field via feature matching, addressing 3D geometric inconsistency in independently deblurred multi-view images. It focuses on perceptual texture fidelity rather than geometric smoothness. Choose this when sparse-view deblurring results in texture loss or geometric artifacts. See [Perceptual Distillation Module](13792-perceptual-distillation-module.md).

### [NeRF Training with Depth Distribution Regularization](21747-nerf-training-with-depth-distribution-regularization.md)
Depth Distribution Regularization (DDR) corrects inaccurate scene geometry caused by small camera motion inputs by constraining rendering weights and volume densities. It operates without Structure-from-Motion (SfM) point clouds, avoiding geometric errors when SfM fails on small baselines. Choose this for scenes with minimal camera translation where standard depth priors fail. See [NeRF Training with Depth Distribution Regularization](21747-nerf-training-with-depth-distribution-regularization.md).

### [Neural Field Regularization by Denoising (NEF-RED)](21753-neural-field-regularization-by-denoising-nef-red.md)
NEF-RED optimizes neural fields for high-resolution 3D volumes from sparse-view measurements (e.g., X-ray CT) by integrating a learned denoiser into the optimization loop via the Regularization by Denoising (RED) framework. It directly regularizes neural field parameters in a single stage, decoupling the conditioning network from field optimization to reduce memory overhead. Choose this for sparse-view tomography or ill-posed inverse problems where traditional two-stage reconstruction fails. See [Neural Field Regularization by Denoising (NEF-RED)](21753-neural-field-regularization-by-denoising-nef-red.md).

### Weight Annealing
Weight Annealing is a technique to anneal proposal weights by raising them to a power that increases from 0 to 1 over training steps, encouraging exploration by presenting a wider range of proposal intervals early in training [S1]. The annealed weights $\hat{\mathbf{w}}_n$ at step $n$ (out of $N$ total steps) are computed as:
$$
\hat{\mathbf{w}}_n \propto \hat{\mathbf{w}}^{\frac{bn/N}{(b-1)n/N+1}}
$$
where $b$ is the bias hyperparameter [S1]. The exponent is Schlick's bias function, which curves the exponent such that it quickly rises from 0 and saturates towards 1 [S1]. At the beginning of training ($n=0$), the exponent is 0, yielding a flat distribution; at the end ($n=N$), the power is 1, yielding the proposal distribution [S1]. The bias hyperparameter is set to $b = 10$ in all experiments [S1]. Ablating annealing causes SSIM on the bicycle scene to decrease from 0.687 to 0.679 [S1].

### Laplace Approximation for Neural Networks
Laplace Approximation approximates the posterior distribution of network parameters as a multivariate Gaussian centered at the optimal weights $\omega^*$, using the inverse Hessian of the negative log-posterior as the covariance matrix [S2]. The covariance matrix $\Sigma$ is derived as $\Sigma = -H(\omega^*)^{-1}$, where $H(\omega^*)$ is the Hessian of the negative log-likelihood [S2]. Directly applying this to NeRF parameters is impracticable due to high correlation between parameters, making accurate covariance estimation challenging, and the expensive sampling overhead required to convert the covariance into geometrically meaningful distributions [S2].

### Group Shift
Group Shift is a self-supervised regularization technique that shifts the grouping of samples along the ray to assess each point in multiple ways using different groups, imposing consistency on the results [S3]. The head index $k$ of the first group is shifted by $s$ towards the camera, where $s$ is randomly sampled from $\{1, \dots, N_p-1\}$ during training [S3]. Padding samples are added before the front sample to handle indices exceeding the original range ($i' < 1$ or $j' > N$) [S3]. The shifted MIMO function maps shifted group positions to outputs:
$$
f_{\text{MIMO}}^{\text{shift}} : (\mathbb{R}^3)^{N_p} \times \mathbb{S}^2 \rightarrow (\mathbb{R}^3 \times \mathbb{R}^+)^{N_p}, \quad (\mathbf{x}_{i'}, \dots, \mathbf{x}_{j'}, \mathbf{d}) \mapsto (\mathbf{c}_{i'}, \dots, \mathbf{c}_{j'}, \sigma_{i'}, \dots, \sigma_{j'})
$$
where $i' \in \{k, k+N_p, \dots, k+N\}$ and $j' = i' + N_p - 1$ [S3]. The head index $k$ ranges from $\{2-N_p, \dots, 0\}$ after shifting [S3].

## Background
Not given in the sources.

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Bayesian uncertainty analysis for underwater 3D reconstruction with neural radiance fields, https://doi.org/10.1016/j.apm.2024.115806, fetched 2026-10-29
[S3] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
