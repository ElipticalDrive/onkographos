# Regularization and Priors
## Overview
Regularization and Priors impose constraints on the optimization of radiance fields to resolve ambiguities inherent in inverse rendering, such as scale ambiguity, geometric inconsistency, and ill-posedness in sparse-view or blurry inputs [G]. This family differs from sibling methods like [Learning Rate Scheduling](2701-learning-rate-scheduling.md) or [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md), which manage the optimization trajectory, by directly modifying the loss landscape or network outputs to enforce physical or perceptual consistency [G]. It builds on [Training Configuration](2332-training-configuration.md) by adding specific loss terms or architectural constraints [G].

## Shared principles
The methods in this family share the mechanism of augmenting the standard photometric reconstruction loss $\mathcal{L}_{photo}$ with additional terms $\mathcal{L}_{reg}$ derived from prior knowledge about the scene or the rendering process [G]. The total loss is generally formulated as:
$$
\mathcal{L}_{total} = \mathcal{L}_{photo} + \sum_k \lambda_k \mathcal{L}_{reg}^{(k)}
$$
where $\lambda_k$ are hyperparameters balancing the regularization strength [G]. These priors typically target one or more of the following [G]:
1. **Geometric Consistency:** Enforcing smoothness or distributional constraints on depth or density to resolve spatial ambiguity (e.g., [Surface Smoothness Regularization](12970-surface-smoothness-regularization.md), [Depth Distribution Regularization](21747-nerf-training-with-depth-distribution-regularization.md)).
2. **Physical Plausibility:** Constraining material properties (reflectance) or lighting (shading) to be physically consistent (e.g., [Reflectance and Shading Decomposition Priors](4624-reflectance-and-shading-decomposition-priors.md)).
3. **Perceptual/Feature Consistency:** Matching high-level features between rendered and reference images to preserve texture while mitigating artifacts (e.g., [Perceptual Distillation Module](13792-perceptual-distillation-module.md)).
4. **Statistical/Implicit Priors:** Using external models (denoisers, uncertainty estimates) to regularize the neural field parameters directly (e.g., [NEF-RED](21753-neural-field-regularization-by-denoising-nef-red.md), [Multi-scale Joint Training Parameters](2967-multi-scale-joint-training-parameters.md)).

## Subtopics

### [Multi-scale Joint Training Parameters](2967-multi-scale-joint-training-parameters.md)
Addresses instability when training on high-frequency details too early by coupling loss weighting to spatial frequency or network depth. It balances reconstruction fidelity against uncertainty regularization across multiple scales. Choose this when using hierarchical or growing network architectures (like Recursive-NeRF) that require stable gradient flow across resolutions.

### [Reflectance and Shading Decomposition Priors](4624-reflectance-and-shading-decomposition-priors.md)
Enforces physical consistency by decoupling color into material reflectance and illumination shading. It solves unstable material estimation and inconsistent lighting in novel view synthesis. Choose this when the scene exhibits complex lighting or material variations that standard NeRFs conflate.

### [Surface Smoothness Regularization](12970-surface-smoothness-regularization.md)
Imposes piece-wise smoothness on rendered depth from unobserved rays (hidden and unseen) to stabilize joint optimization of blur kernels and radiance fields. It differs from standard NeRF regularization by explicitly incorporating hidden rays derived from the estimated blur kernel. Choose this for Deblurred NeRFs (DeRF) in sparse-view settings.

### [Perceptual Distillation Module](13792-perceptual-distillation-module.md)
Transfers texture information from pre-deblurred images to the implicit clean radiance field using feature-level consistency. It addresses 3D geometric inconsistency inherent in independently deblurred multi-view images. Choose this when deblurring NeRFs from sparse views and standard photometric losses reinforce blur artifacts.

### [NeRF Training with Depth Distribution Regularization](21747-nerf-training-with-depth-distribution-regularization.md)
Corrects inaccurate scene geometry caused by small camera motion inputs by enforcing consistency in the spatial distribution of rendering weights. It operates directly on volume rendering weights without requiring external geometric priors like SfM point clouds. Choose this for scenes with minimal baseline or small camera motion.

### [Neural Field Regularization by Denoising (NEF-RED)](21753-neural-field-regularization-by-denoising-nef-red.md)
Optimizes neural fields for high-resolution 3D reconstruction from sparse-view measurements (e.g., X-ray CT) by integrating a pre-trained denoiser into the optimization loop via the RED framework. It avoids the computational overhead of two-stage approaches. Choose this for sparse-view tomography or other ill-posed inverse problems where a strong prior denoiser is available.

### Weight Annealing
A technique to anneal proposal weights by raising them to a power that increases from 0 to 1 over training steps, encouraging exploration by presenting a wider range of proposal intervals early in training [S1]. The annealed weights $\hat{\mathbf{w}}_n$ at step $n$ (out of $N$ total steps) are computed as [S1]:
$$
\hat{\mathbf{w}}_n \propto \hat{\mathbf{w}}^{\frac{bn/N}{(b-1)n/N+1}}
$$
where $b$ is the bias hyperparameter. In all experiments, $b = 10$ [S1]. At the beginning of training ($n=0$), the exponent is 0, yielding a flat distribution; at the end ($n=N$), the exponent is 1, yielding the standard proposal distribution [S1]. This encourages exploration by preventing the MLP from being presented with only a narrow range of intervals initially [S1]. Ablating annealing causes SSIM on the bicycle scene to decrease from 0.687 to 0.679 [S1].

### Laplace Approximation for Neural Networks
Approximates the posterior distribution of network parameters as a multivariate Gaussian centered at the optimal weights $\omega^*$, using the inverse Hessian of the negative log-posterior as the covariance matrix [S2]. The posterior is approximated as $p(\omega|I) \sim \mathcal{N}(\omega^*, \Sigma)$, where $\Sigma = -H(\omega^*)^{-1}$ and $H(\omega^*)$ is the Hessian of the negative log-likelihood [S2]. A key pitfall is that directly applying this to NeRF parameters is impracticable due to high correlation between parameters, making accurate covariance estimation challenging, and the sampling overhead is expensive [S2].

### Group Shift
A self-supervised regularization technique that shifts the grouping of samples along the ray to assess each point in multiple ways using different groups, imposing consistency on the results [S3]. The shifted MIMO function maps shifted group positions to outputs: $f_{\text{MIMO}}^{\text{shift}} : (\mathbb{R}^3)^{N_p} \times \mathbb{S}^2 \rightarrow (\mathbb{R}^3 \times \mathbb{R}^+)^{N_p}$, where $(\mathbf{x}_{i'}, \dots, \mathbf{x}_{j'}, \mathbf{d}) \mapsto (\mathbf{c}_{i'}, \dots, \mathbf{c}_{j'}, \sigma_{i'}, \dots, \sigma_{j'})$ [S3]. The implementation shifts the head index $k$ of the first group by $s$ towards the camera, where $s$ is randomly sampled from $\{1, \dots, N_p-1\}$ during training [S3]. Padding samples are added before the front sample to handle indices exceeding the original range ($i' < 1$ or $j' > N$) [S3]. The head index $k$ ranges from $\{2-N_p, \dots, 0\}$ after shifting [S3].

## Background
Weight annealing was introduced in Mip-NeRF 360 to encourage exploration by presenting a wider range of proposal intervals early in training [S1]. Laplace approximation [S2] and RED-based methods [S1] introduce statistical and implicit priors into the optimization loop [G]. Group Shift [S3] addressed ambiguities in multi-input multi-output NeRFs.

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Bayesian uncertainty analysis for underwater 3D reconstruction with neural radiance fields, https://doi.org/10.1016/j.apm.2024.115806, fetched 2026-10-29
[S3] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
