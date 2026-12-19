# Evaluation and Reconstruction Metrics

Also called: Evaluation Methodology for SLF

## Overview
This family comprises metrics and protocols used to quantify the fidelity, geometric consistency, and stability of radiance field and volume rendering reconstructions [G]. Unlike the sibling regularization losses which guide optimization, these metrics serve as post-hoc or auxiliary evaluation tools to assess generalization, temporal coherence, and robustness [G]. They address problems such as detecting flickering in dynamic scenes, evaluating geometry without ground-truth depth, measuring adversarial stability, and decoupling metric quality from optimizer convergence [G].

## Shared principles
The metrics in this family share the following mechanism and mathematical structure:

1.  **Additive Composition:** The regularization loss $\mathcal{L}_{reg}$ is added to the primary data fidelity term $\mathcal{L}_{data}$ (e.g., photometric error) to form the total objective:
    $$ \mathcal{L}_{total} = \mathcal{L}_{data} + \sum_{i} \lambda_i \mathcal{L}_{reg, i} $$
    where $\lambda_i$ are scalar hyperparameters that balance the influence of each regularization term [S1].

2.  **Gradient Injection:** The regularization terms are differentiable with respect to the scene parameters $\Theta$ (e.g., density $\sigma$, opacity $\alpha$, color $c$, Gaussian positions, or neural network weights) . During the backward pass, gradients $\nabla_\Theta \mathcal{L}_{reg, i}$ are computed and added to the optimizer's gradient buffer, typically alongside the gradients from the photometric loss [G].

3.  **Common Priors:** The specific forms of $\mathcal{L}_{reg, i}$ generally fall into one of these categories:
    *   **Spatial Smoothness:** Penalizing large gradients in density, opacity, or feature fields to enforce piecewise constant solutions and homogeneous regions, preventing "floaters" and noise [G].
    *   **Geometric Plausibility:** Constraining the underlying 3D structure, such as enforcing normal consistency, surface thinness (via depth variance), or Eikonal constraints on signed distance fields (SDFs) [G].
    *   **Perceptual Consistency:** Aligning high-level semantic features or structural statistics between rendered and ground-truth images using deep feature extractors, rather than raw pixel values [G].
    *   **Probabilistic Modeling:** Introducing uncertainty estimates to downweight noisy observations or regularize against degenerate solutions by modeling observation noise [G].
    *   **Parameter-Specific Constraints:** Directly penalizing model parameters (e.g., Gaussian covariance, neural network weights) to prevent overfitting or ensure physical plausibility of the representation itself [G].

## Subtopics

### [Temporal Instability Metric](1921-temporal-instability-metric.md)
The Temporal Instability (TI) Metric quantifies the temporal coherence of a volume rendering or novel view synthesis method by measuring the frame-to-frame variation in reconstruction error. Unlike static metrics such as PSNR or SSIM that evaluate individual frames, TI detects flickering artifacts caused by inconsistent rendering across time. It operates directly on froxel-space reconstruction errors to measure signal variance in the rendered output.

### [Inverse Mean Residual Color (IMRC) Metric](10556-inverse-mean-residual-color-imrc-metric.md)
The Inverse Mean Residual Color (IMRC) metric evaluates the geometric quality of a radiance field by measuring the transmittance-density-weighted residual color in decibels (dB). It addresses the problem of assessing geometry without ground-truth depth or point clouds, relying instead on the prior that a correct geometry should recover the low-frequency color field observed from multiple viewpoints. Unlike PSNR, which measures overall image quality, or Chamfer Distance (CD), which requires ground-truth surfaces, IMRC evaluates the entire density field and correlates more strongly with human perception of geometry.

### [Across View-direction Inconsistency (AVI) Metric](11106-across-view-direction-inconsistency-avi-metric.md)
The Across View-direction Inconsistency (AVI) metric quantifies the degree of geometrical inconsistency between pairs of rendered views corresponding to adjacent viewing directions. Unlike photometric metrics that compare raw pixels, AVI leverages ground-truth optical flow to warp one view into another, isolating structural errors from texture variations. It is designed to evaluate the consistency of volumetric representations across different camera poses.

### [Ray Diversity Objective](13003-ray-diversity-objective.md)
The Ray Diversity Objective (D) quantifies the variation of rays projected from various viewing poses observing a specific face of an object mesh, aiming to ensure highly varied novel views for better reconstruction. It sets itself apart from sibling metrics like the Temporal Instability Metric by explicitly incorporating geometric surface normals and grazing angle penalties to evaluate view coverage quality rather than temporal consistency or color residual.

### [Adversarial Robustness Evaluation](16421-adversarial-robustness-evaluation.md)
Adversarial Robustness Evaluation assesses the stability of volume rendering and tomographic reconstruction networks by measuring their sensitivity to small, targeted input perturbations. It quantifies whether a reconstruction method satisfies the Bounded Response to Entry Noise (BREN) property, ensuring that bounded input noise results in bounded output error. Unlike standard reconstruction metrics that measure fidelity to ground truth, this method evaluates resilience against adversarial attacks designed to maximize reconstruction error.

### [Ambiguity-Aware Inverse Rendering Evaluation Metrics](19381-ambiguity-aware-inverse-rendering-evaluation-metrics.md)
Ambiguity-Aware Inverse Rendering Evaluation Metrics assess the stability and diversity of inverse rendering solutions by measuring reconstruction variance across multiple runs or conditions, complementing deterministic accuracy metrics like MSE. Unlike point-wise error metrics, these measures evaluate how well reconstructions reflect the variance of the unknown true posterior distribution.

### [Registration Metric Evaluation Protocol](21625-registration-metric-evaluation-protocol.md)
The Registration Metric Evaluation Protocol is an optimization-independent method for evaluating rigid registration similarity measures by analyzing their landscape around a known "golden standard" transformation. It distinguishes itself from direct optimization benchmarks by decoupling metric quality assessment from the specific convergence behavior of an optimizer, providing statistical estimates of accuracy, distinctiveness, capture range, and risk of non-convergence.

### [Reconstruction Error (RE) Metric](21653-reconstruction-error-re-metric.md)
The Reconstruction Error (RE) metric quantifies the pixel-wise discrepancy between a rendered image and a ground truth target image using the L2 norm. In the context of Mixture Graphs, it is defined as the maximum L1 distance between the original histogram and a full reconstruction, serving as a dimensionless error relative to unit-normalized mixtures.

### Leak Metric
Measures the fraction of a method's near-plane foreground energy that incorrectly falls on the culled side where the reference is background [S2, unofficial]. Combines proxy reconstruction error, renderer mismatch, soft tails, and overshooting culls [S2, unofficial].
1. Compute method foreground mask $F(R)$ using $\theta_{fg} = 0.04$ [S2, unofficial].
2. Define near-plane region $N$ as pixels in $F(R)$ with $|s| \leq 60$ [S2, unofficial].
3. Define leak region $L$ as pixels in $N$ with $s > 2$ that are not in reference foreground $F(G)$ [S2, unofficial].
4. Sum $\max_c R_c(\mathbf{x})$ over $L$ and $N$ across all grazing views, then take ratio [S2, unofficial].
$$ N = F(R) \cap \{|s| \leq 60\}, \quad L = N \cap \{s > 2\} \setminus F(G) $$
$$ \text{Leak} = \frac{\sum_{\mathbf{x} \in \mathcal{L}} \max_{\mathbf{x}} R_c(\mathbf{x})}{\sum_{\mathbf{x} \in \mathcal{N}} \max_{\mathbf{x}} R_c(\mathbf{x})} $$
Parameters: Foreground threshold $\theta_{fg} = 0.04$. Cut-edge margin $\delta = 2$ (for $s > 2$). Near-plane half-width $w = 60$ (for $|s| \leq 60$) [S2, unofficial].
Pitfall: Averaging per-view ratios on thin grazing bands causes numerical instability. Pooling sums across all views before taking the ratio stabilizes the metric [S2, unofficial].

### Band Fidelity Metric (Sb)
A fidelity metric measuring the structural similarity between a method's render and a reference render over the exposed cut face (reference foreground) [S2, unofficial].
1. Compute scalar luminance $Y(x) = \frac{1}{3} \sum_c I_c(x) \in [0, 1]$ at each pixel $x$ [S2, unofficial].
2. Compute foreground mask $F(I) = \{x : \max_c I_c(x) > \theta_{fg}\}$ with $\theta_{fg} = 0.04$ [S2, unofficial].
3. Compute SSIM between method render and reference restricted to $F(G)$ [S2, unofficial].
4. Average the SSIM values across all perpendicular views of all planes in the evaluated set [S2, unofficial].
Parameters: Foreground threshold $\theta_{fg} = 0.04$. Band $\mathcal{B}$ for $S_b$ is the reference foreground $F(G)$ [S2, unofficial].
Pitfall: Band PSNR is omitted from main tables because operator differences are only hundredths of a decibel and leakage can offset small brightness bias [S2, unofficial].

### Model Validation using RMSE and EMD
A validation procedure assessing model generalization on a hold-out set of 2,000 volume-rendered images not used for training [S3].
*   **RMSE:** Used as the primary evaluation metric for image similarity [S3].
*   **EMD (Earth Mover’s Distance):** Used to measure higher-level similarity between color histograms, mitigating misalignment in histogram space [S3].
Parameters: EMD Cost Normalization: The cost between histogram bins is normalized such that the maximum cost is 1 [S3].
Numbers: Training Time: 16.5 hours. Rendering Time: 0.007 seconds per image. TF Exploration Time: 0.06 seconds. TF Sensitivity Time: 0.49 seconds [S3].

### Baseline Calibration
A calibration procedure that drives a scene reconstruction as close as possible to ground truth in image space without using network losses, to establish a threshold for metamerism [S4, unofficial].
1. For shape reconstruction, use mean-absolute error between rendered and ground-truth views [S4, unofficial].
2. For material reconstruction, use the Dual-Buffer loss to handle Monte Carlo noise from path tracing [S4, unofficial].
3. Compute the baseline score using the network's latent space projection on masked images [S4, unofficial].
$$ \text{score}_{\text{baseline}} = \text{score}(\text{NN}(m(n) \odot \hat{x}(n)), \text{NN}(m(n) \odot x_i(n))) $$
Parameters: $m(n)$: A binary foreground mask that suppresses background regions [S4, unofficial].
Pitfall: Do not mask material experiments because the object's appearance depends on global illumination and indirect lighting; masking would discard appearance cues [S4, unofficial].

## Background
The evaluation of volume rendering and radiance fields has evolved from simple pixel-wise errors to complex metrics addressing temporal stability, geometric consistency, and adversarial robustness [G]. Early work on Surface Light Fields (SLF) introduced specific evaluation methodologies, separating input and evaluation camera sets to assess generalization [S1]. Parameters such as the angle range $\delta$, B-Spline wavelet order $o$, number of basis functions $N$, and regularization parameters $\lambda$ and $\beta$ were optimized to balance bitrate and reconstruction quality [S1]. More recent developments include the IMRC metric for geometry evaluation without ground truth [S1][S2, unofficial], AVI for view consistency [S1], and adversarial robustness metrics like BREN [S1]. The field also includes protocols for evaluating registration metrics independently of optimizers [S1] and ambiguity-aware metrics for inverse rendering [S1]. Specific applications, such as medical volume Gaussian Splatting, have introduced specialized metrics like Leak and Band Fidelity to handle cut-planes and grazing angles [S2, unofficial]. Generative models for volume rendering utilize RMSE and EMD for validation on hold-out sets [S3], while differentiable rendering probes use baseline calibration to evaluate latent space similarities [S4, unofficial].

## Sources
[S1] Surface Light Field Compression Using a Point Cloud Codec, https://doi.org/10.1109/jetcas.2018.2883479, fetched 2026-10-28
[S2] XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting, https://doi.org/10.48550/arxiv.2608.07760, fetched 2026-10-26 (unofficial)
[S3] A Generative Model for Volume Rendering, https://doi.org/10.1109/tvcg.2018.2816059, fetched 2026-10-26
[S4] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
