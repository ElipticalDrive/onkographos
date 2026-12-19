# Evaluation and Reconstruction Metrics

Also called: Evaluation Methodology for SLF

## Overview
This family comprises metrics and protocols used to quantify the fidelity, geometric consistency, and stability of radiance field and volume rendering reconstructions [G]. Unlike the sibling regularization losses which guide optimization, these metrics serve as post-hoc or auxiliary evaluation tools to assess generalization, temporal coherence, and robustness [G]. They address problems such as detecting flickering in dynamic scenes, evaluating geometry without ground-truth depth, measuring adversarial stability, and decoupling metric quality from optimizer convergence [G].

## Shared principles
The methods in this family share the additive composition, gradient injection, and common priors mechanisms defined in [Regularization losses](1413-regularization-losses.md).

## Subtopics

### [Temporal Instability Metric](1921-temporal-instability-metric.md)
Quantifies temporal coherence by measuring frame-to-frame variation in reconstruction error. Unlike static metrics such as PSNR or SSIM, it captures stability over time rather than per-frame accuracy. Choose it to detect flickering artifacts in dynamic scenes or novel view synthesis.

### [Inverse Mean Residual Color (IMRC) Metric](10556-inverse-mean-residual-color-imrc-metric.md)
Evaluates geometric quality by measuring transmittance-density-weighted residual color in decibels. Unlike PSNR or Chamfer Distance, it targets geometry consistency without requiring ground-truth depth. Choose it to assess radiance field geometry quality in a ground-truth-free manner.

### [Across View-direction Inconsistency (AVI) Metric](11106-across-view-direction-inconsistency-avi-metric.md)
Quantifies geometrical inconsistency between adjacent viewing directions by warping views using ground-truth optical flow. Unlike standard photometric metrics, it measures consistency by masking occlusion artifacts. Choose it to evaluate structural coherence in multi-view scenarios and distinguish 3D volumetric methods from 2D post-processing.

### [Ray Diversity Objective](13003-ray-diversity-objective.md)
Quantifies the variation of rays observing a specific mesh face, combining geometric grazing angle penalties with spatial variance. Unlike photometric residuals or temporal stability metrics, it explicitly evaluates view coverage quality. Choose it to ensure highly varied novel views for better reconstruction.

### [Adversarial Robustness Evaluation](16421-adversarial-robustness-evaluation.md)
Assesses reconstruction network stability by measuring sensitivity to small, targeted input perturbations using the BREN ratio. Unlike standard fidelity metrics, it targets worst-case adversarial vulnerabilities. Choose it to evaluate resilience against adversarial attacks.

### [Ambiguity-Aware Inverse Rendering Evaluation Metrics](19381-ambiguity-aware-inverse-rendering-evaluation-metrics.md)
Quantifies uncertainty in inverse rendering by measuring the variance of reconstructions across multiple stochastic samples. Unlike deterministic accuracy metrics, it evaluates the stability and diversity of the solution space. Choose it to assess how well reconstructions reflect the variance of the true posterior distribution.

### [Registration Metric Evaluation Protocol](21625-registration-metric-evaluation-protocol.md)
An optimization-independent method for evaluating rigid registration similarity measures using a known "golden standard" transformation. Unlike direct optimization benchmarks, it decouples metric quality assessment from optimizer convergence. Choose it to characterize the landscape of a similarity measure for optimization suitability.

### [Reconstruction Error (RE) Metric](21653-reconstruction-error-re-metric.md)
Quantifies the pixel-wise discrepancy between a rendered image and a ground truth target image using the L2 norm. Unlike perceptual or structural metrics, it provides a direct data fidelity term. Choose it as a primary baseline for evaluating the accuracy of reconstructed geometry and material properties.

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
The evaluation of volume rendering and radiance fields has evolved from simple pixel-wise errors to complex metrics addressing temporal stability, geometric consistency, and adversarial robustness [G]. Early work on Surface Light Fields (SLF) introduced specific evaluation methodologies, separating input and evaluation camera sets to assess generalization [S1]. Parameters such as the angle range $\delta$, B-Spline wavelet order $o$, number of basis functions $N$, and regularization parameters $\lambda$ and $\beta$ were optimized to balance bitrate and reconstruction quality [S1]. Specific applications, such as medical volume Gaussian Splatting, have introduced specialized metrics like Leak and Band Fidelity to handle cut-planes and grazing angles [S2, unofficial]. Generative models for volume rendering utilize RMSE and EMD for validation on hold-out sets [S3], while differentiable rendering probes use baseline calibration to evaluate latent space similarities [S4, unofficial].

## Sources
[S1] Surface Light Field Compression Using a Point Cloud Codec, https://doi.org/10.1109/jetcas.2018.2883479, fetched 2026-10-28
[S2] XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting, https://doi.org/10.48550/arxiv.2608.07760, fetched 2026-10-26 (unofficial)
[S3] A Generative Model for Volume Rendering, https://doi.org/10.1109/tvcg.2018.2816059, fetched 2026-10-26
[S4] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
