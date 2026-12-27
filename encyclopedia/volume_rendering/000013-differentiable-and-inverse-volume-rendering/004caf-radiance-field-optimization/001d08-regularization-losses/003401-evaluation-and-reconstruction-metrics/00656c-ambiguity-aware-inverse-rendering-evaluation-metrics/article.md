# Ambiguity-Aware Inverse Rendering Evaluation Metrics

Also called: Posterior Variance Metrics

## Overview
Ambiguity-Aware Inverse Rendering Evaluation Metrics quantify uncertainty in inverse rendering by measuring the variance of reconstructions across multiple stochastic samples or perturbed conditions [S1]. These metrics evaluate the stability and diversity of the solution space, where a reasonably low $\sigma^2_{invar}$ indicates stability and a reasonably high $\sigma^2_{sample}$ indicates diversity reflecting the true posterior distribution [S1].

## How it works
The method evaluates inverse rendering outputs (typically albedo, illumination, or material fields) by computing statistical moments of the reconstruction distribution [S1, S3]. It relies on the principle that a robust inverse rendering solution should exhibit low variance under invariant conditions (stability) and high variance under ambiguous conditions (diversity) [S1].

**Inputs and Outputs:**
*   **Inputs:** A set of input images $I$, a trained inverse rendering model $M$, and ground truth data $G$ (if available for fidelity metrics) [S1, S3].
*   **Outputs:** Scalar metrics: $\sigma^2_{sample}$, $\sigma^2_{invar}$, FID, MSE, PSNR, SSIM, L1, and auxiliary insertion MSE [S1, S2, S3].

**Data Structures:**
*   **Reconstruction Set:** A collection of $N$ independent reconstructions $\{R_1, R_2, ..., R_N\}$ for the same input or condition [S1, S3].
*   **Metric Values:** Scalars representing variance, distance, or error [S1, S3].

**Steps:**

1.  **Generate Stochastic Samples:**
    Run the inverse rendering model $M$ $N$ times on the same input image $I$ (or same scene parameters) to generate $N$ reconstructions $R_i$ [S1, S3].
    *   For albedo/illumination diversity, $N=5$ is typical [S1].
    *   For material evaluation protocols, $N=10$ is typical [S3].

2.  **Compute Sample Variance ($\sigma^2_{sample}$):**
    Calculate the variance of the reconstructions across the $N$ runs for the same input [S1].
    $$ \sigma^2_{sample} = \frac{1}{N-1} \sum_{i=1}^{N} (R_i - \bar{R})^2 $$
    where $\bar{R} = \frac{1}{N} \sum_{i=1}^{N} R_i$ is the mean reconstruction.
    *   **Interpretation:** A reasonably high value indicates the model captures solution diversity [S1].

3.  **Compute Invariance Variance ($\sigma^2_{invar}$):**
    If evaluating stability under different conditions (e.g., different illumination assumptions or perturbations), compute the variance of the albedo reconstruction under these varying conditions [S1].
    $$ \sigma^2_{invar} = \text{Variance}(R_{\text{albedo}} \text{ under different illumination conditions}) $$
    *   **Interpretation:** A reasonably low value indicates stability; the albedo estimate is robust to illumination changes [S1].

4.  **Compute Fidelity and Naturalness Metrics:**
    *   **Mean Squared Error (MSE):** Compare the mean reconstruction $\bar{R}$ to ground truth $G$ if available [S1].
    *   **Fréchet Inception Distance (FID):** Compare the conditional distribution of reconstructed environment maps (given input images) to the unconditional distribution of environment maps in the training data corpus [S1].
    *   **Non-Reference HDR Metric (PU21-NIQE):** Compute as an additional indicator of naturalness for HDR reconstructions [S1].

5.  **Auxiliary Sphere Insertion (Optional):**
    For lighting estimation, insert a diffuse or specular sphere into the scene using the estimated lighting [S2]. Measure the Mean Squared Error (MSE) between the rendered insertion result and the ground truth HDR panorama [S2].

**Parameters:**
*   $N$: Number of stochastic estimates. Typical values: 5 [S1], 10 [S3].
*   $\lambda_i$: Balancing factors if these metrics are used as regularization losses (see Parent).

**Edge Cases and Pitfalls:**
*   **Deterministic Convergence Trap:** Blindly minimizing $\sigma^2_{invar}$ is not desirable [S1]. A deterministic method that always converges to the same albedo will have $\sigma^2_{invar}=0$, which is sub-optimal [S1].
*   **Scale Ambiguity:** Albedo predictions suffer from inherent scale ambiguity [S3]. Metrics computed without rescaling predictions to the ground truth scale will be misleading [S3].
*   **Spatially-Varying Lighting:** Sphere insertion metrics ignore spatially-varying effects and cannot be used as training losses because ground truth lighting for specific 3D locations of inserted objects is unavailable [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ambiguity_metrics(reconstructions, reconstructions_invar=None, ground_truth=None, lighting_estimator=None, gt_hdr=None):
    """
    Computes ambiguity-aware metrics for inverse rendering.
    
    Args:
        reconstructions: List of N reconstructed images/fields (e.g., albedo, illumination).
        reconstructions_invar: Optional list of reconstructions under different illumination conditions.
        ground_truth: Optional ground truth image/field for fidelity metrics.
        lighting_estimator: Optional function to insert sphere for lighting eval.
        gt_hdr: Optional ground truth HDR panorama for sphere insertion eval.
        
    Returns:
        dict: Computed metrics.
    """
    n_samples = len(reconstructions)
    
    # 1. Compute Mean Reconstruction
    mean_recon = sum(reconstructions) / n_samples
    
    # 2. Compute Sample Variance (Diversity)
    sample_variance = sum((r - mean_recon)**2 for r in reconstructions) / (n_samples - 1)
    
    # 3. Compute Invariance Variance (Stability)
    invar_variance = 0.0
    if reconstructions_invar is not None:
        n_invar = len(reconstructions_invar)
        mean_invar = sum(reconstructions_invar) / n_invar
        invar_variance = sum((r - mean_invar)**2 for r in reconstructions_invar) / (n_invar - 1)
        
    metrics = {
        "sigma2_sample": sample_variance,
        "sigma2_invar": invar_variance
    }
    
    # 4. Fidelity Metrics (if Ground Truth available)
    if ground_truth is not None:
        mse = sum((m - gt)**2 for m, gt in zip(mean_recon, ground_truth)) / len(ground_truth)
        metrics["mse"] = mse
        # PSNR, SSIM, L1 would be computed here using standard libraries
        # metrics["psnr"] = ...
        # metrics["ssim"] = ...
        # metrics["l1"] = ...
        
    # 5. Naturalness Metrics (FID, NIQE)
    # FID and NIQE computation requires external distribution statistics or libraries not specified in sources.
    # metrics["fid"] = compute_fid(reconstructions, training_data_stats)
    # metrics["niqe"] = compute_niqe(reconstructions)
    
    # 6. Auxiliary Sphere Insertion (for Lighting)
    if lighting_estimator is not None and gt_hdr is not None:
        rendered_sphere = lighting_estimator.insert_sphere(mean_recon)
        insertion_mse = sum((r - g)**2 for r, g in zip(rendered_sphere, gt_hdr)) / len(gt_hdr)
        metrics["insertion_mse"] = insertion_mse
        
    return metrics
```

## Subtopics

### Auxiliary Quantitative Evaluation of Lighting Estimation
An evaluation metric that inserts a diffuse or specular sphere into a scene using estimated lighting and measures the MSE between the insertion result and the ground truth HDR panorama [S2]. It serves as an auxiliary result for spatially-varying lighting estimation [S2]. It ignores spatially-varying effects and cannot be used as a training loss because ground truth lighting for specific 3D locations of inserted objects is unavailable [S2].

### StableMaterial Evaluation Protocol
A standardized procedure to evaluate 2D material predictions by mitigating output variance and scale ambiguity, using PSNR, SSIM, and L1 metrics [S3]. It generates 10 separate estimates for albedo and ORM images, averages them, rescales albedo to match ground truth scale, and computes metrics [S3]. It is designed to handle the scale ambiguity inherent in albedo predictions [S3]. On BlenderVault synthetic objects, StableMaterialMV achieves PSNR 24.70, SSIM 0.907, ORM L1 0.018, and ORM PSNR 26.34 [S3]. Derender3D does not produce ORM predictions, while IIR and IID predict albedo, roughness, and metallicness but underperform on albedo/ORM metrics compared to StableMaterial variants [S3].

## Operating characteristics
*   **Time Complexity:** Linear in the number of stochastic samples $N$ and the resolution of the output [S1, S3].
*   **Memory Complexity:** Requires storing $N$ reconstructions for variance computation [S1, S3].
*   **Strengths:** Provides insight into the reliability of inverse rendering solutions, distinguishing between stable and ambiguous reconstructions [S1]. Helps detect overfitting or degenerate solutions that deterministic metrics might miss [S1].
*   **Limitations:** Requires multiple forward passes to generate stochastic samples [S3]. FID scores can be high and less interpretable due to low sample counts and distribution dissimilarity [S1]. Sphere insertion metric is not a full spatial evaluation [S2].
*   **When to Use:** When evaluating the robustness of inverse rendering models in scenarios with ambiguous lighting or materials [S1, S3].
*   **When Not to Use:** When computational resources are limited and only point-estimate accuracy is required [S1].

## Background
Ambiguity-aware metrics originated from the need to evaluate inverse rendering problems where multiple solutions may fit the observed data equally well [S1]. The metrics were applied to diffusion-based priors to measure posterior uncertainty through variance [S1]. The StableMaterial protocol was developed to address scale ambiguity and variance in material prediction from single images [S3]. The sphere insertion metric was proposed for evaluating spatially-varying lighting estimation [S2].

## Sources
[S1] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26
[S2] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
[S3] MaterialFusion: Enhancing Inverse Rendering with Material Diffusion Priors, https://doi.org/10.1109/3dv66043.2025.00079, fetched 2026-10-29
