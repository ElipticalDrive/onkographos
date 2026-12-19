# Variance Regularization

Also called: Variance-based Regularization, Weight and Color Variance Loss

## Overview
Variance Regularization is a set of loss terms applied during the optimization of radiance fields to reduce ambiguity in regions with low texture or few observations, where different weight and color distributions can produce identical rendered colors [S1]. It constrains the variance of the weight distribution along rays and the variance of color values to enforce compact, unambiguous scene representations [S1]. Unlike standard photometric losses that only match pixel colors, this method explicitly penalizes spread in the underlying density and color fields [S1].

## How it works
The method consists of two primary variants: Weight/Color Variance Regularization for ray-based volume rendering [S1], and Variance Regularization for ensemble-based scene representations [S3].

### Inputs and Outputs
**Inputs:**
*   Ray $\mathbf{r}$ defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1][S2, unofficial].
*   Near and far clipping planes $t_n, t_f$ [S1][S2, unofficial].
*   Sample points $t_i$ along the ray [S1][S2, unofficial].
*   Predicted density $\sigma$ and color $\mathbf{c}$ at sample points [S1, S3].
*   Rendered depth $\hat{D}(\mathbf{r})$ and rendered color $\hat{\mathbf{C}}(\mathbf{r})$ [S1].
*   For ensemble methods: Per-member predictions and ground-truth errors [S3].

**Outputs:**
*   Scalar loss values $\mathcal{L}^{\text{w}}_{\text{var}}$, $\mathcal{L}^{\text{c}}_{\text{var}}$, or $L_{\text{var}}$ [S1, S3].

### Data Structures
*   **Ray Samples:** A list of $N$ depth values $t_i$ and corresponding weights $w_i$ [S2, unofficial].
*   **Variance Field:** A 3D grid or implicit function representing the variance $\sigma^2(\mathbf{x})$ for each spatial coordinate [S3].
*   **Error Field:** A 3D grid or implicit function representing the reconstruction error $\delta(\mathbf{x})$ [S3].

### Formulas and Definitions

#### 1. Weight and Color Variance Regularization (Ray-based)
This approach regularizes the variance of the weight distribution $w(\mathbf{r})$ and color distribution $c(\mathbf{r}, d)$ along a ray [S1].

**Weight Variance Loss:**
$$
\mathcal {L}^{\text {w}}_{\text {var}}(\mathbf {r}) = \int _{t_{n}}^{t_{f}} w(\mathbf {r}(t))\left (t-\hat {D}(r)\right )^{2} dt
$$
*   $w(\mathbf{r}(t))$: The transmittance-weighted density at depth $t$ [S1].
*   $\hat{D}(r)$: The expected rendered depth, calculated as $\int_{t_n}^{t_f} t \cdot w(\mathbf{r}(t)) dt$ [S1].
*   $t_n, t_f$: Near and far clipping distances [S1].

**Color Variance Loss:**
$$
\mathcal {L}^{\text {c}}_{\text {var}}(\mathbf {r}) = \int _{t_{n}}^{t_{f}} \mathcal {K}(w(\mathbf {r}(t)))\left (\mathbf {c}(\mathbf {r}(t),\mathbf {d})-\hat {\mathbf {C}}(\mathbf {r})\right )^{2} dt
$$
*   $\mathcal{K}(\cdot)$: The stop-gradient operator. Gradients do not flow through the weight term [S1].
*   $\mathbf{c}(\mathbf{r}(t),\mathbf{d})$: The predicted color at sample point $t$ [S1].
*   $\hat{\mathbf{C}}(\mathbf{r})$: The rendered pixel color, calculated as $\int_{t_n}^{t_f} \mathbf{c}(\mathbf{r}(t),\mathbf{d}) \cdot w(\mathbf{r}(t)) dt$ [S1].

**Total Loss Combination:**
The total loss for a ray is a linear combination of photometric loss, depth loss, and variance losses [S1]:
$$
\mathcal {L}(\mathbf {r}) = \mathcal {L}_{\text {color}}(\mathbf {r}) + \lambda (\mathbf {r})(\lambda _{\text {d}}\mathcal {L}_{\text {depth}}(\mathbf {r})+\lambda _{\text {w}}\mathcal {L}_{\text {var}}^{\text {w}}(\mathbf {r})+\lambda _{\text {c}}\mathcal {L}_{\text {var}}^{\text {c}}(\mathbf {r}))
$$
*   $\lambda(\mathbf{r})$: A view coverage adjustment factor that increases regularization in regions with few observations (e.g., low texture, ceilings) [S1].
*   $\lambda_d, \lambda_w, \lambda_c$: Hyperparameters controlling the weight of depth, weight variance, and color variance losses, respectively [S1].

#### 2. Variance Regularization for Ensembles (Spatial)
This approach aligns the spatial pattern of predicted variance with actual reconstruction error in ensemble methods [S3].

**Probability Density Functions (PDFs):**
Normalize the variance field $\sigma^2(\mathbf{x})$ and error field $\delta(\mathbf{x})$ over the batch of sampled voxels $X$ to create discrete PDFs [S3]:
$$
f_{\sigma^2}(x) = \frac{\sigma^2(x)}{\sum_{x_j \in X} \sigma^2(x_j)}, \quad f_{\delta}(x) = \frac{\delta(x)}{\sum_{x_j \in X} \delta(x_j)}
$$

**Variance Regularization Loss:**
Compute the weighted Kullback-Leibler (KL) divergence between the error density and variance density [S3]:
$$
L_{\text{var}} = \frac{1}{B} \sum_{j=1}^{B} f_{\delta}(x_j) \log \left( \frac{f_{\delta}(x_j)}{f_{\sigma^2}(x_j)} \right)
$$
*   $B$: Batch size (number of sampled voxels) [S3].
*   $x_j$: Coordinates of sampled voxels in the volume extent [S3].

**Gradient Handling:**
Gradients flowing through the error density calculation $f_{\delta}$ must be stopped (detached) so that the model only adjusts the variance, not the error which depends on ground truth [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_weight_variance_loss(t, w, rendered_depth, dt):
    """
    Computes L_var^w for a single ray.
    t: list of depths t_i
    w: list of weights w_i
    rendered_depth: float, the expected depth D_hat(r)
    dt: float, spacing between samples for integral approximation [G]
    """
    diff_sq = [(ti - rendered_depth) ** 2 for ti in t]
    loss = sum(wi * di * dt for wi, di in zip(w, diff_sq))
    return loss

def compute_color_variance_loss(c, w, rendered_color):
    """
    Computes L_var^c for a single ray.
    c: list of colors c_i
    w: list of weights w_i
    rendered_color: list of expected colors C_hat(r)
    """
    # Stop gradient on weights [S1]
    w_detached = w  # Framework-specific gradient stop required
    diff_sq = [(ci - rc) ** 2 for ci, rc in zip(c, rendered_color)]
    loss = sum(wi * di for wi, di in zip(w_detached, diff_sq))
    return loss

def compute_ensemble_variance_loss(sigma2_batch, delta_batch):
    """
    Computes L_var for ensemble methods on a batch of voxels.
    sigma2_batch: list of variance values sigma^2(x)
    delta_batch: list of error values delta(x)
    """
    sum_sigma2 = sum(sigma2_batch)
    sum_delta = sum(delta_batch)
    # Clamp to avoid division by zero [G]
    sum_sigma2 = max(sum_sigma2, 1e-8)
    sum_delta = max(sum_delta, 1e-8)
    
    f_sigma2 = [s / sum_sigma2 for s in sigma2_batch]
    f_delta = [d / sum_delta for d in delta_batch]
    
    # Stop gradients on error density [S3]
    f_delta_detached = f_delta  # Framework-specific gradient stop required
    
    epsilon = 1e-8
    log_ratio = [math.log((fd + epsilon) / (fs + epsilon)) for fd, fs in zip(f_delta_detached, f_sigma2)]
    
    loss = sum(fd * lr for fd, lr in zip(f_delta_detached, log_ratio)) / len(f_delta_detached)
    return loss
```

### Parameters
*   $\lambda_w, \lambda_c, \lambda_d$: Hyperparameters controlling the weight of depth, weight variance, and color variance losses, respectively [S1].
*   $\lambda(\mathbf{r})$: View coverage adjustment factor. Increases in regions with fewer observations [S1].
*   $N=36$: Number of equally-spaced depth samples used in the Concentration of Color Weights metric [S2, unofficial].

### Edge Cases and Pitfalls
*   **Low Texture/Few-Shot Regions:** Standard photometric loss is insufficient here because different weight distributions can yield the same color [S1].
*   **Gradient Flow:** In color variance loss, gradients must not flow through the weight term $\mathcal{K}(w)$ [S1]. In ensemble variance loss, gradients must not flow through the error density $f_\delta$ [S3].
*   **Discrete Approximation:** The integral in ray-based variance loss is approximated by a sum over discrete samples [G].

## Subtopics

### [Depth Variance Regularization](12629-depth-variance-regularization.md)
A regularization term to prevent semi-opaque voxels and floating artifacts by constraining depth variance. It specifically targets the ambiguity of depth in low-texture regions.

### Concentration of Color Weights Metric
A metric that quantifies surface compactness by computing the weighted variance of depth samples along camera rays [S2, unofficial]. It is used for evaluation [S2, unofficial].
*   **Definition:** Computes the weighted variance of depth samples $t_i$ with weights $w_i$ [S2, unofficial].
*   **Formula:** $\Sigma_{t_i} = \frac{\sum_{i=1}^N w_i (t_i - \bar{t})^2}{N-1}$, where $\bar{t} = \frac{\sum_{i=1}^N w_i t_i}{\sum_{i=1}^N w_i}$ [S2, unofficial].
*   **Procedure:** Sample $N=36$ equally-spaced points within $[t_n, t_f]$, calculate weights, compute variance, and average over 1000 randomly synthesized images at 256×256 resolution [S2, unofficial].
*   **Interpretation:** Smaller variance implies a more compact learned surface [S2, unofficial].

### Variance Regularization Loss Function
A loss function designed to align the spatial pattern of predicted variance with the actual reconstruction error in ensemble methods [S3].
*   **Definition:** Minimizes the KL divergence between the normalized error distribution and the normalized variance distribution [S3].
*   **Purpose:** Addresses the issue where variance does not naturally align with error in standard ensemble methods [S3].
*   **Implementation:** Normalizes variance and error fields to PDFs and computes weighted KL divergence. Gradients from error are stopped [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Effectively reduces ambiguity in low-texture and few-shot regions, leading to more compact and accurate surfaces [S1][S2, unofficial]. Aligns uncertainty estimates with actual errors in ensemble methods [S3].
*   **Limitations:** Requires careful tuning of hyperparameters ($\lambda_w, \lambda_c, \lambda_d$) [S1]. The ensemble method requires computing and storing error fields, which may increase memory usage [S3].
*   **When to Use:** Use in indoor scene reconstruction with low-texture areas (e.g., ceilings, walls) [S1]. Use in ensemble-based scene representations to improve uncertainty quantification [S3].

## Background
*   **Origin:** Introduced in "NeRFVS: Neural Radiance Fields for Free View Synthesis via Geometry Scaffolds" (CVPR 2023) [S1].
*   **Development:** The concept of using variance for regularization in radiance fields has been extended to ensemble methods in "Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network" (TVCG 2024) [S3].
*   **Usage:** Used in free view synthesis (FVS) for indoor scenes [S1]. Used in error-aware scene representation networks [S3].

## Sources
[S1] NeRFVS: Neural Radiance Fields for Free View Synthesis via Geometry Scaffolds, https://doi.org/10.1109/cvpr52729.2023.01588, fetched 2026-10-26
[S2] Generative Occupancy Fields for 3D Surface-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2111.00969, fetched 2026-10-29 (unofficial)
[S3] Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network, https://doi.org/10.1109/tvcg.2024.3456357, fetched 2026-10-26
