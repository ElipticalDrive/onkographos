# MSE Loss and PSNR Conversion

Also called: Loss Function for Constant Model, MSE Loss, Mean Squared Error, Mean Squared Error Loss, Pixel-wise RGB Mean Squared Error (MSE)

## Overview
MSE Loss computes the pixel-wise Mean Squared Error between predicted and target RGB values to serve as the primary photometric consistency loss for training differentiable volume rendering models [S3, unofficial][S5, unofficial][S8, unofficial]. It focuses strictly on pixel-wise intensity errors, providing a fast, differentiable objective that penalizes large errors quadratically [S3, unofficial][S5, unofficial]. PSNR Conversion transforms this MSE value into a logarithmic Peak Signal-to-Noise Ratio (dB) scale for performance logging and benchmarking [S3, unofficial][S10, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Predicted RGB image tensor $y$ (shape: $[H, W, 3]$ or batched), Target RGB image tensor $x$ (shape: $[H, W, 3]$ or batched), both normalized to $[0, 1]$ [S2][S5, unofficial].
- **Outputs:** Scalar MSE loss value $L_{MSE}$; PSNR value $P$ (for logging) [S3, unofficial][S10, unofficial].

**Data Structures:**
- **RGB Tensors:** Floating-point arrays (typically `float32`) representing color channels [S2][G].
- **Mask (Optional):** Boolean or float array of shape $[H, W]$ indicating valid pixels [S10, unofficial].

**Steps:**
1. **Normalization:** Ensure input RGB values are normalized to the range $[0, 1]$ [S2].
2. **Difference Calculation:** Compute the element-wise difference between predicted and target images: $\Delta = y - x$ [S7, unofficial].
3. **Squaring:** Square the difference: $\Delta^2 = (y - x)^2$ [S7, unofficial].
4. **Masking (Optional):** If a mask $m$ is provided, apply it to the squared errors. Calculate the number of valid pixels $N = \sum m$ [S10, unofficial]. If $N=0$, raise an error or return infinity [S10, unofficial].
5. **Averaging:** Compute the mean squared error. Without mask: $L_{MSE} = \frac{1}{N_{total}} \sum_{i=1}^{N_{total}} (y_i - x_i)^2$ [S3, unofficial][S7, unofficial]. With mask: $L_{MSE} = \frac{1}{N} \sum_{i \in mask} (y_i - x_i)^2$ [S10, unofficial].
6. **PSNR Conversion:** Calculate PSNR for logging. If $L_{MSE} > 0$: $PSNR = 20 \cdot \log_{10}\left(\frac{1}{\sqrt{L_{MSE}}}\right) = -10 \cdot \log_{10}(L_{MSE})$ [S3, unofficial][S10, unofficial]. If $L_{MSE} = 0$: $PSNR = \infty$ [S10, unofficial].

**Formulas:**
- **MSE:**
  $$L_{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - x_i)^2$$
  Where $y_i$ is the predicted RGB value, $x_i$ is the target RGB value, and $N$ is the number of pixels (or masked pixels) [S3, unofficial][S10, unofficial].
- **PSNR:**
  $$PSNR = 20 \cdot \log_{10}\left(\frac{1}{\sqrt{L_{MSE}}}\right)$$
  Where $L_{MSE}$ is the computed mean squared error [S10, unofficial].

**Parameters:**
- **Mask Threshold (Optional):** `mask_threshold_rel` (default 0.01) used to generate the boolean mask from a volume or confidence map [S10, unofficial].
- **Batch Size:** Number of random pixels sampled per iteration for stochastic optimization [S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def compute_mse_and_psnr(predicted_rgb: torch.Tensor, target_rgb: torch.Tensor, mask: torch.Tensor = None) -> dict:
    """
    Computes MSE and PSNR between predicted and target RGB images.
    
    Args:
        predicted_rgb: Tensor of shape (..., 3) with values in [0, 1].
        target_rgb: Tensor of shape (..., 3) with values in [0, 1].
        mask: Optional boolean tensor of shape (...) indicating valid pixels.
        
    Returns:
        Dictionary with 'mse' (float), 'psnr' (float or inf), 'pixel_count' (int).
    """
    # 1. Difference and Squaring
    diff = predicted_rgb - target_rgb
    squared_diff = diff ** 2
    
    # 2. Masking
    if mask is not None:
        # Apply mask to squared errors. Ensure mask is broadcastable to spatial dimensions.
        masked_squared_diff = squared_diff * mask.unsqueeze(-1)
        pixel_count = mask.sum().item()
        
        if pixel_count == 0:
            return {'mse': float('inf'), 'psnr': float('inf'), 'pixel_count': 0}
            
        mse = masked_squared_diff.sum() / pixel_count
    else:
        # Flatten spatial dimensions and average over batch (assumes batch dim is 0)
        flattened = squared_diff.view(squared_diff.shape[0], -1)
        mse = flattened.mean(dim=1).mean()
        pixel_count = squared_diff.numel() // squared_diff.shape[-1]
        
    # 3. PSNR Conversion
    if mse > 0:
        psnr = 20.0 * math.log10(1.0 / math.sqrt(mse))
    else:
        psnr = float('inf')
        
    return {
        'mse': mse.item(),
        'psnr': psnr,
        'pixel_count': pixel_count
    }
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If the mask is empty or MSE is exactly 0, PSNR becomes infinity. Handle this by returning `inf` or a large constant for logging [S10, unofficial].
- **Dynamic Range:** MSE assumes linear color space. Gamma compression should be removed before computing MSE to avoid biasing errors in dark regions [S15].
- **Outliers:** Squaring errors makes MSE sensitive to outliers (e.g., specular highlights or noise) [G].

## Subtopics

### [PSNR Metric Calculation](2742-psnr-metric-calculation.md)
PSNR is a standard benchmark metric used to evaluate the photometric quality of reconstructed images or volumes in novel view synthesis and radiance field optimization. It quantifies the fidelity of a predicted image $y$ against a ground-truth reference $x$ by converting the Mean Squared Error (MSE) into a logarithmic decibel (dB) scale, where higher values indicate better reconstruction quality. Unlike structural metrics such as SSIM, PSNR focuses strictly on pixel-wise intensity errors, making it a fast, objective measure of raw reconstruction accuracy, though it is known to correlate imperfectly with human perception.

### [MSE Bias-Variance Decomposition](3609-mse-bias-variance-decomposition.md)
The MSE Bias-Variance Decomposition separates the Mean Squared Error (MSE) between a predicted value and a ground truth into two distinct components: the variance of the estimator and the squared bias. In differentiable volume rendering, it analyzes stochastic estimators (e.g., in Temporal Anti-Aliasing or inverse rendering), where variance corresponds to temporal instability (flickering) and bias corresponds to systematic reconstruction errors (ghosting). It differs from sibling metrics like PSNR or SSIM by providing a theoretical breakdown of error sources rather than a single scalar score, explaining why optimization might converge to a suboptimal fixed point.

### [SSIM Metric Calculation](3650-ssim-metric-calculation.md)
SSIM is a full-reference image quality metric that evaluates perceptual fidelity by comparing local luminance, contrast, and structural information between a rendered image and a ground truth target. It sets itself apart from pixel-wise metrics like MSE by modeling the Human Visual System's adaptation to structured natural scene information, providing a score that correlates better with human perception. The output is a similarity index ranging from -1 to 1, where 1 indicates identical images; in practice, it is often normalized to [0, 1] or used as a loss term ($1 - \text{SSIM}$) for optimization.

### [Normal-L2 Score Computation](3842-normal-l2-score-computation.md)
The Normal-L2 Score computes the mean squared error between predicted surface normals and ground-truth normals to evaluate geometric fidelity in radiance-field optimization. It differs from sibling metrics like [PSNR Metric Calculation](2742-psnr-metric-calculation.md) by focusing on shading-critical surface orientation rather than color intensity, and from [IoU Loss](7110-iou-loss.md) by measuring local geometric accuracy rather than global silhouette alignment [G].

### [Minkowski's Metric](4347-minkowski-s-metric.md)
Minkowski's Metric is a mathematical metric that treats an image as a 2D signal and calculates the dissimilarities between a reference image $x$ and a test image $y$. It generalizes the Mean Squared Error (MSE) by allowing the exponent $\gamma$ to vary within the range $[1, \infty)$.

### [IoU Loss](7110-iou-loss.md)
IoU Loss is a binary segmentation loss metric that computes the ratio of overlapping voxels above a threshold to the total union of predicted and target voxels. It measures structural overlap on discrete voxel grids rather than continuous intensity differences.

### [Perceptually-motivated variance metric](9969-perceptually-motivated-variance-metric.md)
This metric quantifies the error of an 8-bit ambient occlusion (AO) approximation $T$ by computing the mean squared error (variance) across the log-transformed mean values and log-transformed spatial gradients. It is designed to align with human visual sensitivity to radiance and its changes, specifically tracking both absolute radiance and spatial variations with decreasing marginal sensitivity. Unlike raw pixel MSE, which treats all errors equally, this metric penalizes errors in dark regions and sharp gradients more heavily, reflecting the linear relationship between reflected ambient radiance and accessibility.

### [Depth Accuracy Metrics](10453-depth-accuracy-metrics.md)
Depth Accuracy Metrics evaluate the geometric fidelity of predicted depth maps against ground truth data in radiance field optimization pipelines. They quantify scale- and translation-invariant errors on valid depth pixels. They are used to evaluate depth prior quality and monocular depth estimation outputs in NeRF pipelines.

### [Discrete Wavelet Transform Loss](11910-discrete-wavelet-transform-loss.md)
The Discrete Wavelet Transform (DWT) Loss is a regularization term for Neural Radiance Fields (NeRF) that minimizes the difference between the frequency representations of rendered and ground-truth images by decomposing them into sub-bands. It addresses high-frequency overfitting in few-shot NeRF training by explicitly prioritizing low-frequency learning during early stages. Unlike its sibling [MSE Loss and PSNR Conversion](1651-mse-loss-and-psnr-conversion.md), which compares pixel-wise values globally, the DW loss operates on local structures using patch-based sampling to supervise low and mid-frequency components.

### [RMSE Loss for Constant Model](14613-rmse-loss-for-constant-model.md)
Calculates the Root Mean Squared Error between predicted and observed intensities for a given sigma and q. It serves as a photometric consistency loss in differentiable volume rendering, specifically fitting a constant radiance assumption along a ray.

### [Normalized L1 Loss](15480-normalized-l1-loss.md)
Computes a normalized L1 loss between a reconstructed image and an original image, scaling the loss to the $[0, 1]$ range. It is used in sparse pixel sampling optimization pipelines to provide an error metric for adaptive Gaussian densification and pruning.

### [Masked and Weighted Losses](15713-masked-and-weighted-losses.md)
Masked and Weighted Losses apply spatial masks or adaptive weights to photometric losses to handle empty space, sensor artifacts, multiscale resolutions, or training progress. This family solves the problem of noise, bias, and optimization instability introduced by evaluating losses in regions where no valid signal exists or where sensor artifacts distort supervision [G]. What sets this family apart from its siblings, such as [MSE Loss and PSNR Conversion](1651-mse-loss-and-psnr-conversion.md) and [SSIM Metric Calculation](3650-ssim-metric-calculation.md), is the explicit definition of a binary mask or continuous weight map, ensuring that only valid pixels or froxels contribute to the error calculation [G].

### [Restricted Mean Error Metric](16552-restricted-mean-error-metric.md)
The Restricted Mean Error Metric is a loss function for optimizing scalar weight factors of pre-computed scattering lobe shapes in volume rendering, specifically addressing parameter heterogeneity across voxel clusters. Unlike global mean metrics that obscure local errors, it computes average intensity only for pixels directly visible to specific voxel clusters, allowing the optimizer to identify and correct artifacts like seams per cluster. It is used to optimize SGGX lobe weights via Stochastic Gradient Descent (SGD).

### [Silhouette Loss](17222-silhouette-loss.md)
Silhouette Loss provides boundary supervision for differentiable volume rendering by penalizing discrepancies between predicted surface probabilities and ground-truth image masks. It ensures that the rendered alpha channel aligns with the object's silhouette, preventing geometric artifacts and providing warm-start supervision for fine-grained geometry.

### Greedy proposal matching
A fast assignment strategy used during Phase 1 to compute the L2 matching loss between heuristic samples and learnt proposals [S12, unofficial]. For each heuristic sample, find the closest proposal from the learnt proposer set [S12, unofficial]. Optimal matching (Hungarian algorithm) or strict 1-1 greedy matching significantly slows training [S12, unofficial].

### MSLE Loss
Calculates Mean Squared Logarithmic Error between two RGB colors, optionally weighted by luminance [S13, unofficial]. Formula: $MSLE = \sum_c (\log_2(\frac{b_c + 1.0}{a_c + 1.0}))^2 \cdot w_c$ where $w_c$ is 1.0 or luminance weight [S13, unofficial].

### Blur Loss
L2 loss between the simulated blurry image and the input blurry image [S14]. Parameter: $B(x)$: Input blurry image at pixel x [S14].

### Clipped MSE Loss
A pixel-wise mean squared loss operating in linear color space (no gamma compression) that handles under-exposed and over-exposed values using a one-sided difference based on clipping thresholds [S15]. Parameters: $v_{min}$: The lower clipping threshold for under-exposed values. Values below this are penalized only if they are above the threshold (one-sided difference) [S15]. $v_{max}$: The upper clipping threshold for over-exposed values. Values above this are penalized only if they are below the threshold [S15].

### HDR Loss Gradient Computation
Computes per-pixel loss gradients for the rasterized framebuffer against target radiance samples, supporting both standard MSE and High Dynamic Range (HDR) loss formulations [S16, unofficial]. Steps: Retrieve target radiance: `expected = context->device_radiance_samples[level]`. Compare with current framebuffer: `context->forward_results[level]->framebuffer.getRGB()` [S16, unofficial]. Compute gradient tensor based on `loss_fn` enum [S16, unofficial]. Pass gradient to rasterizer backward pass [S16, unofficial]. Parameter: `loss_fn`: Enum selecting loss type. Options: `GSCACHE_LOSS_FUNCTION_MSE`, `GSCACHE_LOSS_FUNCTION_HDR`. Default: `GSCACHE_LOSS_FUNCTION_HDR` [S16, unofficial].

### SMAPE Loss
Image loss function chosen for its stability with high dynamic range images and unbounded values [S17]. Parameter: Epsilon constant $\epsilon = 10^{-5}$ [S17].

### Latent Code Loss
Formula: $L_{latent} = \|\hat{w} - w\|_2^2$ where $\hat{w}$ is the predicted latent code and $w$ is the ground-truth latent code [S18]. $L_{total} = L_{latent} + L_{mask} + L_{map}$ [S18].

### Spread over Range Loss Function
A loss function that encourages precise measurements (low standard deviation within each fill-height) and distinct predictions for different fill-heights (large standard deviation between mean predictions of different fill-heights) [S19]. Steps: Calculate $\sigma(p_l)$, the standard deviation of predictions for each fill-height index $l$. Calculate $\sigma(\bar{p}_l)$, the standard deviation of the mean prediction for each fill-height [S19]. Compute the loss $L$ as the average over $N_l$ of the ratio of within-group standard deviation to between-group standard deviation [S19]. Formula: $L = \frac{1}{N_l} \sum_l \frac{\sigma(p_l)}{\sigma(\bar{p}_l)}$, where $N_l$ is the number of fill-height indices, $\sigma(p_l)$ is the standard deviation of predictions for fill-height index $l$, and $\sigma(\bar{p}_l)$ is the standard deviation of the mean prediction for each fill-height [S19].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Used as the primary loss in NeRF [S5, unofficial] and Gaussian Splatting [S2] training, typically converging in thousands of iterations depending on scene complexity.
- **Scaling:** Scales linearly with resolution and batch size [S8, unofficial].
- **Strengths:** Simple to implement, differentiable, and provides a clear global error metric [S3, unofficial].
- **Limitations:** Sensitive to outliers and does not account for structural similarity or perceptual quality [S1, unofficial].
- **When to Use:** Baseline photometric loss, ablation studies, or when structural fidelity is less critical than raw intensity accuracy [G].
- **When Not to Use:** When perceptual quality is paramount (use SSIM/LPIPS), or when dealing with high-dynamic range data where log-transformed losses (MSLE) are more stable [S13, unofficial].

## Background
MSE Loss originated as a standard statistical measure for error and was adopted early in neural rendering and inverse graphics as the primary photometric consistency term [S1, unofficial][S5, unofficial]. It is widely used in NeRF [S3, unofficial], 3D Gaussian Splatting [S2], and various volume rendering pipelines [S8, unofficial]. PSNR, derived from MSE, is used to evaluate the quality of novel 2D views alongside other fidelity scores [S1, unofficial].

## Sources
[S1] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S2] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
[S3] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S4] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S5] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S6] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
[S7] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S8] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S9] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S10] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
[S11] hardik0001/ct-reconstruction-gpu, https://github.com/hardik0001/ct-reconstruction-gpu, fetched 2026-10-27 (unofficial)
[S12] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S13] Real-time BC6H compression on GPU, https://github.com/knarkowicz/GPURealTimeBC6H, fetched 2026-10-27 (unofficial)
[S14] Deblurring Neural Radiance Fields with Event-driven Bundle Adjustment, https://doi.org/10.1145/3664647.3680569, fetched 2026-10-27
[S15] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
[S16] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
[S17] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S18] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
[S19] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
