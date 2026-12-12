# MSE Loss and PSNR Conversion

Also called: Loss Function for Constant Model, MSE Loss, Mean Squared Error, Mean Squared Error Loss, Pixel-wise RGB Mean Squared Error (MSE)

## Overview
MSE Loss computes the mean squared error between predicted and target RGB values to serve as the primary photometric consistency loss for training differentiable volume rendering models [S3, S5, S8, unofficial]. It quantifies the pixel-wise intensity discrepancy, providing a differentiable signal for gradient-based optimization of neural radiance fields [S5, S8, unofficial]. PSNR Conversion transforms this error metric into a logarithmic decibel scale to evaluate reconstruction fidelity, where higher values indicate better quality [S3, S10, unofficial]. Unlike structural metrics like SSIM, MSE treats all pixel errors equally based on magnitude, making it sensitive to large smooth regions but less responsive to perceptual details like specular highlights [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Predicted RGB values ($x$), Target RGB values ($y$). Inputs are typically normalized to the range $[0, 1]$ [S2].
- **Outputs:** Scalar MSE loss value; optionally, PSNR value [S3, S10, unofficial].

**Data Structures:**
- Images/Volumes are represented as tensors or arrays of floating-point values [G].
- For masked variants, a boolean mask identifies valid voxels/pixels [S10, unofficial].

**Steps:**
1. **Normalization:** Normalize RGB values to the range $[0, 1]$ [S2].
2. **Sampling:** Sample random pixel coordinates and generate ray bundles from these coordinates using camera parameters [S8, unofficial].
3. **Rendering:** Perform a forward pass through the volume rendering model to obtain predicted RGB values for the rays [S8, unofficial].
4. **Ground Truth Retrieval:** Sample ground truth RGB values at the corresponding pixel coordinates [S8, unofficial].
5. **Error Calculation:** Compute the element-wise difference between predicted and target values, square the differences, and average them over the batch dimension [S7, S8, unofficial].
   - For masked MSE, calculate the absolute mask threshold: $threshold = mask\_threshold\_rel \cdot \max(mask\_volume)$ [S10, unofficial]. Create a boolean mask where `mask_volume > threshold` [S10, unofficial]. Calculate masked MSE as the mean of squared errors only for voxels inside the mask [S10, unofficial].
6. **PSNR Conversion:** If MSE > 0, calculate PSNR using the logarithmic formula [S3, S10, unofficial]. If MSE is 0, PSNR is infinity [S10, unofficial].
7. **Optimization:** Backpropagate the loss and update model parameters using an optimizer (e.g., Adam) [S8, unofficial].

**Formulas:**
The basic MSE between predicted $x$ and target $y$ over $N$ pixels is:
$$ MSE = \frac{1}{N} \sum_{i=1}^{N} (x_i - y_i)^2 $$
where $x$ is predicted RGB, $y$ is target RGB, and $N$ is the number of pixels [S3, unofficial].

For RGB images, the error per pixel $(x,y)$ can be decomposed by color channel:
$$ e(x,y) = \frac{(R_{gt} - R_{render})^2 + (G_{gt} - G_{render})^2 + (B_{gt} - B_{render})^2}{3} $$
where $R, G, B$ denote the color components at each pixel [S2].

The PSNR is derived from MSE as:
$$ PSNR = -10 \cdot \log_{10}(MSE) $$
or equivalently:
$$ PSNR = 20 \cdot \log_{10}\left(\frac{1}{\sqrt{MSE}}\right) $$
where MSE is the mean squared error [S3, S10, unofficial].

**Parameters:**
- `batch_size`: Number of random pixels sampled per iteration [S8, unofficial].
- `lr`: Adam learning rate [S8, unofficial].
- `mask_threshold_rel`: Relative threshold applied to the normalized mask volume to create the boolean mask (default 0.01) [S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def compute_mse(predicted_rgb: torch.Tensor, target_rgb: torch.Tensor) -> float:
    diff = predicted_rgb - target_rgb
    squared_diff = diff ** 2
    mse = torch.mean(squared_diff)
    return mse.item()

def mse_to_psnr(mse: float) -> float:
    if mse <= 0:
        return float('inf')
    return 20.0 * math.log10(1.0 / math.sqrt(mse))

def compute_masked_mse_and_psnr(volume_pred: torch.Tensor, volume_gt: torch.Tensor, mask_volume: torch.Tensor, mask_threshold_rel: float = 0.01) -> dict:
    max_mask = torch.max(mask_volume)
    threshold = mask_threshold_rel * max_mask
    mask_bool = mask_volume > threshold
    if not torch.any(mask_bool):
        raise RuntimeError("Boolean mask has no true values (empty region).")
    squared_errors = (volume_pred - volume_gt) ** 2
    masked_sq_error = squared_errors[mask_bool]
    masked_mse = float(torch.mean(masked_sq_error))
    masked_psnr = mse_to_psnr(masked_mse)
    return {
        'masked_mse': masked_mse,
        'masked_psnr': masked_psnr,
        'masked_voxel_count': int(torch.sum(mask_bool).item()),
        'volume_shape': list(volume_pred.shape),
        'mask_threshold_rel': mask_threshold_rel,
        'mask_threshold': threshold.item()
    }

def training_step(model, ray_bundle, target_rgb, optimizer):
    predicted_rgb, depth = model.forward(ray_bundle)
    diff = predicted_rgb - target_rgb
    loss = torch.mean(diff ** 2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

**Edge Cases and Pitfalls:**
- If the boolean mask has no true values (empty region), raise a `RuntimeError` [S10, unofficial].
- If MSE is 0.0, PSNR remains infinity to avoid division by zero in the log10 calculation [S10, unofficial].
- MSE is sensitive to outliers and large smooth regions but less responsive to perceptual details [S1, unofficial].

## Subtopics

### [PSNR Metric Calculation](2742-psnr-metric-calculation.md)
PSNR evaluates the photometric quality of reconstructed images or volumes by comparing predicted pixel values against ground-truth references. It quantifies the mean squared error (MSE) between two images on a logarithmic decibel (dB) scale, where higher values indicate better fidelity. Unlike structural metrics such as SSIM, PSNR treats all pixel errors equally based on magnitude, making it sensitive to large smooth regions but less responsive to perceptual details like specular highlights.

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
Masked and Weighted Losses restrict error computation to specific regions of interest (ROI) or apply spatial weights to individual pixels or samples [G]. This family solves the problem of performance and quality analysis being skewed by empty regions, invalid rays, or sensor artifacts that provide no meaningful information for the optimization or evaluation. It sets itself apart from standard metrics by applying validity masks or sensor geometry constraints to ensure that only froxels or pixels containing valid data contribute to the gradient or metric.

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
Computes per-pixel loss gradients for the rasterized framebuffer against target radiance samples, supporting both standard MSE and High Dynamic Range (HDR) loss formulations [S16, unofficial]. Steps: Retrieve target radiance: `expected = context->device_radiance_samples[level]`. Compare with current framebuffer: `context->forward_results[level]->framebuffer.getRGB()` [S16, unofficial]. Compute gradient tensor based on loss_fn enum [S16, unofficial]. Pass gradient to rasterizer backward pass [S16, unofficial]. Parameter: `loss_fn`: Enum selecting loss type. Options: `GSCACHE_LOSS_FUNCTION_MSE`, `GSCACHE_LOSS_FUNCTION_HDR`. Default: `GSCACHE_LOSS_FUNCTION_HDR` [S16, unofficial].

### SMAPE Loss
Image loss function chosen for its stability with high dynamic range images and unbounded values [S17]. Parameter: Epsilon constant $\epsilon = 10^{-5}$ [S17].

### Latent Code Loss
Formula: $L_{latent} = \|\hat{w} - w\|_2^2$ where $\hat{w}$ is the predicted latent code and $w$ is the ground-truth latent code [S18]. $L_{total} = L_{latent} + L_{mask} + L_{map}$ [S18].

### Spread over Range Loss Function
A loss function that encourages precise measurements (low standard deviation within each fill-height) and distinct predictions for different fill-heights (large standard deviation between mean predictions of different fill-heights) [S19]. Steps: Calculate $\sigma(p_l)$, the standard deviation of predictions for each fill-height index $l$. Calculate $\sigma(\bar{p}_l)$, the standard deviation of the mean prediction for each fill-height [S19]. Compute the loss $L$ as the average over $N_l$ of the ratio of within-group standard deviation to between-group standard deviation [S19]. Formula: $L = \frac{1}{N_l} \sum_l \frac{\sigma(p_l)}{\sigma(\bar{p}_l)}$, where $N_l$ is the number of fill-height indices, $\sigma(p_l)$ is the standard deviation of predictions for fill-height index $l$, and $\sigma(\bar{p}_l)$ is the standard deviation of the mean prediction for each fill-height [S19].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Evaluated on NVIDIA RTX A6000 GPU [S1, unofficial].
- **Scaling:** Not given in the sources.
- **Strengths:** Simple to implement, differentiable, widely used as a baseline [S5, S8, unofficial].
- **Limitations:** Sensitive to outliers, does not account for structural similarity or perceptual quality [S1, unofficial].
- **When to use:** Not given in the sources.
- **When not:** Not given in the sources.

## Background
MSE Loss is a fundamental metric in image processing and computer vision, widely adopted in differentiable volume rendering for training neural radiance fields (NeRF) and related models [S1, S5, S8, unofficial]. It originated as a standard error metric for evaluating reconstruction quality and has been adapted for gradient-based optimization in inverse rendering [S1, S5, unofficial]. The conversion to PSNR provides a standardized way to report reconstruction fidelity in decibels [S3, unofficial].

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
