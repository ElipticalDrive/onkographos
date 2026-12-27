# 3D Evaluation Metrics
## Overview
3D Evaluation Metrics quantify the fidelity of reconstructed volumetric or radiance-field representations against ground-truth references, addressing the problem of assessing both geometric accuracy and photometric consistency in 3D reconstruction [S1, unofficial][S3][S4, unofficial]. Unlike sibling methods that focus on specific aspects like mesh topology [Mesh Reconstruction Evaluation](2909-mesh-reconstruction-evaluation.md) or surface orientation [Normal Consistency](3050-normal-consistency.md), this category encompasses a suite of metrics including PSNR, SSIM, and mIoU to provide a comprehensive assessment of reconstruction quality [S1, unofficial][S3][S4, unofficial]. It extends evaluation to 3D volumes and multi-view consistency compared to [PSNR Metric Calculation](2742-psnr-metric-calculation.md), and provides specific algorithmic definitions rather than just aggregated results like [Benchmark Performance Numbers](3471-benchmark-performance-numbers.md).

## How it works
### Inputs and Outputs
*   **Inputs**: Reconstructed volume $V_{pred}$ (normalized to $[0, 1]$ or binarized occupancy) [S1, unofficial][S3]; Ground-truth volume $V_{gt}$ (normalized to $[0, 1]$ or binary occupancy) [S1, unofficial][S3]; Camera poses for novel view synthesis [S4, unofficial].
*   **Outputs**: PSNR (dB), SSIM (0–1), and/or mIoU (0–100%) [S1, unofficial][S3][S4, unofficial].

### Data Structures
*   **Volume**: A 3D tensor of shape $(D, H, W)$ or $(N, D, H, W)$ for multiple views/channels [G].
*   **Occupancy Grid**: A binary 3D tensor where $1$ indicates occupied space and $0$ indicates empty space [G].

### Numbered Steps
1.  **Photometric Evaluation (PSNR and SSIM)**:
    a.  **Normalization**: Ensure $V_{pred}$ and $V_{gt}$ are normalized to the range $[0, 1]$ [S1, unofficial].
    b.  **View Generation**: For radiance fields, render novel views from held-out camera poses [S4, unofficial]. For volumetric data, extract axial, coronal, and sagittal slices [S2, unofficial].
    c.  **MSE Calculation**: Compute the Mean Squared Error (MSE) averaged over all voxels, including background [S1, unofficial]:
        $$ MSE = \frac{1}{N} \sum_{i=1}^{N} (V_{pred}[i] - V_{gt}[i])^2 $$
        where $N$ is the total number of voxels.
    d.  **PSNR Calculation**: Compute PSNR using the normalized maximum value $MAX=1$:
        $$ PSNR = 10 \log_{10} \left( \frac{1}{MSE} \right) $$
        [S1, unofficial].
    e.  **SSIM Calculation**: Compute Structural Similarity Index (SSIM) using a window size of 11 and Gaussian weighting with $\sigma = 1.5$ [S1, unofficial].
2.  **Geometric Evaluation (mIoU for Occupancy)**:
    a.  **Alpha Extraction**: Extract the predicted $\alpha$ volume, which corresponds to the last channel of the predicted volume $V_s$ [S3].
    b.  **Binarization**: Binarize the predicted $\alpha$ volume using a fixed threshold $\tau = 0.05$ [S3]:
        $$ V_{pred\_bin}[i] = \begin{cases} 1 & \text{if } V_{pred}[i] \ge \tau \\ 0 & \text{otherwise} \end{cases} $$
    c.  **Ground Truth Preparation**: Ensure $V_{gt}$ is a binary occupancy volume (upsampled to the target resolution, e.g., $64^3$) [S3].
    d.  **IoU Calculation**: For each semantic category $c$, compute the Intersection-over-Union:
        $$ IoU_c = \frac{|V_{pred\_bin}^c \cap V_{gt}^c|}{|V_{pred\_bin}^c \cup V_{gt}^c|} $$
    e.  **mIoU Aggregation**: Average the per-category IoU scores to obtain the final mIoU metric [S3].

### Parameters
*   **SSIM Window Size**: 11 [S1, unofficial].
*   **SSIM Sigma ($\sigma$)**: 1.5 [S1, unofficial].
*   **Binarization Threshold ($\tau$)**: 0.05 [S3].
*   **MSE Scope**: Includes all voxels (background included) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Overfitting**: Low error on training views but high error on held-out views indicates overfitting, usually caused by insufficient scene coverage [S4, unofficial].
*   **Background Inclusion**: MSE must be averaged over all voxels including background to be comparable with standard definitions [S1, unofficial].
*   **Resolution Mismatch**: Ground truth volumes may need upsampling (e.g., nearest-neighbor interpolation from $32^3$ to $64^3$) to match the prediction resolution [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import convolve

def compute_psnr_ssim_volume(pred_vol: np.ndarray, gt_vol: np.ndarray) -> dict:
    """
    Computes PSNR and SSIM for 3D volumes normalized to [0, 1].
    MSE is averaged over all voxels including background [S1, unofficial].
    SSIM uses window size 11 and sigma 1.5 [S1, unofficial].
    """
    pred = pred_vol.astype(np.float32)
    gt = gt_vol.astype(np.float32)
    
    # 1. Compute MSE averaged over all voxels including background [S1, unofficial]
    mse = np.mean((pred - gt) ** 2)
    
    # 2. Compute PSNR: 10 log10(1/MSE) [S1, unofficial]
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 10 * np.log10(1.0 / mse)
        
    # 3. Compute SSIM with window size 11 and Gaussian weighting sigma=1.5 [S1, unofficial]
    ssim = compute_ssim_3d(pred, gt, window_size=11, sigma=1.5)
        
    return {"psnr": psnr, "ssim": ssim}

def compute_ssim_3d(img1: np.ndarray, img2: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> float:
    """
    Computes 3D SSIM using a sliding window with Gaussian weighting [G].
    Sources specify window size 11 and sigma 1.5 but do not detail the sliding-window implementation [G].
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # Create 3D Gaussian kernel
    coords = np.arange(-window_size // 2 + 1, window_size // 2 + 1)
    xx, yy, zz = np.meshgrid(coords, coords, coords)
    kernel = np.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)
    
    # Compute local statistics via convolution
    mu1 = convolve(img1, kernel, mode='constant')
    mu2 = convolve(img2, kernel, mode='constant')
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = convolve(img1**2, kernel, mode='constant') - mu1_sq
    sigma2_sq = convolve(img2**2, kernel, mode='constant') - mu2_sq
    sigma12 = convolve(img1 * img2, kernel, mode='constant') - mu1_mu2
    
    ssim_val = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
               
    return float(np.mean(ssim_val))

def compute_miou(pred_alpha_vol: np.ndarray, gt_occ_vol: np.ndarray, threshold: float = 0.05) -> float:
    """
    Computes mean Intersection-over-Union (mIoU) for 3D occupancy.
    pred_alpha_vol: Predicted alpha volume (last channel of Vs) [S3].
    gt_occ_vol: Ground truth binary occupancy volume [S3].
    """
    # 1. Binarize predicted alpha volume using threshold tau=0.05 [S3]
    pred_bin = (pred_alpha_vol >= threshold).astype(np.float32)
    
    # 2. Ensure GT is binary
    gt_bin = (gt_occ_vol > 0.5).astype(np.float32)
    
    # 3. Compute IoU for the whole volume (single category)
    intersection = np.sum(pred_bin * gt_bin)
    union = np.sum(pred_bin) + np.sum(gt_bin) - intersection
    
    if union == 0:
        return 0.0
        
    iou = intersection / union
    return iou * 100.0 # Return as percentage
```

## Subtopics

### [Mesh Reconstruction Evaluation](2909-mesh-reconstruction-evaluation.md)
Mesh Reconstruction Evaluation quantifies the geometric fidelity of a reconstructed triangular mesh against a ground-truth reference mesh [G]. It solves the problem of assessing how well a surface reconstruction method captures the true shape, topology, and detail of the underlying scene [G]. Unlike radiance-field metrics that evaluate visual appearance, this method focuses strictly on spatial accuracy, distinguishing it from [PSNR Metric Calculation](2742-psnr-metric-calculation.md) which measures pixel-level photometric error [G]. Choose when assessing surface topology and shape detail [G].

### [Normal Consistency](3050-normal-consistency.md)
Normal Consistency (NC) is a metric for 3D surface reconstruction that measures the angular deviation between estimated surface normals and ground truth normals. It quantifies how well the orientation of the reconstructed surface aligns with the underlying geometry, serving as a complementary measure to distance-based metrics like Chamfer Distance [G]. Unlike distance metrics that assess positional accuracy, NC specifically evaluates surface smoothness and orientation fidelity [G]. Choose when evaluating surface orientation alignment [G].

### [Standard Rendering Metrics](3473-standard-rendering-metrics.md)
Standard Rendering Metrics provide an objective, numerical assessment of image fidelity for 3D reconstructions and novel view synthesis. The primary metric is the Peak Signal-to-Noise Ratio (PSNR), which quantifies pixel-wise reconstruction error in decibels by comparing rendered images against ground-truth references. While PSNR is the standard baseline, it is distinct from perceptual metrics like SSIM or LPIPS because it relies strictly on pixel-wise mathematical differences rather than human visual perception models. Choose for standard photometric baseline evaluation.

### 3D Reconstruction Evaluation (mIoU)
Evaluates 3D geometry learned in a self-supervised manner by minimizing a novel view synthesis objective, using mean intersection-over-union (mIoU) between predicted and ground truth volumes [S3]. Choose when evaluating self-supervised 3D reconstruction from novel views [S3].

### 3D Gaussian Splatting Evaluation Metrics
Evaluation requires holding out photos never trained on, rendering the trained splat from those poses, and comparing against real photos [S4, unofficial]. Sets itself apart from standard metrics by explicitly requiring held-out view testing to detect overfitting from insufficient scene coverage [S4, unofficial]. Choose when validating novel view synthesis generalization [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: PSNR/SSIM computation is $O(N)$ where $N$ is the number of voxels or pixels. SSIM requires convolution, adding a factor related to window size. mIoU is $O(N)$ for voxel-wise comparison [G].
*   **Memory Complexity**: $O(N)$ to store the volumes and intermediate buffers for SSIM [G].
*   **Strengths**: PSNR and SSIM provide a standard baseline for photometric quality [S1, unofficial][S2, unofficial]. mIoU provides a direct geometric measure for occupancy grids [S3].
*   **Limitations**: SSIM parameters (window size, sigma) must be chosen carefully [S1, unofficial]. mIoU requires a threshold, which can be sensitive to the choice of $\tau$ [S3].
*   **When to Use**: Use PSNR/SSIM for photometric evaluation of novel views or volume slices [S2, S4, unofficial]. Use mIoU for evaluating self-supervised 3D geometry reconstruction [S3]. Use LPIPS for perceptual quality assessment [S4, unofficial].

## Background
3D evaluation metrics have evolved alongside 3D reconstruction techniques. The use of mIoU for 3D reconstruction evaluation in self-supervised settings was introduced in works like Fast and Explicit Neural View Synthesis [S3]. The evaluation of 3D Gaussian Splatting relies on held-out view metrics including LPIPS to assess generalization [S4, unofficial]. PSNR and SSIM are computed on volumes normalized to $[0, 1]$ with MSE averaged over all voxels including background [S1, unofficial]. SSIM50 uses a window size of 11 and Gaussian weighting with $\sigma = 1.5$ [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S3] Fast and Explicit Neural View Synthesis, https://doi.org/10.1109/wacv51458.2022.00009, fetched 2026-10-30
[S4] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
