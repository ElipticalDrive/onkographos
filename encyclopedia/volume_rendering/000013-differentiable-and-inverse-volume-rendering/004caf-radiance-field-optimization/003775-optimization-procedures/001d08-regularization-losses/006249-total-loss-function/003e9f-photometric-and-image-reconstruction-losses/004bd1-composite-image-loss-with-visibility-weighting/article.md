# Composite Image Loss with Visibility Weighting

Also called: Color and Silhouette Loss, L_c + lambda * L_m, Objective Function, Optimization Loss Function, Total Optimization Loss, Visibility-weighted Photometric Loss

## Overview
Composite Image Loss with Visibility Weighting is a training objective for differentiable volume rendering that minimizes the discrepancy between rendered images and ground-truth observations by combining photometric fidelity terms with auxiliary regularization [S6]. It solves the problem of background interference in radiance field optimization by weighting pixel-wise reconstruction errors using a visibility map [S6]. It sets itself apart from standard photometric losses by explicitly masking out background pixels during the computation of L1 and SSIM terms, ensuring that the network only learns the appearance of the foreground object [S6]. It builds on [Photometric and Image Reconstruction Losses](9789-photometric-and-image-reconstruction-losses.md).

## How it works
The method computes a composite loss $\mathcal{L}_c$ that aggregates multiple image-space metrics, weighted by a visibility map $V_M$ to suppress background contributions [S6].

**Inputs and Outputs:**
*   **Inputs:** Rendered image $I_r$, ground-truth image $I_{gt}$, visibility map $V_M$ (binary or soft mask indicating foreground pixels), and hyperparameters $\lambda_1, \lambda_{SSIM}, \lambda_{LPIPS}, \lambda_{sc}, \lambda_{vm}$ [S6].
*   **Outputs:** Scalar composite loss $\mathcal{L}_c$ and total loss $\mathcal{L}$ [S6].

**Data Structures:**
*   $I_r, I_{gt}$: Tensors of shape $(H, W, 3)$ representing RGB images [S6].
*   $V_M$: Tensor of shape $(H, W)$ with values in $[0, 1]$ [S6].

**Formulas:**
The composite image loss is defined as [S6]:
$$
\mathcal{L}_c = \lambda_1 \mathcal{L}_1(V_M \odot I_r, V_M \odot I_{gt}) + \lambda_{SSIM} \mathcal{L}_{SSIM}(V_M \odot I_r, V_M \odot I_{gt}) + \lambda_{LPIPS} \mathcal{L}_{LPIPS}(I_r, I_{gt})
$$
where $\odot$ denotes the Hadamard (element-wise) product [S6].
*   $\mathcal{L}_1(A, B)$ is the L1 loss (mean absolute error) [S6].
*   $\mathcal{L}_{SSIM}(A, B)$ is the D-SSIM loss ($1 - \text{SSIM}$) [S5, S6].
*   $\mathcal{L}_{LPIPS}(A, B)$ is the perceptual loss using VGG features [S2, S6].

The total loss may include regularization terms for sampling coordinates ($\mathcal{L}_{sc}$) and the visibility map itself ($\mathcal{L}_{vm}$) [S6]:
$$
\mathcal{L} = \mathcal{L}_c + \lambda_{sc} \mathcal{L}_{sc} + \lambda_{vm} \mathcal{L}_{vm}
$$

**Parameters (Typical Values from [S6]):**
*   $\lambda_1 = 0.8$
*   $\lambda_{SSIM} = 0.2$
*   $\lambda_{LPIPS} = 0.005$
*   $\lambda_{sc} = 0.001$
*   $\lambda_{vm} = 0.15$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_image_loss_with_visibility_weighting(I_r, I_gt, V_M, 
                                                 lambda_1=0.8, 
                                                 lambda_ssim=0.2, 
                                                 lambda_lpips=0.005,
                                                 lambda_sc=0.001, 
                                                 lambda_vm=0.15,
                                                 L_sc=None, 
                                                 L_vm=None):
    """
    Computes the composite image loss with visibility weighting.
    
    Args:
        I_r: Rendered image tensor (H, W, 3).
        I_gt: Ground truth image tensor (H, W, 3).
        V_M: Visibility map tensor (H, W), values in [0, 1].
        lambda_1: Weight for L1 loss.
        lambda_ssim: Weight for SSIM loss.
        lambda_lpips: Weight for LPIPS loss.
        lambda_sc: Weight for sampling coordinate regularization.
        lambda_vm: Weight for visibility map regularization.
        L_sc: Pre-computed sampling coordinate regularization loss.
        L_vm: Pre-computed visibility map regularization loss.
        
    Returns:
        Total loss scalar.
    """
    # 1. Apply visibility mask to rendered and ground-truth images for L1 and SSIM
    # Expand V_M to (H, W, 1) for broadcasting across color channels
    V_M_expanded = V_M.reshape(H, W, 1)
    I_r_masked = I_r * V_M_expanded
    I_gt_masked = I_gt * V_M_expanded
    
    # 2. Compute L1 loss on masked images
    # Mean absolute error over all pixels
    l1_loss = mean(abs(I_r_masked - I_gt_masked))
    
    # 3. Compute SSIM loss on masked images
    # D-SSIM is 1 - SSIM, computed as a standard differentiable metric [G]
    ssim_score = ssim_metric(I_r_masked, I_gt_masked)
    ssim_loss = 1.0 - ssim_score
    
    # 4. Compute LPIPS loss on full images (unmasked)
    # Perceptual loss using VGG features, computed as a standard differentiable metric [G]
    lpips_loss = lpips_metric(I_r, I_gt)
    
    # 5. Combine into composite image loss
    L_c = (lambda_1 * l1_loss) + (lambda_ssim * ssim_loss) + (lambda_lpips * lpips_loss)
    
    # 6. Add regularization terms if provided
    L_total = L_c
    if L_sc is not None:
        L_total += lambda_sc * L_sc
    if L_vm is not None:
        L_total += lambda_vm * L_vm
        
    return L_total
```

**Edge Cases and Pitfalls:**
*   **LPIPS Masking:** Unlike L1 and SSIM, the LPIPS term is *not* masked by $V_M$ in the primary formulation [S6]. This means background reconstruction errors still contribute to the loss [S6].

## Subtopics

### [SRF-Loss](6978-srf-loss.md)
SRF-Loss is the composite objective function used to train SuRFNet for generating high-quality Sparse Radiance Fields (SRFs) from partial or noisy inputs. It addresses the problem of ensuring that generated 3D radiance fields not only match the input density and color statistics but also produce visually accurate renderings from novel views. It sets itself apart from simple pixel-wise reconstruction losses by incorporating a 3D-supervised density/radiance component and an online perceptual loss that explicitly optimizes for rendering quality.

### [NTS Training Objective](18042-nts-training-objective.md)
The NTS Training Objective is a composite loss function designed to optimize UV volumes and neural texture stack parameters for real-time rendering of human performances. It solves the problem of training differentiable radiance fields by combining photometric, perceptual, semantic, UV-metric, and silhouette losses. Unlike methods that sample image patches during training, this objective renders entire images, leveraging a memory-saving framework that disentangles appearance and geometry.

### [Recovery-stage optimization objective](18623-recovery-stage-optimization-objective.md)
The recovery-stage optimization objective is a composite loss function designed to restore rendering quality and minimize artifacts introduced by feature and attribute quantization in differentiable volume rendering pipelines. It sets itself apart from sibling methods by explicitly combining image-space reconstruction, teacher-student feature distillation, and explicit constraints on geometric offsets and scaling factors, rather than relying solely on perceptual or standard L2 losses.

### [Loss Combination](19944-loss-combination.md)
Loss Combination aggregates photometric, geometric, and coverage error signals into a single scalar value for backpropagation during differentiable volume rendering training. It extends composite image reconstruction losses by incorporating auxiliary geometric and occupancy constraints to regularize the optimization landscape.

### Single Image 3D Reconstruction Loss
A composite loss function used to optimize geometry, material, and lighting from a single image without supervision [S7, unofficial]. It combines image loss ($L_{im}$), silhouette IoU loss ($L_{msk}$), perceptual loss ($L_{per}$), and Laplacian regularization ($L_{lap}$) [S7, unofficial]. The network predicts relative vertex offsets, a 256x256 texture map, and lighting parameters (256x256 RGB env map or K=32 SG coefficients) [S7, unofficial]. The image loss weight $\alpha_{im}$ is set to 20 [S7, unofficial].

### Frequency Domain and Spectral Losses
This variant supervises synthesized signals in the frequency domain to leverage smaller local variability [S8]. It computes spectral loss ($L_{spec}$) on real/imaginary components, amplitude loss ($L_{amp}$), phase loss ($L_{phase}$), and time domain loss ($L_{time}$) [S8]. The total loss is $L_{total} = L_{spec} + \lambda_{amp} L_{amp} + \lambda_{phase} L_{phase} + \lambda_{time} L_{time} + \lambda_{stft} L_{stft} + \lambda_{energy} L_{energy}$ [S8]. Typical weights are $\lambda_{amp}=0.5, \lambda_{phase}=0.5, \lambda_{time}=100, \lambda_{stft}=1, \lambda_{energy}=5$ [S8].

### Gaussian Splatting Loss
A composite loss for Gaussian Splatting training that combines MSE and LPIPS losses over multiple novel views [S9]. The formula is $L_{gs} = \sum_{m=1}^M (\text{MSE}(I^m_{render}, I^m_{gt}) + \lambda \cdot \text{LPIPS}(I^m_{render}, I^m_{gt}))$, where $M$ is the number of novel views and $\lambda=0.05$ [S9].

### Composite Loss with Depth and Flow Supervision
This variant aggregates color, depth, and optical flow losses: $\mathcal{L} = \mathcal{L}_{rgb} + \lambda_z \mathcal{L}_z + \lambda_f \mathcal{L}_f$ [S10]. It is used for joint pose and dynamic radiance field optimization, with the flow loss $\mathcal{L}_f$ often removed after 20% of the refinement phase to focus on reconstruction quality [S10].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Combines local (L1) and perceptual (SSIM, LPIPS) cues; flexible regularization [S6].
*   **Limitations:** Requires an accurate visibility map (segmentation mask) for the L1/SSIM terms [S6]. The unmasked LPIPS term may still penalize background errors [S6].
*   **When to use:** When training radiance fields on datasets with non-uniform backgrounds or when background segmentation is available [S6].
*   **When not to use:** Not given in the sources.

## Background
The visibility-weighted composite loss formulation is detailed in Gaussian Splatting for unconstrained image collections [S6]. Combining color and silhouette losses for neural rendering optimization appears in HumanNeRF [S4].

## Sources
[S1] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26
[S2] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S3] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
[S4] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
[S5] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
[S6] Gaussian in the Wild: 3D Gaussian Splatting for Unconstrained Image Collections, https://doi.org/10.1007/978-3-031-73116-7_20, fetched 2026-10-27
[S7] DIB-R++: Learning to Predict Lighting and Material with a Hybrid Differentiable Renderer, https://doi.org/10.48550/arxiv.2111.00140, fetched 2026-10-26 (unofficial)
[S8] Acoustic Volume Rendering for Neural Impulse Response Fields, https://doi.org/10.52202/079017-1417, fetched 2026-10-26
[S9] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
[S10] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
