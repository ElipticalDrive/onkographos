# 3DGS Loss Function
Also called: PyGS Loss Function

## Overview
The 3DGS Loss Function is a photorealistic optimization objective used in 3D Gaussian Splatting to minimize the difference between rendered images and ground-truth views [S1, unofficial]. It combines mean squared error (MSE) and structural similarity index measure (SSIM) to balance pixel-wise accuracy with perceptual quality [S1, unofficial].

## How it works
**Inputs and outputs:** The method takes a rendered color image $\hat{C}$ and a ground-truth color image $C$ as inputs, and outputs a scalar loss value $\mathcal{L}$ [S1, unofficial].

**Data structures:** $C$ and $\hat{C}$ are tensors of shape $(H, W, 3)$ representing ground-truth and rendered RGB values respectively [G].

**Numbered steps:** 
1. Compute the Mean Squared Error (MSE) between $C$ and $\hat{C}$ [S1, unofficial].
2. Compute the Structural Similarity Index (SSIM) between $C$ and $\hat{C}$ [S1, unofficial].
3. Calculate the weighted sum using the hyperparameter $\lambda$ [S1, unofficial].
4. Backpropagate the gradient of $\mathcal{L}$ to update Gaussian parameters (positions, covariances, opacities, colors) [S1, unofficial].

**Formulas:** The total loss is defined as $\mathcal{L} = \lambda \cdot \text{MSE}(C, \hat{C}) + (1 - \lambda) \cdot \text{SSIM}(C, \hat{C})$ [S1, unofficial]. Here, $\text{MSE}(C, \hat{C}) = \frac{1}{N} \sum_{i=1}^{N} (C_i - \hat{C}_i)^2$, where $N$ is the total number of pixels [G]. $\text{SSIM}(C, \hat{C})$ is the Structural Similarity Index, computed as a local windowed metric averaged over the image [G]. Note that standard implementations minimize $1 - \text{SSIM}$, but the source explicitly writes $+ \text{SSIM}$ [S1, unofficial][G].

**Parameters:** $\lambda$ is a hyperparameter balancing the MSE and SSIM loss terms; its value is not explicitly stated but implied to be tuned [S1, unofficial].

**Edge cases and pitfalls:** Standard floating-point precision is assumed for calculations [G]. SSIM computation requires window sizes, so boundary pixels typically need padding or special handling [G]. If $C$ and $\hat{C}$ are identical, MSE is $0$ and SSIM is $1$ [G].

## Subtopics

### DropoutGS Loss Function
Extends the original 3DGS loss with depth and RDR constraints [S2]. The total loss is $\mathcal{L} = \mathcal{L}_{gs} + \lambda_{depth}\mathcal{L}_{depth} + \lambda_{RDR}\mathcal{L}_{RDR}$ [S2]. $\mathcal{L}_{gs}$ denotes the original 3DGS loss, $\mathcal{L}_{depth}$ is depth regularization from DNGaussian, and $\mathcal{L}_{RDR}$ is the RDR loss [S2]. $\lambda_{depth}$ and $\lambda_{RDR}$ balance the respective constraints, but their values are not explicitly given [S2].

### RaySplats Loss Function
Replaces the $L_1$ norm and spherical harmonics of 3DGS with an $L_2$ norm and RGB color components [S3]. The loss is $\mathcal{L} = (1 - \lambda) L_2 + \lambda \mathcal{L}_{\text{D-SSIM}}$ [S3]. $\lambda$ balances pixel-wise accuracy and perceptual similarity [S3].

## Operating characteristics
Time complexity is dominated by the rendering pass and SSIM window operations [G]. Memory complexity requires storing ground-truth and rendered images for gradient computation [G]. Strengths include combining pixel-level fidelity with perceptual quality [S1, unofficial]. Limitations include slower SSIM computation compared to MSE and the need to tune $\lambda$ [S1, unofficial]. It is used when photorealistic rendering is the primary goal [S1, unofficial].

## Background
The function is based on the optimization procedures of 3D Gaussian Splatting (Kerbl et al., 2023) [S1, unofficial]. PyGS adapts this for large-scale scenes using pyramidal representations and density control strategies such as splitting and cloning [S1, unofficial]. The loss combination is a standard approach in differentiable rendering pipelines [G].

## Sources
[S1] PyGS: Large-scale Scene Representation with Pyramidal 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2405.16829, fetched 2026-10-26 (unofficial)
[S2] DropoutGS: Dropping Out Gaussians for Better Sparse-view Rendering, https://doi.org/10.1109/cvpr52734.2025.00074, fetched 2026-10-26
[S3] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
