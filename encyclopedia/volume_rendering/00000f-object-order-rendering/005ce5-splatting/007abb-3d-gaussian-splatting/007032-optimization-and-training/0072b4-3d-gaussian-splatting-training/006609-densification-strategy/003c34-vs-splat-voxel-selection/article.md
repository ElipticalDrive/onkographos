# VS-Splat Voxel Selection
Also called: Ours, VS-Splat selection

## Overview
VS-Splat Voxel Selection is a learnable, differentiable mechanism for selecting relevant 3D voxels in feed-forward Gaussian Splatting, designed to isolate object-centric geometry while suppressing background noise [S1, unofficial]. It distinguishes itself from static thresholding methods by predicting confidence scores via Gumbel-Sigmoid and refining opacity values, thereby enabling end-to-end training of the selection process [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D voxel grid features and base Gaussian parameters (position, scale, rotation, opacity).
- Output: A binary selection mask and refined opacity values for rendering.

**Data Structures:**
- **Voxel Grid:** A 3D array of resolution $H \times W \times D = 48^3$ [S1, unofficial].
- **Primitives:** Each selected voxel generates $M=16$ fine-grained Gaussian primitives [S1, unofficial].
- **Confidence Scores:** A scalar value per voxel predicted by the network, processed through Gumbel-Sigmoid [S1, unofficial].

**Parameters:**
- **Gumbel-Sigmoid Temperature ($\tau$):** Linearly annealed from $1.0$ to $0.1$ over the first $50,000$ training iterations, then fixed at $0.1$ for the remainder of training and inference [S1, unofficial].
- **Opacity Threshold (baseline):** A fixed value of $0.005$ was found optimal for the baseline Opacity-Based Thresholding (OBT) method [S1, unofficial].

**Steps:**
1. **Feature Extraction:** Extract 2D feature maps from input images using a pre-trained backbone (e.g., DINOv1) [S1, unofficial].
2. **3D Compression:** Compress features into the 3D voxel grid using a 3D convolutional compressor, reducing channels from $2C=1,536$ to $\tilde{C}=128$ [S1, unofficial].
3. **Confidence Prediction:** Predict a confidence score for each voxel [S1, unofficial].
4. **Selection via Gumbel-Sigmoid:** Apply the Gumbel-Sigmoid function to the confidence scores with temperature $\tau$ to produce differentiable selection probabilities [S1, unofficial].
5. **Opacity Refinement:** Use the selection probabilities to refine the opacity values of the Gaussians associated with each voxel [S1, unofficial].
6. **Rendering:** Render the image using only the selected voxels and their refined primitives [S1, unofficial].

**Formula:**
The selection probability is computed as $p = \sigma\left(\frac{\logit + g}{\tau}\right)$, where $\sigma$ is the logistic sigmoid, $\logit$ is the predicted confidence score, $g = -\ln(-\ln(u))$ is Gumbel noise with $u \sim \mathcal{U}(0,1)$, and $\tau$ is the temperature parameter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def vs_splat_voxel_selection(voxel_features, temperature_tau, base_opacities):
    # Step 1: Predict confidence scores (network architecture not specified in sources)
    confidence_scores = predict_confidence_scores(voxel_features)
    # Step 2: Apply Gumbel-Sigmoid for differentiable selection
    selection_probabilities = gumbel_sigmoid(confidence_scores, temperature_tau)
    # Step 3: Determine selected voxels (threshold 0.5 for inference)
    selected_mask = [1.0 if p > 0.5 else 0.0 for p in selection_probabilities]
    # Step 4: Refine opacities (multiply base Gaussian opacities by selection probability)
    refined_opacities = [b * p for b, p in zip(base_opacities, selection_probabilities)]
    return selected_mask, refined_opacities

def gumbel_sigmoid(logits, temperature):
    # Sample from Uniform(0, 1)
    u = [random.random() for _ in logits]
    # Gumbel(0, 1) = -log(-log(U))
    gumbel_noise = [-math.log(-math.log(val + 1e-20)) for val in u]
    # Compute Gumbel-Sigmoid: sigmoid((logits + gumbel_noise) / temperature)
    probabilities = [1.0 / (1.0 + math.exp(-(l + g) / temperature)) for l, g in zip(logits, gumbel_noise)]
    return probabilities
```

**Edge Cases and Pitfalls:**
- **Over-segmentation:** Using an opacity threshold of $0$ (generating primitives for all voxels) degrades rendering quality due to excessive fine-grained primitives in background regions [S1, unofficial].
- **Under-segmentation:** Simply applying Straight-Through Estimator (STE) to confidence scores results in selecting an extremely limited number of voxels ($121$ on CO3D), leading to poor reconstruction [S1, unofficial].
- **Deterministic Sigmoid Failure:** Replacing Gumbel-Sigmoid with a deterministic Sigmoid function fails to select object-centric voxels properly, causing significant quality drops (PSNR $18.01$ vs $21.31$) [S1, unofficial].

## Subtopics

### [Straight-Through Estimator (STE) for Confidence Scores](9636-straight-through-estimator-ste-for-confidence-scores.md)
The Straight-Through Estimator (STE) for confidence scores is a gradient approximation technique used in voxel selection schemes to enable backpropagation through discrete selection decisions. It extends gradients beyond the hard selection boundary to prevent optimization stalling. However, using STE alone without the Gumbel-Sigmoid refinement leads to selecting an extremely limited number of voxels ($121$ on CO3D) and poor performance (PSNR $14.71$).

### Deterministic Sigmoid selection
A variant replacing Gumbel-Sigmoid with the deterministic Sigmoid function [S1, unofficial]. It fails to properly select object-centric voxels, causing significant quality drops (PSNR $18.01$, SSIM $0.835$, LPIPS $0.288$) and using only $2,223$ voxels on the CO3D dataset [S1, unofficial]. The binary approximation in a stochastic way via Gumbel-Sigmoid encourages the network to select object-voxels in an appropriate manner [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- The method uses a fixed voxel grid resolution of $48^3$ and generates $16$ primitives per selected voxel [S1, unofficial].
- The number of voxels selected is significantly lower than baseline methods [S1, unofficial]. On the CO3D dataset, VS-Splat uses $19,587$ voxels, which is approximately $15\%$ fewer than the Opacity-Based Thresholding (OBT) method ($22,867$ voxels) [S1, unofficial].

**Measured Performance:**
- On the CO3D dataset, VS-Splat achieves PSNR $21.31$, SSIM $0.863$, and LPIPS $0.213$ [S1, unofficial].
- It outperforms OBT (PSNR $21.21$, SSIM $0.859$, LPIPS $0.223$) and other variants like STE (PSNR $14.71$) and Sigmoid (PSNR $18.01$) [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Effectively selects object-centric voxels, reduces memory footprint by using fewer voxels, and improves rendering quality compared to static thresholding [S1, unofficial].
- **Limitations:** Requires careful tuning of the Gumbel-Sigmoid temperature and training schedule [S1, unofficial]. The deterministic Sigmoid variant performs poorly, indicating the necessity of the stochastic Gumbel-Sigmoid approach [S1, unofficial].

**When to Use:**
- Use when end-to-end training of voxel selection is desired and object-centric reconstruction is the primary goal [S1, unofficial].
- Avoid when computational resources are extremely limited and the deterministic Sigmoid variant is considered, as it performs poorly [S1, unofficial].

## Background
VS-Splat was introduced in the paper "VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views" [S1, unofficial]. The method addresses the issue of excessive generation of fine-grained primitives in non-object regions, which degrades rendering quality in standard Gaussian Splatting approaches [S1, unofficial]. It builds on the 3D Gaussian Splatting representation and integrates a Selective Feature Refinement (SFR) module containing $R=2$ residual convolutional blocks to refine opacity values based on predicted confidence scores [S1, unofficial].

## Sources
[S1] VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views, https://doi.org/10.48550/arxiv.2609.12343, fetched 2026-10-26 (unofficial)
