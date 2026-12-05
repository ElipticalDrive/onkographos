# VS-Splat Voxel Selection
Also called: Ours, VS-Splat selection

## Overview
VS-Splat is a learnable voxel selection mechanism that predicts confidence scores via Gumbel-Sigmoid to refine opacity values, enabling end-to-end training of sparse-view 3D Gaussian Splatting [S1, unofficial]. It distinguishes itself from opacity-based thresholding (OBT) by automatically identifying object-centric voxels without manual threshold tuning, while avoiding the extreme sparsity of simple Straight-Through Estimator (STE) applications [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid (resolution $H \times W \times D$) containing candidate 3D Gaussians; 2D feature maps extracted from input views (e.g., via DINOv1) [S1, unofficial].
*   **Output:** A binary mask or refined opacity values indicating selected voxels; the final rendered image using only selected voxels [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D grid where each cell may contain $M$ fine-grained primitives (Gaussians). In the reference implementation, $H=W=D=48$ and $M=16$ [S1, unofficial].
*   **Confidence Scores:** A scalar value per voxel predicted by a Selective Feature Refinement (SFR) module [S1, unofficial].

**Algorithm Steps:**
1.  **Feature Extraction:** Extract 2D feature maps from input images using a pre-trained encoder (e.g., DINOv1) [S1, unofficial].
2.  **3D Compression:** Compress features into the 3D voxel grid using a 3D convolutional compressor $C$, reducing channel dimension from $2C$ to $\tilde{C}$ (e.g., $1536 \to 128$) [S1, unofficial].
3.  **Confidence Prediction:** Pass compressed features through the SFR module (containing $R$ residual convolutional blocks, e.g., $R=2$) to predict confidence scores for each voxel [S1, unofficial].
4.  **Gumbel-Sigmoid Sampling:** Apply Gumbel-Sigmoid to the predicted confidence scores to generate stochastic binary selections. The temperature $\tau$ controls the sharpness of the selection [S1, unofficial].
5.  **Opacity Refinement:** Use the selected voxels to refine the opacity values of the Gaussians. Voxels with low confidence are effectively pruned or assigned low opacity [S1, unofficial].
6.  **Rendering:** Perform differentiable rendering using only the selected voxels [S1, unofficial].

**Parameters:**
*   **Gumbel-Sigmoid Temperature ($\tau$):** Linearly annealed from 1.0 to 0.1 over the first 50,000 iterations, then fixed at 0.1 for remaining training and inference [S1, unofficial].
*   **Voxel Resolution:** $H=W=D=48$ (in reference experiments) [S1, unofficial].
*   **Primitives per Voxel ($M$):** 16 [S1, unofficial].

**Pitfalls:**
*   Using a deterministic Sigmoid instead of Gumbel-Sigmoid fails to select object-centric voxels, leading to significant quality drops [S1, unofficial].
*   Simply applying STE to confidence scores results in selecting an extremely limited number of voxels (e.g., 121 vs 19,587), degrading performance [S1, unofficial].
*   Manual threshold tuning in OBT is unreliable; excessive generation of fine-grained primitives in background regions degrades quality [S1, unofficial].

## Subtopics

### Deterministic Sigmoid selection
A variant replacing Gumbel-Sigmoid with the deterministic Sigmoid function. It fails to properly select object-centric voxels, leading to significant rendering quality drops (PSNR 18.01, SSIM 0.835, LPIPS 0.288 on CO3D) and uses only 2,223 voxels [S1, unofficial].

### [Straight-Through Estimator (STE) for Confidence Scores](9636-straight-through-estimator-ste-for-confidence-scores.md)
A gradient approximation technique used in voxel selection schemes to enable backpropagation through discrete selection decisions. It extends gradients beyond the hard selection boundary to prevent optimization stalling. However, applying STE directly to confidence scores without the Gumbel-Sigmoid refinement results in extreme sparsity (121 voxels on CO3D) and poor metrics (PSNR 14.71).

## Operating characteristics
*   **Performance:** On the CO3D dataset, VS-Splat achieves PSNR 21.31, SSIM 0.863, LPIPS 0.213, using 19,587 voxels [S1, unofficial].
*   **Comparison:** Outperforms OBT (PSNR 21.21, 22,867 voxels) and STE (PSNR 14.71, 121 voxels) while using ~15% fewer voxels than OBT [S1, unofficial].
*   **Efficiency:** Uses a fixed voxel grid resolution ($48^3$) and generates 16 primitives per selected voxel [S1, unofficial].
*   **Strengths:** Automatically identifies object-centric voxels without manual threshold tuning; better than OBT in avoiding background noise [S1, unofficial].
*   **Limitations:** Requires careful annealing of $\tau$; deterministic alternatives fail significantly [S1, unofficial].

## Background
VS-Splat was proposed in "VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views" [S1, unofficial]. It addresses the limitations of opacity-based thresholding (OBT) in sparse-view reconstruction, where manual threshold tuning is unreliable and often leads to excessive background primitives or insufficient object coverage [S1, unofficial]. The method integrates learnable voxel selection into the Gaussian Splatting pipeline, leveraging Gumbel-Sigmoid for differentiable selection [S1, unofficial].

## Sources
[S1] VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views, https://doi.org/10.48550/arxiv.2609.12343, fetched 2026-10-26 (unofficial)
