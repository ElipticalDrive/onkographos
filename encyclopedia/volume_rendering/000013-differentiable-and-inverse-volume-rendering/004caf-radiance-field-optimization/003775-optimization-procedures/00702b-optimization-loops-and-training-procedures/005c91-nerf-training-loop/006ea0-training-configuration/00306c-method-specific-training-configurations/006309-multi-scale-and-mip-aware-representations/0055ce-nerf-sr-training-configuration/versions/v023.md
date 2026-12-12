# NeRF-SR Training Configuration

Also called: NeRF-Supersampling, Ours-SS, Ours-Refine

## Overview
NeRF-SR is a training configuration that enhances the resolution of Neural Radiance Fields (NeRF) by optimizing the network directly at high resolutions using low-resolution input images, rather than upsampling the final rendered output [S1]. It distinguishes itself from standard NeRF by decoupling the training resolution from the input image resolution, allowing the model to learn high-frequency details that are lost in standard low-resolution training [S1].

## How it works
**Inputs:** Low-resolution (LR) training images (e.g., 504×378 for LLFF), camera poses, and intrinsic parameters [S1].
**Outputs:** A trained MLP representing the radiance field, capable of rendering high-resolution (HR) images (e.g., 1008×756 or higher) [S1].
**Data Structures:** The method builds on the standard NeRF MLP architecture [G]. It employs hierarchical sampling with two fixed stages: 64 coarse samples and 64 fine samples per ray [S1].
**Numbered Steps:**
1. Initialize the NeRF MLP parameters [G].
2. Sample a batch of 2048 rays [S1].
3. For each ray, sample 64 coarse points and 64 fine points along the ray segment within the scene bounds [S1].
4. Query the MLP for density and color at all sampled points [S1].
5. Compute the rendered color and depth using standard differentiable volume rendering [G].
6. Compute the loss against the LR ground truth inputs; the exact mathematical formulation is not detailed in the sources [S1].
7. Update the MLP weights using the Adam optimizer [S1].
**Formulas:**
The standard differentiable volume rendering equations compute the final color $\hat{C}$ for a ray $\mathbf{r}$ [G]:
$$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \left( 1 - e^{-\sigma_i \delta_i} \right) \mathbf{c}_i $$
$$ T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j} $$
where $N$ is the total number of samples (128), $\sigma_i$ is the density at sample $i$, $\mathbf{c}_i$ is the color at sample $i$, $\delta_i$ is the distance between adjacent samples, and $T_i$ is the accumulated transmittance up to sample $i$ [G].
**Parameters:**
* Optimizer: Adam [S1].
* Learning Rate: Exponentially decayed from $5 \cdot 10^{-4}$ to $5 \cdot 10^{-6}$ [S1].
* Beta 1: 0.9 [S1].
* Beta 2: 0.999 [S1].
* Batch Size: 2048 rays [S1].
* Epochs: 20 for Blender dataset, 30 for LLFF dataset [S1].
* Dataset Split: 100 views for training, 200 images held out for testing (Blender) [S1].
**Edge Cases and Pitfalls:**
* Arbitrary Scale: NeRF-SR does not support arbitrary-scale super-resolution; it is trained for specific scale factors (e.g., $\times 2, \times 4$) [S1].
* Real-world Data: Supersampling alone is insufficient for complex real-world structures (LLFF); the refinement network is necessary for high-quality results at larger scales ($\times 4$) [S1].
* Precision: The method relies on accurate depth estimation for the refinement stage's backprojection [S1].

## Subtopics

### [Super-NeRF](16427-super-nerf.md)
Super-NeRF is a method for NeRF super-resolution that generates plausible, 3D-consistent high-resolution (HR) details using only low-resolution (LR) observations, without requiring HR ground truth. It distinguishes itself from NeRF-SR by coupling the NeRF with a GAN-based 2D super-resolution backbone and per-view latent codes to explicitly search the latent space of a powerful SR prior, rather than relying on simple linear formulations or HR refinement via per-patch warping. The method employs a Consistency Controlling Super Resolution (CCSR) module and mutual learning between a fixed LR NeRF and a learnable HR NeRF to ensure view consistency.

### Refinement Network (Ours-Refine)
A network that boosts NeRF-SR outputs with texture details and edge sharpness, particularly for real-world LLFF dataset where supersampling alone is insufficient [S1]. During inference, input images are divided into non-overlapping patches and stitched together after refinement [S1]. It uses a fixed number of reference patches ($K=8$) with dimensions $64 \times 64$ [S1]. Inference time is negligible compared to volumetric rendering: ~48 seconds for NeRF's MLP to render a 1008x756 image, plus 1.3 seconds for refinement on a single 1080Ti [S1]. For scale 2, PSNR increases only slightly as supersampling already learns decent HR fields, but LPIPS improves [S1]. For scale 4, refinement is necessary as supersampling derives fewer details [S1]. LLFF $\times 2$ Refined metrics: PSNR 27.34, SSIM 0.842, LPIPS 0.103 [S1]. LLFF $\times 4$ Refined metrics: PSNR 25.59, SSIM 0.759, LPIPS 0.165 [S1].

## Operating characteristics
**Time and Memory Complexity:**
* Training Time: The method consumes no more time than training a HR NeRF [S1].
* Inference Time: For a $1008 \times 756$ image on a single 1080Ti, the NeRF MLP rendering takes ~48 seconds, and the refinement stage takes an additional 1.3 seconds [S1].
**Measured Performance:**
* Blender Dataset: Trained for 20 epochs [S1].
* LLFF Dataset: Trained for 30 epochs [S1].
* Metrics: Evaluated using PSNR, SSIM, and LPIPS [S1].
* LLFF Results (Scale $\times 4$):
  * NeRF-SR (Ours-Refine): PSNR 25.59, SSIM 0.759, LPIPS 0.165 [S1].
  * Baseline NeRF: PSNR 24.47, SSIM 0.701, LPIPS 0.388 [S1].
  * Baseline NeRF-Bi: PSNR 23.90, SSIM 0.676, LPIPS 0.481 [S1].
  * Baseline NeRF-Liif: PSNR 24.76, SSIM 0.723, LPIPS 0.292 [S1].
  * Baseline NeRF-Swin: PSNR 23.26, SSIM 0.685, LPIPS 0.247 [S1].
  * Ours-SS (Supersampling only): PSNR 25.13, SSIM 0.730, LPIPS 0.244 [S1].
**Strengths and Limitations:**
* Strengths: Achieves photorealistic renderings without external data; exploits 3D consistency via supersampling; refinement network significantly improves visual appearance (LPIPS) and detail for real-world scenes [S1].
* Limitations: Does not support arbitrary-scale super-resolution; introduces extra computational overhead compared to standard NeRF (though comparable to HR NeRF training) [S1].

## Background
NeRF-SR was introduced as the first pipeline for high-resolution novel view synthesis using mostly low-resolution inputs [S1]. It addresses the limitation of standard NeRF, which often produces blurry results when trained on low-resolution images, by optimizing the radiance field at high resolutions directly [S1]. The method was developed to improve view synthesis quality on datasets like Blender and LLFF [S1].

## Sources
[S1] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
