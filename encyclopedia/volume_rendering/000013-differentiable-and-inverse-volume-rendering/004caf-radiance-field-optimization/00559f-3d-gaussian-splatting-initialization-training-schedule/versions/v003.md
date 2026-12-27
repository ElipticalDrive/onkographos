# 3D Gaussian Splatting Initialization & Training Schedule

Also called: LiDAR-guided 3DGS Training, Pseudo-view Guided 3DGS Training

## Overview
This method defines a structured training schedule for 3D Gaussian Splatting that combines LiDAR-guided initialization with diffusion-based pseudo-view guidance [S1]. It builds on [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by introducing specific initialization and scheduling protocols [S1].

## How it works
**Inputs:**
- LiDAR point clouds [S1].
- RGB images [S1].
- A pre-trained Diffusion Model with a VAE encoder and decoder [S1].

**Outputs:**
- Optimized 3D Gaussian parameters [S1].

**Data Structures:**
- **3D Gaussian Model:** Standard 3DGS representation initialized with points derived from LiDAR [S1].
- **Pseudo Views:** Rendered images from randomly sampled views, used as input to the diffusion model [S1].

**Steps:**
1. **LiDAR-to-Color Projection:** For each LiDAR frame, project the 3D LiDAR points onto the corresponding 2D image frame to assign RGB color values to each point [S1].
2. **3D Reprojection:** Reproject the now-colored LiDAR points back into 3D space to create a set of colored 3D points [S1].
3. **Voxel Downsampling:** Accumulate all frames of point clouds and voxel-downsample with a voxel size of 5 [S1].
4. **Warm-up Phase:** Train the 3D Gaussian model for 500 iterations without sampling pseudo views [S1].
5. **Guided Phase:** For the remaining iterations, sample 4 pseudo views every 10 iterations [S1].
   - Render the current 3D Gaussian model to obtain pseudo-view images [S1].
   - Pass the rendered pseudo-view through the VAE Encoder to obtain a latent feature map [S1].
   - Add noise at level $t$ to the latent feature, where $t \sim [t_{min}, t_{max}]$ [S1].
   - Denoise the latent feature using the Diffusion Model from level $t$ down to $t_{min}$ [S1].
   - Decode the denoised latent feature to obtain the generated guidance image [S1].
   - Use the generated image to compute a loss term that regularizes the training [S1].
6. **Classifier-Free Guidance:** During the first training stage, set both text prompts and reference images to empty with a 10% probability [S1].

**Parameters:**
- **Voxel Size:** 5 [S1].
- **Warm-up Iterations:** 500 [S1].
- **Pseudo-view Sampling Frequency:** 4 views every 10 iterations [S1].
- **Total Training Iterations:** 50,000 [S1].
- **Diffusion Noise Level:** $t_{max} = 10$ [S1]. $t_{min}$ is not explicitly given in the sources [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Improved 3D Gaussian Splatting Optimization Pipeline](18760-improved-3d-gaussian-splatting-optimization-pipeline.md)
This method defines a structured training schedule for 3D Gaussian Splatting that integrates multi-scale rendering, adaptive pruning, improved densification heuristics, and optimized spherical harmonics (SH) evaluation to accelerate convergence and improve reconstruction quality. It distinguishes itself from standard 3D Gaussian Splatting by explicitly decoupling the resolution schedule and densification logic from the default training timeline, utilizing a fixed 30,000-iteration budget with a resolution switch at 5,000 iterations.

## Operating characteristics
Total training budget is 50,000 iterations [S1]. Pseudo views are sampled at a frequency of 4 views every 10 iterations [S1]. The method requires a pre-trained Diffusion Model and VAE for guidance generation [S1].

## Background
This method was introduced in "SGD: Street View Synthesis with Gaussian Splatting and Diffusion Prior" [S1]. It utilizes a fine-tuned Diffusion Model to generate guidance images for randomly sampled pseudo views during training [S1].

## Sources
[S1] SGD: Street View Synthesis with Gaussian Splatting and Diffusion Prior, https://doi.org/10.1109/wacv61041.2025.00375, fetched 2026-10-27
