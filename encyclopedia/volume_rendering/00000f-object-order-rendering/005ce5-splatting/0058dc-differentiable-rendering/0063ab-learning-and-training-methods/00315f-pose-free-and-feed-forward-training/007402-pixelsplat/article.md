# pixelSplat

Also called: 3D Gaussian Splats from Image Pairs, DepthSplat, Epipolar Transformer Gaussian Splatting

## Overview
pixelSplat is a feed-forward model that reconstructs a 3D radiance field parameterized by 3D Gaussian primitives from a pair of input images, enabling real-time, memory-efficient rendering and fast 3D reconstruction at inference time [S2]. It solves the problem of local minima inherent to sparse, locally supported representations in generalizable novel view synthesis, where non-differentiable pruning or splitting (used in single-scene optimization) cannot be applied because gradients must back-propagate through the representation [S2]. Unlike light-field transformers which do not reconstruct editable 3D scene representations, pixelSplat generates an explicit 3D representation that is renderable in real time, remains editable, and is cheap to train [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A pair of images $I_1, I_2$ and their associated camera parameters (intrinsic matrix $K$ and pose $T$) [S2].
*   **Output:** A set of pixel-aligned 3D Gaussian primitives, each defined by mean $\mu$, covariance $\Sigma$, opacity $\alpha$, and scale $S$ [S2].

**Data Structures:**
The model predicts parameters for a Gaussian primitive at each pixel $u$ of the reference image [S2]. The Gaussian parameters are:
*   $\mu \in \mathbb{R}^3$: 3D mean position.
*   $\Sigma \in \mathbb{R}^{3 \times 3}$: 3D covariance matrix.
*   $\alpha \in [0, 1]$: Opacity.
*   $S \in \mathbb{R}^3$: Scale vector [S2].

**Steps:**

1.  **Feature Extraction:**
    Pass each reference image through a ResNet-50 and a ViT-B/8 vision transformer, both pre-trained using a DINO objective, and sum their pixel-wise outputs to generate features $F[u]$ for each pixel $u$ [S2].

2.  **Epipolar Transformer (Scale Resolution):**
    Perform two rounds of epipolar cross-attention to encode features between the two views [S2]. This step utilizes frequency-based positional encoding of depth to resolve scale ambiguity (since SfM poses are scaled by an arbitrary unknown scalar $s_i$) [S2]. The transformer infers cross-view pixel correspondences and associates them with positionally encoded depth values [S2].

3.  **Probabilistic Gaussian Prediction:**
    Predict a dense probability distribution over 3D space using a neural network $f$ conditioned on the feature $F[u]$ for each pixel $u$ [S2]. Specifically, it predicts a depth distribution $p_i(d | u)$ for pixel $u$ in view $i$ [S1].

4.  **Differentiable Sampling (Reparameterization Trick):**
    Sample Gaussian means from the predicted dense probability distribution to avoid local minima [S2]. The sampling operation is made differentiable via a reparameterization trick that couples the density of a sampled Gaussian primitive to the probability of that location [S2].
    *   Sample depth: $d_i \sim p_i(d | u)$ [S1].
    *   Unproject to 3D: $\mu_i(u) = \pi^{-1}(u, d_i; K_i, T_i)$, where $\pi^{-1}$ is the unprojection function, $u$ is the pixel coordinate, $d_i$ is the sampled depth, $K_i$ is the camera intrinsic matrix, and $T_i$ is the camera pose [S1].

5.  **Implicit Primitive Spawning/Deletion:**
    During training, when receiving a gradient that would increase the opacity of a Gaussian at a 3D location, the model increases the probability that the Gaussian will be sampled at that location again in the future [S2]. This implicitly spawns or deletes primitives during training without non-differentiable operations [S2].

6.  **Rendering:**
    Render the predicted 3D Gaussian primitives using standard differentiable Gaussian splatting rasterization to produce the output image [S2].

**Formulas:**
*   Feature aggregation: $F[u]$ from ResNet-50 + ViT-B/8 [S2].
*   Depth sampling: $d_i \sim p_i(d | u)$ [S1].
*   Mean unprojection: $\mu_i(u) = \pi^{-1}(u, d_i; K_i, T_i)$ [S1].
*   Network output: $\phi, \boldsymbol{\delta}, \boldsymbol{\Sigma}, \mathbf{S} = f(\mathbf{F}[\mathbf{u}])$ [S2].

**Parameters:**
*   Training resolution: $256 \times 256$ pixels [S2].
*   Loss function: Combination of Mean Squared Error (MSE) and Perceptual Distance (LPIPS) [S2].
*   Optimizer: Adam [S2].

**Edge Cases and Pitfalls:**
*   **Scale Ambiguity:** SfM poses are scaled by arbitrary unknown scalars, making metric depth prediction from a single image impossible. The epipolar transformer resolves this by finding cross-view correspondences [S2].
*   **Local Minima:** Gaussian primitives have local support; gradients vanish if the distance to the correct location exceeds a few standard deviations. Also, loss may not decrease monotonically if Gaussians traverse empty space. pixelSplat avoids this via differentiable sampling from a dense probability distribution [S2].
*   **Out-of-Distribution Views:** Reflective surfaces often appear transparent, and Gaussians appear billboard-like when viewed from out-of-distribution camera poses [S2].

## Subtopics

### [Splatt3R Training Procedure with Loss Masking](15873-splatt3r-training-procedure-with-loss-masking.md)
This method defines the training pipeline for Splatt3R, a feed-forward model that predicts 3D Gaussian primitives directly from uncalibrated stereo image pairs to enable real-time novel view synthesis. It distinguishes itself from sibling methods like [pixelSplat](6464-pixelsplat.md) by eliminating explicit pose regression overhead and using a specific loss masking strategy to prevent the model from hallucinating geometry in regions occluded from the context views.

## Operating characteristics
*   **Time Complexity:** pixelSplat accelerates rendering by 2.5 orders of magnitude (three orders of magnitude in Related Work) compared to state-of-the-art light field transformers [S2]. Inference cost is approximately 650 times less than the next-fastest baseline for encoding one scene and rendering 100 images [S2].
*   **Memory Complexity:** Uses significantly less memory per ray at training time compared to baselines [S2].
*   **Measured Performance:** On RealEstate10K with 2 context views, 3 target views, $256 \times 256$ resolution, and NVIDIA A100 GPU: PSNR 26.40, SSIM 0.873, LPIPS 0.127, Model-stage latency 120.57 ms, Model-stage scene/s 8.29, rFPS 462.29, GPU memory 2.77 GiB [S1].
*   **Strengths:** Real-time and memory-efficient rendering; fast 3D reconstruction at inference time; generates an explicit, editable 3D representation; significantly less resource-intensive than baselines like pixelNeRF and GPNR; produces higher perceptual quality (lower LPIPS) and avoids ghosting artifacts caused by incorrect depth predictions found in models without epipolar encoding [S2].
*   **Limitations:** Reflective surfaces often appear transparent; Gaussians appear billboard-like from out-of-distribution views [S2].
*   **When to use:** Wide-baseline novel view synthesis from sparse image pairs where real-time rendering and explicit 3D representation are required [S2].
*   **When not to use:** When metric depth is required without epipolar context, or when out-of-distribution generalization to highly reflective scenes is critical [S2].

## Background
pixelSplat was introduced by Charatan, Li, Tagliasacchi, and Sitzmann from MIT and Simon Fraser University/University of Toronto [S2]. It was presented at CVPR 2024 [S2]. The method builds on the principles of differentiable rendering and 3D Gaussian Splatting [19], adapting them for generalizable, feed-forward reconstruction from sparse views [S2].

## Sources
[S1] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S2] PixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01840, fetched 2026-10-26
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
