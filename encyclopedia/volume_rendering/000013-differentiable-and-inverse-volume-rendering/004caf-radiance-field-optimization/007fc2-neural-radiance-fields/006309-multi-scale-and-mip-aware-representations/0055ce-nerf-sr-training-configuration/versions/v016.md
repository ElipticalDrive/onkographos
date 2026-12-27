# NeRF-SR Training Configuration

Also called: NeRF-SR, NeRF Super-Resolution

## Overview
NeRF-SR is a training configuration for super-resolving Neural Radiance Fields (NeRF) from low-resolution (LR) inputs to generate high-resolution (HR) novel views without requiring HR ground truth or external data [S1]. It distinguishes itself from standard NeRF training by employing a supersampling strategy that leverages 3D consistency to recover high-frequency details, and optionally a patch-based refinement network for real-world scenes where supersampling alone is insufficient [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of LR images (e.g., 504×378) from known camera poses [S1].
*   **Output:** HR novel view synthesis (e.g., 1008×756 or higher) [S1].

**Data Structures:**
*   **NeRF Model:** Standard MLP-based NeRF structure with coarse and fine networks [S1].
*   **Reference Patches:** A set of $K$ reference patches extracted from a reference image $I_{REF}$ [S1].

**Steps:**
1.  **Training Setup:** Initialize a standard NeRF model. For each batch, sample 2048 rays [S1].
2.  **Hierarchical Sampling:** For each ray, sample 64 points using the coarse network to estimate depth and opacity, then sample 64 additional points using the fine network [S1].
3.  **Supersampling Rendering:** Render the image at the target HR resolution. The supersampling strategy exploits 3D consistency by sampling rays at HR pixel centers, allowing the NeRF to learn high-frequency details directly from the LR input constraints [S1].
4.  **Refinement (Optional):** For real-world datasets (LLFF), apply a refinement network to boost texture details and edge sharpness [S1].
    *   Divide the input image into non-overlapping patches [S1].
    *   For each patch $P_{i,j}$, compute the 3D world coordinate using estimated depth $d_{i,j}$ and camera parameters, then backproject to the reference view [S1].
    *   Extract $K$ reference patches from $I_{REF}$ based on these back-projected coordinates (discarding points outside $I_{REF}$) [S1].
    *   Input the current patch and reference patches into the refinement network to produce the refined patch [S1].
    *   Stitch refined patches together [S1].

**Formulas:**
Patch backprojection for refinement:
$$ P_{i,j}^{REF} = K_{REF} T (K_n^{-1} d_{i,j} P_{i,j}^e) $$
where $P_{i,j}^e$ is the pixel location on the current view, $d_{i,j}$ is the estimated depth, $K_n$ and $K_{REF}$ are the intrinsic matrices of the current and reference views, and $T$ is the extrinsic transformation from the current view to the reference view [S1].

**Parameters:**
*   **Optimizer:** Adam with $\beta_1 = 0.9$, $\beta_2 = 0.999$ [S1].
*   **Batch Size:** 2048 rays per batch [S1].
*   **Learning Rate:** Exponentially decayed from $5 \cdot 10^{-4}$ to $5 \cdot 10^{-6}$ [S1].
*   **Sampling:** Hierarchical sampling with 64 coarse samples and 64 fine samples [S1].
*   **Epochs:** 20 epochs for Blender dataset; 30 epochs for LLFF dataset [S1].
*   **Dataset Split:** 100 views for training, 200 images held out for testing [S1].
*   **Refinement Patches:** $K=8$ reference patches, dimensions $64 \times 64$ [S1].

**Edge Cases and Pitfalls:**
*   **Arbitrary Scale:** NeRF-SR does not support arbitrary-scale super-resolution; it is trained for specific scale factors (e.g., $\times 2, \times 4$) [S1].
*   **Real-world Complexity:** Supersampling alone may be insufficient for complex real-world scenes (LLFF), requiring the refinement network [S1].
*   **Reference Image Selection:** The reference image for refinement is typically the first image in the dataset, which is omitted from metric calculations [S1].

## Subtopics

### Refinement Network (Ours-Refine)
A post-processing step that boosts NeRF-SR outputs with texture details and edge sharpness, particularly for real-world LLFF dataset where supersampling alone is insufficient [S1]. It uses a fixed number of reference patches ($K=8$) with dimensions $64 \times 64$ [S1]. During inference, input images are divided into non-overlapping patches and stitched together after refinement [S1]. For scale $\times 2$, PSNR increases slightly but LPIPS improves; for scale $\times 4$, refinement is necessary as supersampling derives fewer details [S1]. Inference time is ~48 seconds for NeRF's MLP to render a 1008×756 image, plus 1.3 seconds for refinement on a single 1080Ti [S1]. LLFF $\times 2$ Refined: PSNR 27.34, SSIM 0.842, LPIPS 0.103 [S1]. LLFF $\times 4$ Refined: PSNR 25.59, SSIM 0.759, LPIPS 0.165 [S1].

## Operating characteristics
*   **Time Complexity:** Training time consumes no more time than training an HR NeRF [S1]. Inference time for NeRF's MLP is ~48 seconds for a 1008×756 image on a single 1080Ti, with refinement adding ~1.3 seconds [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On LLFF dataset (504×378 input), NeRF-SR with refinement achieves PSNR 27.34 (×2) and 25.59 (×4), outperforming baselines like NeRF, NeRF-Bi, and NeRF-Liif [S1].
*   **Strengths:** Generates photorealistic HR views without external data; exploits 3D consistency for detail recovery [S1].
*   **Limitations:** Does not support arbitrary-scale super-resolution; introduces extra computation overhead [S1].

## Background
NeRF-SR was introduced as the first pipeline for HR novel view synthesis using mostly low-resolution inputs [S1]. It builds on the standard NeRF framework [S1]. The method was developed to address the lack of HR ground truth in many real-world scenarios [S1].

## Sources
[S1] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
