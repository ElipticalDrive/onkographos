# Fuse-and-Refine Integration into DepthSplat
Also called: DepthSplat + Ours

## Overview
This method integrates the Fuse-and-Refine module into the publicly available DepthSplat implementation to improve feed-forward novel view synthesis [S1]. It enhances feature aggregation and refinement to produce higher fidelity 3D Gaussian Splatting reconstructions from sparse input views [S1]. It distinguishes itself from the base DepthSplat implementation by adding a fusion and refinement stage that boosts PSNR and LPIPS, and from sibling methods like 4DGS and GS-LRM by offering superior performance under identical sparse-view constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Input images and their corresponding camera poses [S1].
*   **Outputs:** 3D Gaussian parameters suitable for rasterization via DepthSplat [S1].

**Data Structures:**
The internal tensor layouts and exact architectural details of the Fuse-and-Refine module are not given in the sources [S1].

**Steps:**
1. **Base Feature Extraction:** The input images are processed by the DepthSplat backbone to extract initial features [G].
2. **Fuse-and-Refine Integration:** The Fuse-and-Refine module is inserted into the DepthSplat pipeline to aggregate and refine the extracted features [S1].
3. **Gaussian Parameter Prediction:** The refined features are used to predict the 3D Gaussian parameters (mean, covariance, opacity, color) [G].
4. **Rasterization:** The predicted Gaussians are rasterized using the DepthSplat renderer to generate novel views [G].

**Parameters:**
*   **Training Resolution:** $128 \times 192$ pixels [S1].
*   **Training Data:** Subset of the DL3DV dataset, consisting of 1,000 scenes [S1].
*   **Input Views (Training):** 2 views per scene [S1].
*   **Input Views (Evaluation):** 4 views per scene [S1].
*   **Test Scenes:** 10 scenes [S1].

**Edge Cases and Pitfalls:**
*   **Resolution:** The method was evaluated at a reduced resolution ($128 \times 192$) [S1]. Performance at other resolutions is not given in the sources [S1].
*   **Generalization:** The method is evaluated on generalization from 2 input views to 4 input views [S1]. Performance on other view counts is not given in the sources [S1].

## Subtopics

### [Multi-View Feature Extraction Pipeline](22858-multi-view-feature-extraction-pipeline.md)
The Multi-View Feature Extraction Pipeline aggregates geometry-aware features from multiple input views to produce a unified low-resolution feature tensor. It distinguishes itself by combining multi-view transformer features, monocular depth priors, and cost-volume matching evidence, outputting a fixed $H/4 \times W/4$ resolution tensor suitable for downstream compression or rendering. It builds on [Fuse-and-Refine Integration into DepthSplat](9958-fuse-and-refine-integration-into-depthsplat.md).

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources [S1].

**Measured Performance:**
Evaluated on the DL3DV dataset (10 test scenes, 4 input views) after retraining on a subset (1,000 scenes, 2 input views) at $128 \times 192$ resolution [S1]. The integration of the Fuse-and-Refine module into DepthSplat yields the following improvements over the baseline DepthSplat: PSNR increases from 16.57 to 17.66, LPIS increases from 0.4108 to 0.4426, and LPIPS decreases from 0.4272 to 0.4019 [S1].

**Strengths and Limitations:**
The method significantly outperforms baselines like 4DGS and GS-LRM in feed-forward novel view synthesis tasks [S1]. The provided quantitative evaluation is limited to the DL3DV dataset, the $128 \times 192$ resolution, and the 2-to-4 view configuration [S1]. Qualitative comparisons are also provided on the RealEstate10K dataset [S1].

## Background
The Fuse-and-Refine module was proposed in the paper "Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting" [S1]. The authors validated the generalization capability of this module by integrating it into the publicly available DepthSplat implementation [S1]. The method is designed for feed-forward novel view synthesis to improve the quality of 3D Gaussian Splatting reconstructions from sparse input views [S1].

## Sources
[S1] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
