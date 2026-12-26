# LightGaussian


## Overview
LightGaussian is a compression method for 3D Gaussian Splatting that reduces model size and accelerates rendering by combining importance-based pruning with Spherical Harmonic (SH) distillation and vector quantization [S1, unofficial][S4, unofficial]. It achieves up to 15× size reduction and over 200 FPS rendering with minimal quality loss [S1, unofficial][S4, unofficial].

## How it works
LightGaussian operates in two main phases: importance-based pruning to reduce the number of Gaussians, and attribute compression combining SH distillation, vector quantization, and octree-based lossless compression for positions [S1, unofficial][S2][S4, unofficial].

### Inputs and Outputs
- **Input**: A trained 3DGS scene consisting of $N$ Gaussians, each defined by position $\mathbf{p}$, covariance (scale/rotation), opacity $\alpha$, and SH coefficients $\mathbf{c}_{l,m}$ for $L$ bands [G].
- **Output**: A compressed set of $N'$ Gaussians ($N' \ll N$) with reduced SH bands, quantized attributes, and G-PCC compressed positions [S1, unofficial][S2].

### Data Structures
The compressed Gaussian retains the standard 3DGS structure but with reduced dimensionality:
- **Position**: Compressed using octree-based lossless compression (G-PCC) [S2].
- **Opacity**: Quantized to 8 bits [S4, unofficial].
- **Scale/Rotation**: Quantized to 8–16 bits [S4, unofficial].
- **SH Coefficients**: Reduced to lower bands (e.g., DC only or DC+1st order) and vector quantized [S1, unofficial][S4, unofficial].

### Steps
1. **Importance Scoring**: Calculate a global significance score for each Gaussian based on its contribution to training views, typically using the average alpha-weighted contribution to intersected pixels [S3][S4, unofficial].
2. **Pruning**: Rank Gaussians by their importance score and remove the bottom $k\%$ (typically 30–80%) to reduce redundancy [S4, unofficial].
3. **SH Distillation**: For the remaining Gaussians, distill high-frequency SH coefficients into lower bands by training a lower-order SH representation to approximate the original coefficients [S1, unofficial][S4, unofficial].
4. **Vector Quantization**: Apply vector quantization to the remaining SH coefficients and scale parameters to further reduce storage size [S4, unofficial].
5. **Position Compression**: Apply octree-based lossless compression (G-PCC) to the position attributes of the pruned Gaussians [S2].

### Formulas
Not given in the sources. The importance score is computed as the average alpha-weighted contribution per intersected pixel [S4, unofficial].

### Parameters
- **Pruning Ratio**: Typically 30–80% of Gaussians are pruned [S4, unofficial].
- **SH Bands**: Reduced from 4 bands (standard 3DGS) to 1–2 bands [S1, unofficial][S4, unofficial].
- **Quantization Bits**: 8–16 bits for attributes, 8 bits for opacity [S4, unofficial].

### Edge Cases and Pitfalls
- **Over-pruning**: Aggressive pruning (>80%) can lead to visible artifacts and significant quality loss [S4, unofficial].
- **Position Sensitivity**: Position compression must be lossless or near-lossless to avoid rasterization artifacts, as positions are critical for splatting accuracy [S2].

### Pseudocode
Not given in the sources.

## Operating characteristics
- **Time Complexity**: Rendering is accelerated due to fewer Gaussians and lower SH evaluation cost [S1, unofficial][S4, unofficial].
- **Memory Complexity**: Significant reduction in memory footprint (up to 15× smaller) [S4, unofficial].
- **Performance**: Achieves over 200 FPS on consumer-grade GPUs [S1, unofficial]. On the MipNeRF360 dataset, LightGaussian achieves SSIM 0.857, PSNR 28.45, LPIPS 0.210, and a size of 42.48 MB [S2].
- **Strengths**: High compression ratio, fast rendering, minimal quality loss [S1, unofficial][S4, unofficial].
- **Limitations**: Requires careful tuning of pruning ratio and SH bands to avoid quality degradation [S4, unofficial].

## Background
LightGaussian was introduced at NeurIPS 2023 [S1, unofficial][S4, unofficial]. It addresses the large model sizes and high computational costs of standard 3DGS, enabling efficient deployment on resource-constrained devices for mobile, web, and streaming applications [S1, unofficial][S4, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S4] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
