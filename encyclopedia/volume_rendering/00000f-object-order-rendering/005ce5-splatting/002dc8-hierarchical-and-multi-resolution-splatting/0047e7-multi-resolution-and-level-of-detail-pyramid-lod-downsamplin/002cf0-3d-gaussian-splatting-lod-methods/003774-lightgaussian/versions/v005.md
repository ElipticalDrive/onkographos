# LightGaussian
## Overview
LightGaussian is a compression method for 3D Gaussian Splatting that reduces model size and accelerates rendering by combining importance-based pruning with Spherical Harmonic (SH) factorization and vector quantization [S1, unofficial][S4, unofficial]. It achieves up to 15× size reduction with less than 0.5 dB quality drop, and over 200 FPS rendering on consumer-grade GPUs [S1, unofficial][S4, unofficial].
## How it works
LightGaussian operates in two main phases: importance-based pruning to reduce the number of Gaussians, and attribute compression combining SH factorization, vector quantization, and octree-based lossless compression for positions [S1, unofficial][S2][S4, unofficial].
### Inputs and Outputs
- **Input**: A trained 3DGS scene consisting of $N$ Gaussians, each defined by position $\mathbf{p}$, covariance (scale/rotation), opacity $\alpha$, and SH coefficients $\mathbf{c}_{l,m}$ for $L$ bands [G].
- **Output**: A compressed set of $N'$ Gaussians ($N' \ll N$) with reduced SH bands and G-PCC compressed positions [S1, unofficial][S2].
### Data Structures
The compressed Gaussian retains the standard 3DGS structure but with reduced dimensionality:
- **Position**: Compressed using octree-based lossless compression (G-PCC) [S2].
- **SH Coefficients**: Reduced to lower bands and vector quantized [S1, unofficial][S4, unofficial].
- **Opacity, Scale, Rotation**: Standard 3DGS layout; specific quantization bit-depths for these attributes are not given in the sources [S1, unofficial][S2].
### Steps
1. **Importance Scoring**: Assign each Gaussian a global significance score by evaluating its impact on intersected pixels across training views [S3].
2. **Pruning**: Rank Gaussians by their importance score and remove the bottom 30–80% to reduce redundancy [S4, unofficial].
3. **SH Factorization**: Compress remaining Gaussians by factorizing SH parameters and distilling high-frequency coefficients into lower bands [S1, unofficial][S4, unofficial].
4. **Vector Quantization**: Apply vector quantization to the compressed SH coefficients [S4, unofficial].
5. **Position Compression**: Apply octree-based lossless compression (G-PCC) to the position attributes of the pruned Gaussians [S2].
### Formulas
Not given in the sources. The importance score is computed as the average alpha-weighted contribution per intersected pixel [S4, unofficial].
### Parameters
- **Pruning Ratio**: 30–80% of Gaussians are pruned [S4, unofficial].
- **SH Bands**: Reduced to lower bands (e.g., DC or DC+1st order) [S4, unofficial].
- **Target Quality Drop**: Less than 0.5 dB [S4, unofficial].
### Edge Cases and Pitfalls
- **Position Sensitivity**: Position compression must be lossless or near-lossless to avoid rasterization artifacts, as positions are critical for splatting accuracy [S2].
- **Pruning Tuning**: The pruning ratio must be carefully balanced to maintain scene accuracy while maximizing compression [S4, unofficial].
### Pseudocode
Not given in the sources.
## Operating characteristics
- **Time Complexity**: Rendering is accelerated due to fewer Gaussians and lower SH evaluation cost [S1, unofficial][S4, unofficial].
- **Memory Complexity**: Significant reduction in memory footprint, up to 15× smaller [S4, unofficial].
- **Performance**: Achieves over 200 FPS on consumer-grade GPUs [S1, unofficial]. On the MipNeRF360 dataset, LightGaussian achieves SSIM 0.857, PSNR 28.45, LPIPS 0.210, and a size of 42.48 MB [S2].
- **Strengths**: High compression ratio, fast rendering, and minimal quality loss [S1, unofficial][S4, unofficial].
- **Limitations**: Requires careful tuning of the pruning ratio and SH bands to avoid quality degradation [S4, unofficial].
## Background
LightGaussian was introduced at NeurIPS 2023 [S1, unofficial][S4, unofficial]. It addresses the large model sizes and high computational costs of standard 3DGS, enabling efficient deployment on resource-constrained devices for mobile, web, and streaming applications [S4, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S4] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
