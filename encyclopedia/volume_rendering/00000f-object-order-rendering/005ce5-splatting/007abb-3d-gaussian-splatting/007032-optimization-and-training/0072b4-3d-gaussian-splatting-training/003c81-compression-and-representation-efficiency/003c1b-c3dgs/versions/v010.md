# C3DGS

Also called: Compact 3D Gaussian Splatting

## Overview
C3DGS is a compression method for 3D Gaussian Splatting that reduces storage by applying residual vector quantization (R-VQ) to geometric attributes [S1][S2, unofficial]. It specifically targets scaling and rotation for quantization while leaving other attributes unquantized [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Trained 3D Gaussian scene parameters (position $\mathbf{p}_i$, rotation $\mathbf{q}_i$, scale $\mathbf{s}_i$, opacity $\alpha_i$, spherical harmonic coefficients $\mathbf{c}_{i, lm}$) [G].
- Output: Quantized geometric attributes stored as codebook indices, alongside unquantized attributes [G].

**Data Structures:**
Not given in the sources. [G]

**Method Steps:**
1. **Attribute Selection:** Identify geometric attributes for quantization. C3DGS specifically targets scaling $\mathbf{s}_i$ and rotation $\mathbf{q}_i$ [S1][S2, unofficial].
2. **Residual Vector Quantization (R-VQ):** Apply R-VQ to map the selected multi-dimensional geometric attributes to a finite set of representative vectors [S1][S2, unofficial]. Standard R-VQ encoding and decoding procedures are assumed [G].
3. **Storage:** Store the codebooks and the quantized indices for each Gaussian [S1][S2, unofficial].

**Formulas:** Not given in the sources. [G]

**Parameters:** Not given in the sources. [G]

**Edge Cases and Pitfalls:** Not given in the sources. [G]

## Subtopics

### [Mini-Splatting](7850-mini-splatting.md)
Samples Gaussians instead of pruning to avoid artifacts. Choose when preserving scene density is critical.

### [CompGS](18575-compgs.md)
Uses alternative compression strategies; specific details not elaborated here. Choose when standard quantization is insufficient.

## Operating characteristics
On the MipNeRF360 dataset, C3DGS achieves a scene size of 48.8 MB, with SSIM 0.798, PSNR 27.08, and LPIPS 0.247 [S1]. This reduces the original 3DGS baseline size of 750 MB [S1].

## Background
C3DGS was introduced to reduce computational resources and storage for 3D Gaussian Splatting [S1]. It adapts vector quantization, a traditional signal processing compression method, to cluster multi-dimensional Gaussian attributes into finite representations [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian Splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian Splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
