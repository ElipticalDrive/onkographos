# Transformer-based Tomographic Reconstruction

Also called: SSTrans-3D, Slice-by-slice transformer network

## Overview
Transformer-based Tomographic Reconstruction is a deep learning technique that reconstructs 3D Single-Photon Emission Computed Tomography (SPECT) images using transformer architectures to mitigate artefacts caused by incomplete projection data [S1][S2, unofficial]. It employs a slice-by-slice processing strategy, contrasting with methods like Deep Iterative Optimization-based Residual-learning (DIOR), which combines deep learning with iterative optimization to handle limited-angle CT [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Incomplete 2D projection data (sinograms) corresponding to different acquisition angles [S1][S2, unofficial].
- Output: A reconstructed 3D volumetric image [S1][S2, unofficial].

**Data Structures:**
- The architecture processes the volume slice-by-slice using a transformer network [S1][S2, unofficial].
- Specific tensor layouts, tokenization schemes, or bit-packing details for the attention mechanism are not given in the sources [S1][S2, unofficial].

**Steps:**
1. **Projection Input:** The incomplete projection data is fed into the network [S1][S2, unofficial].
2. **Slice-by-Slice Processing:** The transformer network processes the encoded projections to generate individual 2D slices of the 3D volume [S1][S2, unofficial]. The sources do not specify whether slices are processed sequentially or in parallel [G].
3. **Attention Mechanism:** Self-attention is applied within each slice to model spatial relationships and reduce artefacts caused by incomplete data [S1][S2, unofficial]. The exact attention formula, number of heads, or layer count are not given in the sources [S1][S2, unofficial].
4. **Volume Assembly:** The reconstructed 2D slices are stacked to form the final 3D volume [S1][S2, unofficial].

**Formulas:** Not given in the sources.

**Parameters:** Typical values for the number of transformer layers, attention heads, or hidden dimensions are not given in the sources [S1][S2, unofficial].

**Edge Cases and Pitfalls:** Incomplete projection data causes considerable artefacts, which the method aims to reduce [S1][S2, unofficial]. The method is designed for SPECT imaging; generalization to other modalities is not discussed in the sources [S1][S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The sources do not provide quantitative metrics or direct performance comparisons against other methods [S1][S2, unofficial].
- **Strengths:** The method uses vision transformers to remove restrictions of CNNs in image reconstruction, addressing the inability of CNNs to understand the whole image when their receptive field is smaller than the image size [S1][S2, unofficial].
- **Limitations:** The sources do not detail computational trade-offs or data requirements compared to CNN-based approaches.
- **When to use:** Suitable for 3D SPECT reconstruction where incomplete projection data causes artefacts [S1][S2, unofficial].
- **When not to use:** Not discussed in the sources.

## Background
The method was introduced to address limitations of CNNs in image reconstruction, specifically the inability of CNNs to understand the whole image when their receptive field is smaller than the image size [S1][S2, unofficial]. It builds on [Transformer-based Architectures](13148-transformer-based-architectures.md) for core mechanisms and applies vision transformers to medical imaging to remove these CNN restrictions [S1][S2, unofficial]. The technique is part of a broader trend of using deep learning and transformer architectures for tomographic reconstruction [S1][S2, unofficial].

## Sources
[S1] A Novel Implicit Neural Representation for Volume Data, https://doi.org/10.3390/app13053242, fetched 2026-10-26
[S2] Bournemouth University Research Online [BURO] - A Novel Implicit Neural Representation for Volume Data., https://eprints.bournemouth.ac.uk/38355/, fetched 2026-10-29 (unofficial)
