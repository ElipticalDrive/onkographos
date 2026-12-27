# NoPoSplat
## Overview
NoPoSplat is a 3D Gaussian Splatting method that eliminates the requirement for known camera poses by anchoring a canonical coordinate system to a single input view [S1][S2, unofficial]. It introduces intrinsics token embeddings to resolve scale ambiguity, achieving superior novel view synthesis quality, particularly in scenarios with minimal view overlap [S1][S2, unofficial].
## How it works
**Inputs:** Single or multiple input images without known camera poses [S1][S2, unofficial].
**Outputs:** A set of 3D Gaussians defined in a canonical coordinate system [S1][S2, unofficial].
**Data Structures:** The method utilizes a token-based architecture adapted from GS-LRM for unposed inputs [S1][S2, unofficial]. It introduces intrinsics token embeddings to resolve scale ambiguity [S1][S2, unofficial]. A canonical coordinate system is anchored to a single input view [S1][S2, unofficial].
**Steps:**
1. Input images are processed to extract features. Not given in the sources.
2. Tokens for image features and intrinsics embeddings are generated. Not given in the sources.
3. The intrinsics token is concatenated with image features to resolve scale ambiguity [S1][S2, unofficial].
4. Concatenated tokens are passed through a transformer block [S1][S2, unofficial].
5. Transformer output tokens are decoded into Gaussian parameters [S1][S2, unofficial].
6. Novel views are rendered by splatting the Gaussians. Not given in the sources.
**Formulas:** Not given in the sources.
**Parameters:** Number of input views: Typically 1 or a few (sparse) [S1][S2, unofficial]. Transformer depth/width: Not given in the sources.
**Edge Cases and Pitfalls:** Scale ambiguity is resolved by the intrinsics token; without it, reconstruction suffers from scale drift [S1][S2, unofficial]. The method achieves superior novel view synthesis quality, especially in scenarios with minimal view overlap [S1][S2, unofficial].
## Subtopics

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Eliminates the need for known camera poses; robust to minimal view overlap; superior novel view synthesis quality in sparse settings [S1][S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.
## Background
NoPoSplat was introduced to address critical limitations in existing 3D Gaussian Splatting reconstruction methods that require known camera poses [S1][S2, unofficial]. It builds on the tokenization approach of GS-LRM but adapts it for unposed inputs [S1][S2, unofficial]. The method is cited in recent surveys on 3D Gaussian Splatting [S1][S2, unofficial].
## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
