# Flash3D

Also called: Flash3D
## Overview
Flash3D is a feed-forward network (FFN) method for monocular reconstruction that generates 3D Gaussian Splatting (3DGS) scenes by estimating depth from a single view [S1][S2, unofficial]. It addresses the challenge of rapid scene generation by bypassing iterative optimization, instead directly predicting 3D Gaussian parameters supervised by photometric losses [S1][S2, unofficial]. It differs from its siblings, such as [GS-LRM](1483-gs-lrm.md) and [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md), which typically utilize transformer architectures to process multiple input views or tokens, by relying on a simpler FFN architecture focused on single-view depth estimation [S1][S2, unofficial].
## How it works
**Inputs and Outputs:**
*   Input: A single monocular image $I$ [S1][S2, unofficial].
*   Output: A set of 3D Gaussian parameters defining the scene [S1][S2, unofficial].

**Data Structures:**
The method outputs a collection of 3D Gaussians [S1][S2, unofficial]. The specific internal data structure layout (e.g., SoA vs AoS) is not given in the sources [S1][S2, unofficial].

**Steps:**
1.  **Depth Estimation:** The FFN estimates a dense depth map $D$ from the input image $I$ [S1][S2, unofficial]. This step leverages monocular depth estimation techniques [S3].
2.  **Gaussian Parameter Prediction:** The network directly predicts the 3D Gaussian parameters [S1][S2, unofficial].
3.  **Supervision:** The predicted scene is rendered, and the loss is computed using metrics such as LPIPS, SSIM, or similar photometric losses [S1][S2, unofficial].

**Formulas:**
The monocular depth estimation component can be represented as:
$$ D_{mono} = \varphi_d(\varphi_e(I)) $$
where $\varphi_e$ is the encoder, $\varphi_d$ is the decoder, and $I$ is the input image [S3].

**Parameters:**
*   Loss functions: LPIPS, SSIM [S1][S2, unofficial].
*   Typical values for network architecture or hyperparameters are not given in the sources [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Scale Ambiguity:** If using self-supervised or zero-shot pre-trained monocular depth estimation models, additional scale and drift estimation must be handled during training [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def flash3d_forward(image: Tensor) -> List[Gaussian]:
    """
    Generates 3DGS scene from a single image using a feed-forward network.
    """
    # Step 1: Estimate depth from single view [S1][S2, unofficial]
    # Sources indicate an FFN estimates dense depth D from image I [S1][S2, unofficial].
    # Related implementations use an encoder-decoder network: D_mono = phi_d(phi_e(I)) [S3].
    # [Comment: Sources do not specify the exact FFN architecture for Flash3D's depth estimation.]
    depth_map = image  # In practice, pass through the trained encoder-decoder network

    # Step 2: Predict 3D Gaussian parameters directly [S1][S2, unofficial]
    # The FFN maps the image (and optionally depth) to Gaussian parameters.
    # [Comment: Sources do not specify the exact FFN architecture for Gaussian prediction.]
    gaussians = image  # In practice, pass through the trained Gaussian prediction network

    return gaussians
```
## Subtopics

### Monocular Depth Estimation (BTS)
An encoder-decoder network that infers dense depth from a single image, supervised to have correct scale [S3]. It is used as a representative monocular depth estimation method in related contexts [S3]. The process is defined as $D_{mono} = \varphi_d(\varphi_e(I))$ [S3]. A key pitfall is that self-supervised or zero-shot pre-trained models require additional scale and drift estimation during training [S3].

## Operating characteristics
*   **Time Complexity:** Fast inference as it is a feed-forward network, avoiding iterative optimization [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:** Enables rapid monocular reconstruction of 3DGS scenes [S1][S2, unofficial].
*   **Limitations:** Relies on single-view depth estimation [S1][S2, unofficial].

## Background
Flash3D was proposed to address the challenge of training feed-forward networks (FFNs) to directly predict 3D Gaussian parameters [S1][S2, unofficial]. It is cited in the context of methods that use FFNs for monocular reconstruction, generating 3DGS scenes by estimating depth from a single view [S1][S2, unofficial]. It is distinct from methods like PixelSplat [S1][S2, unofficial] and MVSplat [S1][S2, unofficial] which use transformers and multi-view features, and from GS-LRM [S1][S2, unofficial] which tokenizes multiple images.
## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
