# Generator Architecture
Also called: G(r, z) Architecture
## Overview
The Generator Architecture is a deep learning network $G(r, z)$ that maps a sinogram $r$ and a latent vector $z$ to a reconstructed volume [S1, unofficial]. It structurally mirrors an encoder-decoder U-Net with a dedicated pathway for latent injection, distinguishing it from standard end-to-end reconstruction models that lack explicit latent conditioning [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   Input: Sinogram $r$ (projection data) and a latent vector $z$ [S1, unofficial].
*   Output: Reconstructed image/volume [S1, unofficial].

**Data Structures:**
The network is structured as a U-Net with specific modifications for latent injection [S1, unofficial].
*   **Embedding Conv 2D:** Initial convolutional layer processing the sinogram $r$ [S1, unofficial].
*   **U-Net Blocks:** Standard encoder-decoder blocks [G]. Down-sampling uses strided convolutions followed by residual blocks [S1, unofficial]. Up-sampling uses bilinear interpolation to double resolution, concatenating with skip connections from the corresponding down-sampling level [S1, unofficial].
*   **Channel Attention:** Applied after concatenation in up-sampling blocks to weight channels before a $1 \times 1$ convolution reduces channel count [S1, unofficial].
*   **Modified Block:** A specific module designed to integrate the latent vector $z$ into the feature stream [S1, unofficial].

**Steps:**
1.  Process sinogram $r$ through an Embedding Conv 2D layer [S1, unofficial].
2.  Pass the embedded features through a series of U-Net down-sampling blocks to extract hierarchical features [S1, unofficial].
3.  Process the latent vector $z$ through a "Modified Block" [S1, unofficial]. *Note: The specific internal operations of the Modified Block are described in Section 2.2 of the source [S1, unofficial], but details are not provided in the available text.*
4.  Integrate the output of the Modified Block into the U-Net architecture, typically at the bottleneck or decoder stage [S1, unofficial].
5.  Pass features through U-Net up-sampling blocks, which perform bilinear up-sampling, concatenate with skip connections, apply channel attention, and process through residual blocks [S1, unofficial].
6.  Output the final reconstructed image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GeneratorArchitecture(sinogram_r, latent_vector_z):
    # Step 1: Embed sinogram
    features = Conv2d(sinogram_r, kernel_size=3, stride=1, padding=1)

    # Step 2: Down-sampling (Encoder)
    skip_connections = []
    for _ in range(num_down_blocks):
        features = Conv2d(features, kernel_size=3, stride=2, padding=1)
        features = ResidualBlock(features)
        skip_connections.append(features)

    # Step 3: Latent Injection
    # Modified Block projects z to match feature dimensions [S1, unofficial]
    latent_proj = Linear(latent_vector_z, out_features=features.shape[1])
    latent_features = latent_proj.view(features.shape)

    # Step 4: Integration
    features = features + latent_features

    # Step 5: Up-sampling (Decoder)
    for i in range(num_up_blocks):
        features = BilinearUpsample(features, scale=2)
        skip_conn = skip_connections[num_up_blocks - 1 - i]
        features = Concatenate([features, skip_conn], dim=1)
        features = ChannelAttention(features)
        features = Conv2d(features, kernel_size=1, stride=1)
        features = ResidualBlock(features)

    return features
```

**Parameters:**
*   Latent vector dimension: Not given in the sources [S1, unofficial].
*   Number of U-Net blocks: Not given in the sources [S1, unofficial].
*   Channel attention weights: Not given in the sources [S1, unofficial].

**Edge Cases:**
*   The "Modified Block" implementation is critical but not detailed in the provided text [S1, unofficial].
*   The exact mechanism of integrating $z$ (addition vs. concatenation) is not specified [S1, unofficial].

## Subtopics

### [GANrec](23861-ganrec.md)
A specific implementation using a Generative Adversarial Network for self-training reconstruction from undersampled data.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Validated in the associated GANrec framework on synthetic data and a real X-ray ptychographic tomography (PXCT) dataset of a macroporous zeolite particle [S1, unofficial]. Shows significant improvement in reconstruction accuracy for undersampled data [S1, unofficial].
*   **Strengths:** Self-training capability via physics consistency; handles undersampled/limited-angle data [S1, unofficial].
*   **Limitations:** Relies on the unspecified "Modified Block" and integration strategy [S1, unofficial].
## Background
Originated in the context of generative tomography reconstruction, specifically associated with the GANrec method [S1, unofficial].
## Sources
[S1] Generative Tomography Reconstruction, https://core.ac.uk/works/91148923, fetched 2026-10-31 (unofficial)
