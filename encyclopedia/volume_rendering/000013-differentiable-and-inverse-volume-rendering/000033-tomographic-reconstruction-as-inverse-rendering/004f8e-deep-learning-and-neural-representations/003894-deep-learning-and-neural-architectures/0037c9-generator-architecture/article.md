# Generator Architecture
Also called: G(r, z) Architecture

## Overview
The Generator Architecture is a deep learning method for tomographic reconstruction that maps a measured sinogram $r$ and a latent vector $z$ directly to a reconstructed image [S1, unofficial]. It is structurally analogous to an end-to-end reconstruction model, with the sole architectural difference being a modified block for integrating the latent vector $z$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sinogram $r$ (2D projection data) and a latent vector $z$ [S1, unofficial].
- Output: A reconstructed image or volume estimate [S1, unofficial].

**Data Structures:**
The generator $G(r, z)$ is implemented as a U-Net-like architecture with specific modifications for latent injection [S1, unofficial].
- **Sinogram Path:** The sinogram $r$ is processed through an Embedding Conv 2D layer, followed by a sequence of U-Net blocks [S1, unofficial].
- **Latent Path:** The latent vector $z$ is processed by a "Modified Block" and integrated into the network [S1, unofficial].
- **U-Net Blocks:** Down-sampling blocks consist of a strided convolution followed by residual blocks [S1, unofficial]. Up-sampling blocks take the previous output, double resolution via bilinear up-sampling, concatenate with a skip connection, apply channel attention, reduce channels via a 1×1 convolution, and process through residual blocks [S1, unofficial].

**Steps:**
1. **Embedding:** The input sinogram $r$ is passed through an initial Conv 2D layer to embed it into a feature space [S1, unofficial].
2. **Latent Processing:** The latent vector $z$ is transformed by the Modified Block to prepare it for network integration [S1, unofficial].
3. **Encoder (Down-sampling):** The embedded sinogram features pass through down-sampling U-Net blocks, where each block applies a strided convolution followed by residual blocks to reduce spatial resolution [S1, unofficial].
4. **Latent Injection:** The processed latent features are integrated into the network at the appropriate resolution level via the Modified Block [S1, unofficial].
5. **Decoder (Up-sampling):** The features pass through up-sampling U-Net blocks, which double resolution via bilinear up-sampling, concatenate with corresponding skip connections, apply channel attention, shrink channels via 1×1 convolution, and process through residual blocks [S1, unofficial].
6. **Output:** The final output is the reconstructed image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GeneratorArchitecture(sinogram_r, latent_z):
    # Standard operations: Conv2D, StridedConv, ResidualBlocks, BilinearUpsample, Concatenate, ChannelAttention, Conv1x1 [G]
    
    # 1. Embedding: sinogram r passes through Embedding Conv 2D
    features = Conv2D(sinogram_r)
    
    # 2. Latent processing: z processed by Modified Block
    latent_features = ModifiedBlock(latent_z)
    
    skip_connections = []
    # 3. Encoder: down-sampling U-Net blocks
    for _ in range(num_down_blocks):
        features = StridedConv(features)
        features = ResidualBlocks(features)
        skip_connections.append(features)
        
    # 4. Latent injection: integrated at appropriate resolution
    features = InjectLatent(features, latent_features)
    
    # 5. Decoder: up-sampling U-Net blocks
    for _ in range(num_up_blocks):
        features = BilinearUpsample(features)
        skip_feat = skip_connections.pop()
        features = Concatenate(features, skip_feat)
        features = ChannelAttention(features)
        features = Conv1x1(features)
        features = ResidualBlocks(features)
        
    # 6. Output: reconstructed image
    return Conv2D(features)
```

**Parameters:**
- Number of U-Net blocks: Not given in the sources. [S1, unofficial]
- Channel dimensions: Not given in the sources. [S1, unofficial]
- Latent vector size: Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
- The "Modified Block" for latent injection is referenced but not detailed in the provided text; implementation requires consulting Section 2.2 of the source [S1, unofficial].
- Precision: Standard floating-point precision is assumed for convolutional operations [G].

## Subtopics

### [GANrec](23861-ganrec.md)
A deep learning algorithm for tomographic reconstruction that uses a generative adversarial network to solve the inverse Radon transform directly. It differs from supervised methods by requiring no external training datasets and instead uses a self-training procedure based on forward projection consistency. Choose it for extremely undersampled data like missing-wedge or limited-angle tomography where traditional algorithms produce severe artefacts.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Direct inference from sinogram and latent vector; incorporates latent variability via $z$ [S1, unofficial].
- **Limitations:** Relies on the quality of the latent space and the specific U-Net design; the "Modified Block" details are not fully transparent in the source [S1, unofficial].
- **When to use:** When modeling variability in reconstructions is desired via latent injection [S1, unofficial].
- **When not to use:** Not given in the sources. [S1, unofficial]

## Background
The Generator Architecture is proposed in the context of generative tomography reconstruction [S1, unofficial]. It is structurally analogous to end-to-end reconstruction models but introduces a latent vector $z$ to handle variability [S1, unofficial]. The architecture is based on U-Net structures with residual blocks and channel attention [S1, unofficial].

## Sources
[S1] Generative Tomography Reconstruction, https://core.ac.uk/works/91148923, fetched 2026-10-31 (unofficial)
