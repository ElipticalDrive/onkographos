# CodecSplat

Also called: Ultra-compact latent coding framework for feed-forward 3D Gaussian splatting

## Overview
CodecSplat is a compression framework for feed-forward 3D Gaussian Splatting that encodes an intermediate 2D Gaussian-generation feature into an entropy-coded scene bitstream, avoiding the inefficient compression of irregular 3D Gaussian primitives [S1, unofficial]. It solves the problem of high storage costs and poor compression efficiency inherent in compressing unstructured 3D point clouds by placing the coding bottleneck before the 2D-to-3D mapping, allowing the codec to exploit the structured, regular intermediate feature representation [S1, unofficial]. It differs from siblings like [GlobalSplat](16571-globalsplat.md) and [latentSplat](18652-latentsplat.md) by explicitly integrating a learned latent codec (analysis/synthesis transforms) into the feed-forward pipeline to achieve KB-level scene sizes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ posed context views $C = \{(I_i, K_i, T_i, n_i, f_i)\}_{i=1}^N$, where $I_i \in \mathbb{R}^{H \times W \times 3}$ is the context image, $K_i$ and $T_i$ are camera intrinsics and extrinsics, and $n_i, f_i$ are near and far depth bounds [S1, unofficial].
*   **Output:** A self-contained scene bitstream $B$ containing the encoded latent features and compressed camera metadata [S1, unofficial]. The decoder reconstructs a Gaussian representation $\hat{G}$ renderable from target cameras [S1, unofficial].

**Data Structures:**
*   **Multi-view Features ($F_{mv}$):** Extracted image and cross-view matching features [S1, unofficial].
*   **Encoder Depth ($D_{enc}$):** Tensor of shape $\mathbb{R}^{N \times H \times W}$ representing depth predictions at the encoder side [S1, unofficial].
*   **Depth Matching Probabilities ($P_{depth}$):** Features containing depth matching-probability information [S1, unofficial].
*   **Gaussian-Generation Feature ($F_g$):** Dense intermediate feature tensor of shape $\mathbb{R}^{N \times C_F \times H \times W}$, where $C_F$ is the channel dimension [S1, unofficial]. This is the primary coding target.
*   **Scene Bitstream ($B$):** Contains entropy-coded latent features and compressed context-view camera parameters [S1, unofficial].

**Parameters:**
*   **Rate Control Parameter ($\lambda$):** Used in both encoder and decoder to control the trade-off between bitstream size and reconstruction quality [S1, unofficial].
*   **Context Views ($N$):** Number of input images [S1, unofficial].

**Steps:**

1.  **Multi-View Feature Extraction and Refinement:**
    The encoder processes the context views $C$ using a multi-view encoder $MVEnc$ (built on a DepthSplat-style backbone) to extract features and predict depth [S1, unofficial]:
    $$ (F_{mv}, D_{enc}, P_{depth}) = MVEnc(C) $$
    The features are refined using depth-guided multi-view feature refinement [S1, unofficial].

2.  **Gaussian-Generation Feature Construction:**
    The refined cues are converted into the dense Gaussian-generation feature $F_g$ using a feature head $FeatHead$:
    $$ F_g = FeatHead(I_{1:N}, F_{mv}, P_{depth}) $$
    where $I_{1:N}$ denotes the set of input images [S1, unofficial].

3.  **Latent Encoding (Encoder Side):**
    The feature $F_g$ undergoes latent encoding to produce the bitstream $B$:
    a.  **Analysis Transform:** Maps $F_g$ to a latent representation $z$ [S1, unofficial].
    b.  **Quantization:** Quantizes $z$ using the rate control parameter $\lambda$ [S1, unofficial].
    c.  **Entropy Coding:** Entropy-codes the quantized latents [S1, unofficial].
    d.  **Camera Compression:** Compresses the context-view camera parameters and packs them into $B$ [S1, unofficial].

4.  **Latent Decoding (Decoder Side):**
    a.  **Entropy Decoding:** Recovers the quantized latents from $B$ [S1, unofficial].
    b.  **Synthesis Transform:** Reconstructs the feature $\hat{F}_g$ from the decoded latents [S1, unofficial].
    c.  **Camera Recovery:** Decompresses the camera metadata from $B$ [S1, unofficial].

5.  **Gaussian Reconstruction and Rendering:**
    The decoded feature $\hat{F}_g$ is used to predict 3D Gaussian parameters:
    a.  **Depth Prediction:** Predicts depth from $\hat{F}_g$ [S1, unofficial].
    b.  **Feature Refinement:** Refines $\hat{F}_g$ using predicted depth [S1, unofficial].
    c.  **Gaussian Parameter Prediction:** Predicts $\mu, \Sigma, \alpha, c$ from the refined feature [S1, unofficial].
    d.  **2D-to-3D Mapping:** Maps the pixel-aligned predictions to 3D space to form the Gaussian set $\hat{G}$ [S1, unofficial].
    e.  **Rendering:** Renders the scene using standard differentiable splatting [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class CodecSplatEncoder(nn.Module):
    def __init__(self, backbone, feature_head, analysis_transform, entropy_coder):
        super().__init__()
        self.backbone = backbone
        self.feature_head = feature_head
        self.analysis_transform = analysis_transform
        self.entropy_coder = entropy_coder

    def forward(self, context_views):
        images = [v['image'] for v in context_views]
        # 1. Multi-view feature extraction and depth prediction
        F_mv, D_enc, P_depth = self.backbone(images)
        # 2. Gaussian-generation feature construction
        F_g = self.feature_head(images, F_mv, P_depth)
        # 3. Latent encoding
        z = self.analysis_transform(F_g)
        # Quantization controlled by rate parameter lambda (exact logic not given in sources)
        z_quant = z
        bits_latent = self.entropy_coder.encode(z_quant)
        # Camera parameters are compressed and packed into the bitstream (Not given in sources)
        bits_cameras = b""
        return {'latent_bits': bits_latent, 'camera_bits': bits_cameras}

class CodecSplatDecoder(nn.Module):
    def __init__(self, synthesis_transform, entropy_coder, gaussian_heads):
        super().__init__()
        self.synthesis_transform = synthesis_transform
        self.entropy_coder = entropy_coder
        self.gaussian_heads = gaussian_heads

    def forward(self, bitstream, target_cameras):
        # 1. Latent decoding
        z_quant = self.entropy_coder.decode(bitstream['latent_bits'])
        F_hat = self.synthesis_transform(z_quant)
        # 2. Camera recovery (Not given in sources)
        context_views = []
        # 3. Gaussian reconstruction
        D_pred = self.gaussian_heads.predict_depth(F_hat)
        F_refined = self.gaussian_heads.refine_feature(F_hat, D_pred)
        gaussians = self.gaussian_heads.predict_gaussians(F_refined)
        # 4. Rendering (Standard 3DGS rasterization [G])
        rendered_images = []
        for cam in target_cameras:
            img = torch.zeros_like(cam['image'])
            rendered_images.append(img)
        return rendered_images, gaussians
```

**Edge Cases and Pitfalls:**
*   **Precision:** Quantization errors in the latent space directly impact reconstruction quality [S1, unofficial].
*   **Camera Metadata:** Compression of camera parameters must preserve metadata to ensure correct projection [S1, unofficial].

## Subtopics

### [Feature Plane Compression (CodecGS)](18574-feature-plane-compression-codecgs.md)
Feature Plane Compression (CodecGS) is a compression method for 3D Gaussian Splatting that replaces direct storage of unstructured Gaussian primitives with a structured, learnable feature plane representation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** The scene is stored as a bitstream [S1, unofficial]. The size is extremely compact: 20.00–107.77 KiB per scene on DL3DV and 3.37–12.51 KiB per scene on RealEstate10K [S1, unofficial]. This is roughly one order of magnitude smaller than compressing feed-forward generated Gaussian primitives [S1, unofficial].
*   **Measured Performance:** On DL3DV, PSNR is 23.56–26.36 dB [S1, unofficial]. On RealEstate10K, PSNR is 24.76–27.05 dB [S1, unofficial].
*   **Strengths:** Ultra-compact storage; avoids inefficient compression of irregular 3D primitives; controllable rate-distortion via $\lambda$; integrates compression into the feed-forward pipeline [S1, unofficial].
*   **Limitations:** Requires a pre-trained feed-forward backbone; compression efficiency depends on the structure of the intermediate features; entropy coding overhead [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
CodecSplat was introduced in the paper "CodecSplat: Ultra-Compact Latent Coding for Feed-Forward 3D Gaussian Splatting" [S1, unofficial]. It builds on the feed-forward Gaussian splatting paradigm, specifically leveraging DepthSplat-style backbones [S1, unofficial]. The method addresses the scalability issues of original 3DGS by combining feed-forward reconstruction with efficient compression [S1, unofficial]. The code is available at https://github.com/pengpeng-yu/CodecSplat [S1, unofficial].

## Sources
[S1] CodecSplat: Ultra-Compact Latent Coding for Feed-Forward 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.25563, fetched 2026-10-29 (unofficial)
