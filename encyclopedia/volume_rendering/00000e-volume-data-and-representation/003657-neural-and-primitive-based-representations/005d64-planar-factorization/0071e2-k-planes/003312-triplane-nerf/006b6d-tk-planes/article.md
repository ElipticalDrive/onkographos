# TK-Planes

Also called: Tiered K-Planes

## Overview
TK-Planes is a neural rendering architecture for dynamic scenes that extends K-Planes by storing tiered abstract feature vectors in explicit grids rather than direct RGB or density values [S1]. It solves the fidelity issue of high-interest dynamic objects (e.g., people) across varying poses and time-slices by decoupling volumetric feature accumulation from image synthesis [S1]. Unlike its siblings which typically output RGB directly or use complex proposal sampling, TK-Planes outputs low-resolution feature maps that are decoded into final RGB images via a multi-stage convolutional neural network, allowing for significant reductions in ray casting and sampling requirements while improving training and inference speed [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of camera poses (estimated via pix-sfm) [S1].
*   Input images (e.g., from UAV datasets like Okutama-Action or UG2) [S1].
*   Hyperparameters: Feature vector dimension $D$, number of tiers $n$ (typically 1 or 2) [S1].

**Outputs:**
*   Final rendered RGB images [S1].
*   Intermediate feature maps at each tier scale [S1].

### Data Structures

**1. Tiered Feature Grids**
The representation consists of $n$ tiers of feature grids [S1]. Each tier contains 9 grids total: 3 static spatial grids, 3 dynamic spatial grids, and 3 dynamic spatio-temporal grids [S1]. Each grid stores feature vectors of dimension $D$ [S1]. The grids are initialized similarly to Extended K-Planes [S1].

**2. Image Decoder**
A multi-stage convolutional neural network [S1]. Each stage (except the final one) consists of a skip connection (`up1x1`), a processed input upsampling layer (`up5x5`), and a processing block with two convolutional layers [S1]. The `up1x1` layer performs bilinear upsampling (doubling spatial dimensions) followed by a $1 \times 1$ convolution (halving channel dimensions) [S1]. The `up5x5` layer performs bilinear upsampling (doubling spatial dimensions) followed by a $5 \times 5$ convolution (reducing channel dimensions to half of the original input channel dimension) [S1]. The final stage consists of $x$ $3 \times 3$ convolutional layers, followed by a final convolutional layer reducing channels to 3, and a Sigmoid activation [S1].

### Numbered Steps

1.  **Grid Initialization**: Initialize $n$ tiers of feature grids. Each tier has 9 grids: $C_s$ (3 static spatial), $C_d$ (3 dynamic spatial), and $C_{dt}$ (3 dynamic spatio-temporal). Each grid contains learnable feature vectors of dimension $D$ [S1].
2.  **Ray Casting**: For each pixel in the target image, cast a ray through the scene. Use uniform sampling (not proposal sampling) to select sample points $q$ along the ray [S1].
3.  **Feature Query**: For each sample point $q$:
    *   Compute static feature vector $f_s(q)$ by projecting $q$ onto the 3 static spatial planes in $C_s$ and taking the Hadamard product of the retrieved features [S1].
    *   Compute dynamic feature vector $f_d(q)$ by projecting $q$ onto the 3 dynamic spatial and 3 dynamic spatio-temporal planes in $C_d$ and taking the Hadamard product [S1].
    *   Concatenate $f_s(q)$ and $f_d(q)$ along the batch dimension to form $f(q) = f_s(q) \oplus f_d(q)$ [S1].
4.  **MLP Processing**: Pass $f(q)$ through MLP networks to output a density value $\sigma$ and a refined feature vector $f_{out}(q)$ [S1].
5.  **Volumetric Rendering**: Accumulate the feature vectors along the ray using standard volumetric rendering to produce a final feature map $F_{tier}$ for the current tier scale $d_s$ [S1]. The feature map dimensions are significantly smaller than the final image (e.g., $45 \times 80$ for a $720 \times 1280$ image, a reduction factor of 256) [S1].
6.  **Decoder Processing**:
    *   Input the feature map $F_{tier}$ into the corresponding stage of the Image Decoder [S1].
    *   Process static and dynamic feature maps independently through the same decoder layers to maintain robustness and avoid complexity [S1].
    *   If multiple tiers are used, feed the feature map from the current tier into the appropriate stage of the decoder, while passing the output from the previous stage as the other input [S1].
7.  **Final Synthesis**: In the final decoder stage, concatenate the processed static and dynamic feature maps along the channel dimension [S1]. Pass through $x$ $3 \times 3$ convolutions, a final $3 \times 3$ convolution to 3 channels, and a Sigmoid activation to produce the final RGB image [S1].
8.  **Training**:
    *   Process rays in patches (or entire images if using 1-2 tiers) [S1].
    *   Optimize grid features and decoder weights with a learning rate of $1e-3$ for 100,000 iterations on an NVIDIA RTX 3090 [S1].
    *   For dynamic PSNR calculation, use ground truth bounding boxes for dynamic regions (e.g., people) or generate them using YOLOv8 if not available [S1].

### Formulas

**Static Feature Vector:**
$$ f_s(q) = \prod_{c \in C_s} f_s(q)_c $$
Where $C_s$ is the set of 3 static spatial planes, $q$ is the query point, and $\prod$ denotes the Hadamard product [S1].

**Dynamic Feature Vector:**
$$ f_d(q) = \prod_{c \in C_d} f_d(q)_c $$
Where $C_d$ is the set of 3 dynamic spatial and 3 dynamic spatio-temporal planes, and $\prod$ denotes the Hadamard product [S1].

**Combined Feature Vector:**
$$ f(q) = f_s(q) \oplus f_d(q) $$
Where $\oplus$ denotes concatenation in the batch dimension [S1].

### Parameters

*   **Feature Vector Dimension ($D$)**: Hyperparameter defining the size of each feature vector $f_*(q)_c$ [S1].
*   **Number of Tiers ($n$)**: Typically 1 or 2 to balance speed, accuracy, and memory [S1].
*   **Feature Map Resolution**: Can be much smaller than final image resolution. Example: $45 \times 80$ for $720 \times 1280$ input (reduction factor 256) [S1].
*   **Learning Rate**: $1e-3$ for both feature grids and image decoder [S1].
*   **Training Iterations**: 100,000 [S1].
*   **Hardware**: NVIDIA RTX 3090 GPU [S1].
*   **Camera Pose Estimation**: Uses pix-sfm with SuperPoint features, SuperGlue matcher, and hloc tool [S1].

### Edge Cases and Pitfalls

*   **Dynamic Region Bounding**: Calculating dynamic PSNR requires bounding boxes for dynamic objects [S1]. For datasets without ground truth bounding boxes (e.g., UG2), YOLOv8 is used to extract them [S1].
*   **Sampling Method**: TK-Planes uses uniform sampling, which is simpler than the proposal sampling used in K-Planes but may require careful tuning of sample points to avoid aliasing in low-resolution feature maps [S1].
*   **Patch vs. Full Image**: Rays must be processed in patches during training to accommodate the image decoder's spatial constraints, though 1-2 tiers allow full-image processing in one pass [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class TKPlanes:
    def __init__(self, num_tiers=2, feature_dim=16):
        self.num_tiers = num_tiers
        self.feature_dim = feature_dim
        # Initialize 9 grids per tier: 3 static spatial, 3 dynamic spatial, 3 dynamic spatio-temporal
        # Each grid stores learnable feature vectors of dimension D [S1]
        self.grids = []
        for _ in range(num_tiers):
            tier_grids = []
            for _ in range(9):
                tier_grids.append(nn.Parameter(torch.randn(1, 1, 1, feature_dim)))
            self.grids.append(tier_grids)
        self.decoder = ImageDecoder(num_tiers=num_tiers, feature_dim=feature_dim)

    def query_feature(self, q, tier_index):
        tier_grids = self.grids[tier_index]
        # Project q onto 3 static spatial planes and interpolate features [G]
        static_features = [interpolate_2d(tier_grids[i], q, plane='xy') for i in range(3)]
        # Project q onto 3 dynamic spatial and 3 dynamic spatio-temporal planes [G]
        dynamic_features = [interpolate_2d(tier_grids[i], q, plane='xy') for i in range(3, 9)]

        # Hadamard product for static features [S1]
        f_s = static_features[0]
        for feat in static_features[1:]:
            f_s = f_s * feat
        # Hadamard product for dynamic features [S1]
        f_d = dynamic_features[0]
        for feat in dynamic_features[1:]:
            f_d = f_d * feat
        # Concatenate in batch dimension [S1]
        f_q = torch.cat([f_s, f_d], dim=0)
        return f_q

    def render(self, rays, camera_poses):
        # Uniform sampling along rays [S1]
        sample_points = sample_uniform(rays, num_samples=128)
        feature_maps = []
        for tier_idx in range(self.num_tiers):
            f_q = self.query_feature(sample_points, tier_idx)
            # MLP outputs density and refined feature vector [S1]
            density, refined_feature = mlp_forward(f_q)
            # Standard volumetric rendering to accumulate features into a feature map [G]
            feature_map = volumetric_render(refined_feature, density, rays)
            feature_maps.append(feature_map)
        rgb_image = self.decoder(feature_maps)
        return rgb_image

class ImageDecoder(nn.Module):
    def __init__(self, num_tiers, feature_dim):
        super().__init__()
        self.blocks = nn.ModuleList([DecoderBlock(feature_dim) for _ in range(num_tiers)])
        self.final_block = FinalDecoderBlock(feature_dim)

    def forward(self, feature_maps):
        x = None
        for i, feature_map in enumerate(feature_maps):
            if i == 0:
                x = self.blocks[i](feature_map, None)
            else:
                x = self.blocks[i](feature_map, x)
        rgb = self.final_block(x)
        return rgb

class DecoderBlock(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.up1x1 = Up1x1(feature_dim)
        self.up5x5 = Up5x5(feature_dim)
        self.conv_block = ConvBlock(feature_dim)

    def forward(self, feature_map, prev_output):
        skip = self.up1x1(feature_map)
        processed_input = self.up5x5(prev_output) if prev_output is not None else self.up5x5(feature_map)
        x = processed_input + skip
        return self.conv_block(x)

class Up1x1(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=1)
    def forward(self, x):
        return self.conv(self.upsample(x))

class Up5x5(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=5)
    def forward(self, x):
        return self.conv(self.upsample(x))

class ConvBlock(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.conv2(self.relu(self.conv1(x))))

class FinalDecoderBlock(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.final_conv = nn.Conv2d(feature_dim, 3, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.final_conv(self.convs(x)))

# Standard NeRF/K-Planes helper functions [G]
def interpolate_2d(grid, q, plane):
    # Project 3D point q to 2D coordinates on the specified plane and bilinearly interpolate [G]
    pass

def sample_uniform(rays, num_samples):
    # Uniformly sample points along rays [G]
    pass

def mlp_forward(f_q):
    # MLP processes f_q to output density and refined feature vector [S1]
    pass

def volumetric_render(feature, density, rays):
    # Standard alpha-compositing volumetric rendering to produce feature map [G]
    pass
```

## Operating characteristics

**Time and Memory Complexity:**
*   **Speed**: TK-Planes with two tiers runs 10x faster than previous K-Planes versions. A one-tier version runs 25x faster [S1].
*   **Bottleneck**: Ray casting and sampling remain a bottleneck, but the number of rays and points sampled is significantly reduced due to the low-resolution feature map output [S1].
*   **Memory**: Uses explicit grids, which consume memory proportional to the grid resolution and feature dimension $D$. The use of tiered grids (up to 2 tiers) balances memory usage with accuracy [S1].

**Measured Performance:**
*   **Hardware**: NVIDIA RTX 3090 GPU [S1].
*   **Training**: 100,000 iterations, learning rate $1e-3$ [S1].
*   **Accuracy (Okutama)**: Up to 1.8 PSNR improvement over stock/extended K-Planes. Up to 4.1 DPSNR improvement. 0.93 PSNR improvement over 4D Gaussians. 3.61 DPSNR improvement over 4D Gaussians [S1].
*   **Accuracy (UG2)**: Up to 3.96 PSNR improvement over stock/extended K-Planes. Up to 3.51 DPSNR improvement. 1.05 PSNR improvement over 4D Gaussians. 4.58 DPSNR improvement over 4D Gaussians [S1].

**Strengths and Limitations:**
*   **Strengths**: High fidelity for dynamic objects (people) in UAV scenes. Faster training and inference compared to implicit NeRFs. Reduced ray casting requirements [S1].
*   **Limitations**: Relies on uniform sampling, which may be less efficient than proposal sampling. Requires bounding boxes for dynamic PSNR evaluation (can be generated with YOLOv8 if not available). Performance is tied to the quality of camera pose estimation (pix-sfm) [S1].

**When to Use:**
*   Dynamic scene rendering, particularly for UAV or aerial videos with small moving objects [S1].
*   Applications requiring high fidelity of dynamic objects for downstream tasks like object detection or pose recognition [S1].

**When Not to Use:**
*   Static scenes where simpler methods like TriPlane NeRF may suffice [S1].
*   Scenes where proposal sampling is critical for high-frequency detail without the overhead of tiered grids [S1].

## Background

TK-Planes extends the K-Planes architecture to handle dynamic UAV-based scenes [S1]. It builds on the explicit factored representations of K-Planes [9] and Extended K-Planes [21], which use axis-aligned planes to store features [S1]. The method was developed to address the domain gap between synthetic and real-world data for UAV perception, specifically targeting high-altitude videos with dynamic human actions [S1]. It was evaluated on the Okutama-Action and UG2 datasets [S1].

## Sources

[S1] TK-Planes: Tiered K-Planes with High Dimensional Feature Vectors for Dynamic UAV-based Scenes, https://doi.org/10.1109/IROS60139.2025.11246343, fetched 2026-10-27
