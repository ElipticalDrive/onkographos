# BackEnd Neural Network Module

Also called: PointTransformerV3 Feature Processor

## Overview
The BackEnd Neural Network Module is a PyTorch `nn.Module` that processes point features using a PointTransformerV3 architecture, downsampling, and zero-convolution blocks, incorporating a gating mechanism [S1, unofficial]. It operates within the explicit neural feature volume pipeline [G].

## How it works
**Inputs and Outputs:**
Input: point features of dimension $in\_dim$. Output: processed features of dimension $out\_dim$ [S1, unofficial].

**Data Structures and Layout:**
The module is composed of the following sub-modules [S1, unofficial]:
1. **aligner**: `nn.Sequential` mapping $1024 \to 512 \to 256$ via `Linear(1024->512)->GELU->Linear(512->256)->GELU` [S1, unofficial].
2. **point_transformer**: Instance of `PointTransformerV3` [S1, unofficial].
3. **downsample**: Instance of `DownBlock` with `in_channels=out_dim`, `mid_channels=out_dim`, `out_channels=out_dim` [S1, unofficial].
4. **zero_conv**: Instance of `ZeroConvBlock` with `in_channels=out_dim`, `mid_channels=out_dim`, `out_channels=out_dim` [S1, unofficial].
5. **gate_scale**: `nn.Parameter` initialized to `torch.ones(1)` [S1, unofficial].
6. **out_aligner**: `nn.Linear(out_dim, in_dim)` if $out\_dim \neq in\_dim$, else `nn.Identity()` [S1, unofficial]. Initialized with weights from `torch.normal(0, 1e-4)` and zero bias [S1, unofficial].

**Parameters:**
* `hash_base`: Integer, default 1024. Base for hashing voxel coordinates [S1, unofficial].
* `k_neighbors`: Integer, default 16. Number of neighbors for KNN operations [S1, unofficial].

**Hash Function:**
Maps 4D coordinates $(batch, x, y, z)$ to a single 64-bit integer hash using `hash_base` [S1, unofficial]. The exact mathematical formula is not provided in the sources [G].

**Algorithm Steps:**
1. If input dimension is 1024, pass features through the `aligner` to reduce to 256 dimensions [S1, unofficial].
2. Pass features through the `point_transformer` [S1, unofficial].
3. Pass the transformer output through the `downsample` block [S1, unofficial].
4. Pass the downsampled features through the `zero_conv` block [S1, unofficial].
5. Apply a gating mechanism by scaling the features with `gate_scale` [S1, unofficial].
6. Pass the gated features through `out_aligner` to match $in\_dim$ if necessary [S1, unofficial].

**Pitfalls:**
* **Precision:** `PointTransformerV3` relies on `spconv`, which does not support `bf16` or `fp16`. The transformer module must remain in `fp32`. Other modules can run in `bf16` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PointTransformerV3(nn.Module):
    # Relies on spconv for neighborhood aggregation [S1, unofficial]
    def __init__(self, k_neighbors=16):
        super().__init__()
        self.k_neighbors = k_neighbors
    def forward(self, x):
        # Standard PointTransformerV3 forward pass [G]
        return x

class DownBlock(nn.Module):
    # Standard downsampling block [G]
    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ZeroConvBlock(nn.Module):
    # Zero-initialized convolution block [G]
    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
    def forward(self, x):
        return self.conv(x)

class BackEndNeuralNetworkModule(nn.Module):
    def __init__(self, in_dim, out_dim, hash_base=1024, k_neighbors=16):
        super().__init__()
        self.hash_base = hash_base
        self.k_neighbors = k_neighbors
        self.aligner = nn.Sequential(
            nn.Linear(1024, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU()
        )
        self.point_transformer = PointTransformerV3(k_neighbors=k_neighbors)
        self.downsample = DownBlock(out_dim, out_dim, out_dim)
        self.zero_conv = ZeroConvBlock(out_dim, out_dim, out_dim)
        self.gate_scale = nn.Parameter(torch.ones(1))
        if out_dim != in_dim:
            self.out_aligner = nn.Linear(out_dim, in_dim)
            nn.init.normal_(self.out_aligner.weight, 0, 1e-4)
            nn.init.zeros_(self.out_aligner.bias)
        else:
            self.out_aligner = nn.Identity()

    @staticmethod
    def hash_coords(coords, hash_base):
        # Maps (batch, x, y, z) to 64-bit int. Exact formula not provided [G]
        return coords[..., 0] * (hash_base ** 3) + coords[..., 1] * (hash_base ** 2) + coords[..., 2] * hash_base + coords[..., 3]

    def forward(self, x):
        # x shape: [B, N, in_dim]
        if x.shape[-1] == 1024:
            x = self.aligner(x)
        # spconv requires fp32 [S1, unofficial]
        x = x.float()
        x = self.point_transformer(x)
        x = self.downsample(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.zero_conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = x * torch.tanh(self.gate_scale)
        return self.out_aligner(x)
```

## Subtopics

### [Feature2Vertex Layer](22930-feature2vertex-layer.md)
Maps latent features to vertex displacement vectors for geometric refinement. It is the final step in the explicit neural feature volume pipeline, transforming semantic features into 3D coordinates. Unlike the Features2Features Layer, it outputs geometric deltas.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
* **Strengths:** Uses PointTransformerV3 for effective local feature processing [S1, unofficial]. Incorporates zero-convolution blocks [S1, unofficial].
* **Limitations:** Requires `fp32` precision for the transformer part due to `spconv` limitations [S1, unofficial]. The aligner is fixed to map 1024 to 256 dimensions [S1, unofficial].

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
