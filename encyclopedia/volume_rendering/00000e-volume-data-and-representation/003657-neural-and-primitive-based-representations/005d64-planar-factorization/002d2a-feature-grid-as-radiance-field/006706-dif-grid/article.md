# DiF-Grid


## Overview
DiF-Grid is a two-factor neural field representation that decomposes a radiance field into a local coefficient field and a global basis field, both implemented as 3D feature grids [S1, unofficial]. It achieves state-of-the-art results on single-scene radiance field reconstruction tasks with high accuracy and efficiency [S1, unofficial]. It sets itself apart from single-factor baselines (like Instant-NGP or Plenoxels) by jointly optimizing local and global factors, achieving superior compactness and quality, while using standard PyTorch instead of custom CUDA frameworks [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of images with known camera poses and intrinsics [S1, unofficial].
- Output: A radiance field function $F(\mathbf{x})$ parameterized by two 3D grids [S1, unofficial].

**Data Structures:**
The model consists of two factors, both stored as 3D grids [S1, unofficial].
1. **Local Coefficient Grid ($G_c$):** A 3D grid storing local coefficients [S1, unofficial].
2. **Global Basis Grid ($G_b$):** A 3D grid storing global basis vectors [S1, unofficial].
3. **Coordinate Transformation:** Both factors use the Sawtooth coordinate transformation $\gamma(\mathbf{x})$ [S1, unofficial].

**Steps:**
1. Apply the Sawtooth coordinate transformation $\gamma(\mathbf{x})$ to input 3D coordinates $\mathbf{x}$ to map them to a periodic domain [S1, unofficial].
2. Perform grid lookups on both $G_c$ and $G_b$ using the transformed coordinates to retrieve local coefficient features and global basis features [S1, unofficial].
3. Compute the element-wise product (Field Connector) of the two feature vectors to produce the final radiance field output [S1, unofficial].

**Formulas:**
The radiance field is computed by the element-wise product of the two factors [S1, unofficial]:
$$ F(\mathbf{x}) = G_c(\gamma(\mathbf{x})) \odot G_b(\gamma(\mathbf{x})) $$
where $\odot$ denotes the element-wise product [S1, unofficial]. The Sawtooth transformation $\gamma(\mathbf{x})$ maps input coordinates to a periodic domain suitable for grid lookup [S1, unofficial].

**Parameters:**
- Grid Resolution: 4096 [S1, unofficial].
- Number of Factors: 2 [S1, unofficial].
- Factor Types: 3D Grids for both [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DiFGrid(nn.Module):
    def __init__(self, grid_size, feature_dim):
        super(DiFGrid, self).__init__()
        # Two 3D grids flattened to 1D for PyTorch Embedding lookup
        self.grid_c = nn.Embedding(grid_size ** 3, feature_dim)
        self.grid_b = nn.Embedding(grid_size ** 3, feature_dim)
        self.grid_size = grid_size
        
        # Initialize embeddings [G]
        nn.init.uniform_(self.grid_c.weight, -0.01, 0.01)
        nn.init.uniform_(self.grid_b.weight, -0.01, 0.01)

    def sawtooth_transform(self, x):
        # Not given in the sources: exact Sawtooth(x) formula; 
        # standard implementation wraps coordinates to [0, 1) for periodicity.
        wrapped_x = torch.remainder(x, 1.0)
        indices = (wrapped_x * self.grid_size).long()
        return indices

    def forward(self, x):
        # x: [N, 3] tensor of 3D coordinates
        # Transform coordinates
        idx_c = self.sawtooth_transform(x)
        idx_b = self.sawtooth_transform(x)
        
        # Flatten 3D indices to 1D for embedding lookup (row-major)
        flat_idx_c = idx_c[:, 0] * self.grid_size * self.grid_size + \
                     idx_c[:, 1] * self.grid_size + idx_c[:, 2]
        flat_idx_b = idx_b[:, 0] * self.grid_size * self.grid_size + \
                     idx_b[:, 1] * self.grid_size + idx_b[:, 2]
        
        # Lookup features from both grids
        feat_c = self.grid_c(flat_idx_c)
        feat_b = self.grid_b(flat_idx_b)
        
        # Element-wise product (Field Connector)
        out = feat_c * feat_b
        return out
```

**Edge Cases and Pitfalls:**
- **Degenerate Input:** The method assumes well-defined camera poses and intrinsics [S1, unofficial].

## Subtopics

### [Masked Wavelet Representation for Compact Neural Radiance Fields](9619-masked-wavelet-representation-for-compact-neural-radiance-fi.md)
Uses wavelets with masking for compactness. Choose when extreme memory compression is needed over raw speed.

### [3D Bilateral Grid Slicing](10529-3d-bilateral-grid-slicing.md)
Uses bilateral grids for smoothness. Choose when smooth appearance variations are dominant.

## Operating characteristics
- **Time Complexity:** Training time on Synthetic-NeRF is 12.2 minutes [S1, unofficial]. Faster than TensoRF (17.4m) and DVGO (15.0m), but slower than Instant-NGP (3.9m) [S1, unofficial].
- **Memory Complexity:** Model size is 5.1M parameters on Synthetic-NeRF [S1, unofficial]. More compact than Instant-NGP (11.64M) and TensoRF-VM (17.95M) [S1, unofficial].
- **Measured Performance:**
    - Synthetic-NeRF: 33.14 PSNR, 0.961 SSIM [S1, unofficial].
    - 2D Images: 39.51 PSNR, 0.963 SSIM [S1, unofficial].
    - Few-shot RF: 25.41 PSNR, 0.915 SSIM [S1, unofficial].
    - Training times: 01:13 (2D) / 12:10 (Synthetic-NeRF) / 11:35 (Few-shot) [S1, unofficial].
    - Model sizes: 0.87M (2D) / 5.10M (Synthetic-NeRF) / 7.32M (Few-shot) [S1, unofficial].
- **Strengths:** State-of-the-art quality and efficiency for single-scene reconstruction; uses standard PyTorch, making it easily extendable [S1, unofficial].
- **Limitations:** For few-shot radiance field reconstruction, representations with stronger inductive biases (like Vectors in TensoRF-VM or MLPs in DiF-MLP-B) lead to better quality [S1, unofficial].
- **When to use:** Single-scene radiance field reconstruction where high quality and moderate training speed are required, and custom CUDA kernels are undesirable [S1, unofficial].
- **When not to use:** Few-shot or generalizable radiance field reconstruction where inductive biases are critical [S1, unofficial].

## Background
DiF-Grid was introduced in "Factor Fields: A Unified Framework for Neural Fields and Beyond" [S1, unofficial]. It is part of the Factor Fields framework, which unifies various neural field representations by decomposing them into local and global factors [S1, unofficial]. The method was developed to address the limitations of single-factor models that optimize signals separately, lacking the ability to model multiple signals jointly or learn useful priors [S1, unofficial].

## Sources
[S1] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
