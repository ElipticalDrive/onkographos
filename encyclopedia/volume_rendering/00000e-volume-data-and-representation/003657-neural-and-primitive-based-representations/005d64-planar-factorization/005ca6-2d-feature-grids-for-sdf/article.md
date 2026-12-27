# 2D Feature Grids for SDF

Also called: SDF Feature Grids, SDF Grid Factorization

## Overview
2D Feature Grids for SDF is a memory-efficient neural scene representation that factorizes a 3D Signed Distance Function (SDF) feature grid into three separate 2D feature grids [S1]. It solves the $O(N^3)$ memory cost of a full 3D grid by assuming independence between feature distributions in orthogonal planes, enabling faster training and inference compared to dense 3D voxel representations [S1]. It differs from its sibling [K-planes](3317-k-planes.md) by using a fixed set of three coordinate-aligned planes (xy, yz, zx) rather than arbitrary rotated planes, and from [Forplane](5177-forplane.md) by explicitly modeling the SDF value directly via the grid features rather than as an implicit radiance field component [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D query point $\mathbf{x} \in \mathbb{R}^3$ [S1].
*   **Output:** A fused feature vector $\mathbf{f}^{ps}(\mathbf{x}) \in \mathbb{R}^{3 \times K}$, which is subsequently decoded into the SDF value [S1].

**Data Structures:**
The representation consists of three 2D feature grids [S1]:
*   $M^s_{xy}, M^s_{yz}, M^s_{zx} \in \mathbb{R}^{N \times N \times K}$ [S1].
*   Total structure: $(M^s_{xy}, M^s_{yz}, M^s_{zx}) \in \mathbb{R}^{3 \times N \times N \times K}$ [S1].
*   $N$: Resolution of each 2D grid (e.g., 512) [S1].
*   $K$: Feature dimension per grid (e.g., 32) [S1].
*   Each grid stores $K$-dimensional feature vectors for a specific 2D projection [S1].

**Numbered Steps:**
1.  **Projection:** Project the 3D query point $\mathbf{x} = (x, y, z)$ onto the three orthogonal 2D planes: $(x, y)$, $(y, z)$, and $(z, x)$ [S1].
2.  **Feature Retrieval:** For each plane, retrieve a $K$-dimensional feature vector via bilinear interpolation from the corresponding 2D grid [S1].
    *   Retrieve $\mathbf{m}^s_{xy}$ from $M^s_{xy}$ at coordinates $(x, y)$ [S1].
    *   Retrieve $\mathbf{m}^s_{yz}$ from $M^s_{yz}$ at coordinates $(y, z)$ [S1].
    *   Retrieve $\mathbf{m}^s_{zx}$ from $M^s_{zx}$ at coordinates $(z, x)$ [S1].
    *   Here, $\mathbf{m}^s_{xy}, \mathbf{m}^s_{yz}, \mathbf{m}^s_{zx} \in \mathbb{R}^K$ [S1].
3.  **Concatenation:** Concatenate the three retrieved vectors to form the output of the feature retrieval function $f^{ps}: \mathbb{R}^3 \rightarrow \mathbb{R}^{3 \times K}$ [S1]:
    $$ f^{ps}(\mathbf{x}) = (\mathbf{m}^s_{xy}, \mathbf{m}^s_{yz}, \mathbf{m}^s_{zx}) $$
4.  **Decoding:** Pass the concatenated features through a Multi-Layer Perceptron (MLP) to predict the final SDF value [S1]. The MLP typically includes positional encoding of the input coordinates before the grid lookup or within the decoder, depending on the specific implementation variant [S1].

**Formulas:**
The feature retrieval function is defined as [S1]:
$$ f^{ps}(\mathbf{x}) = (\mathbf{m}^s_{xy}, \mathbf{m}^s_{yz}, \mathbf{m}^s_{zx}) $$
where $\mathbf{m}^s_{xy} \sim M^s_{xy}$, $\mathbf{m}^s_{yz} \sim M^s_{yz}$, and $\mathbf{m}^s_{zx} \sim M^s_{zx}$, and $\sim$ denotes bilinear interpolation of the 4 neighboring features in the respective 2D grid [S1].

**Parameters:**
*   **Grid Resolution ($N$):** 512 (typical value cited) [S1].
*   **Feature Dimension ($K$):** 32 (typical value cited) [S1].
*   **MLP Architecture:** 1 fully-connected block with 2 hidden layers of 256 dimensions [S1].
*   **Activations:** ReLU for all layers except the last layer, which has no activation [S1].
*   **Positional Encoding:** 3 frequencies for each dimension of the input points [S1].
*   **SDF Truncation:** SDF values are truncated for better shape representation: values $> 0.1$ are set to $0.1$, and values $< -0.1$ are set to $-0.1$ [S1].

**Edge Cases and Pitfalls:**
*   **Independence Assumption:** The method assumes that the distribution of high-dimensional features in the $(x, y)$ plane is independent of $z$, $(y, z)$ is independent of $x$, and $(z, x)$ is independent of $y$ [S1]. The MLP is expected to handle cases where this assumption is broken [S1].
*   **Truncation:** The SDF is truncated to $[-0.1, 0.1]$ to improve shape representation stability [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def positional_encoding(coords, num_frequencies):
    """Positionally encode coordinates with sin/cos frequencies."""
    encoded = list(coords)
    for freq in range(1, num_frequencies + 1):
        for val in coords:
            encoded.append(math.sin(2**freq * math.pi * val))
            encoded.append(math.cos(2**freq * math.pi * val))
    return encoded

def bilinear_interpolate(grid, coords, grid_size):
    """Bilinearly interpolate features from a 2D grid at float coordinates."""
    u, v = coords[0], coords[1]
    u0 = int(math.floor(u))
    v0 = int(math.floor(v))
    u1 = min(u0 + 1, grid_size - 1)
    v1 = min(v0 + 1, grid_size - 1)
    u0 = max(u0, 0)
    v0 = max(v0, 0)
    du = u - u0
    dv = v - v0
    f00 = grid[v0][u0]
    f01 = grid[v0][u1]
    f10 = grid[v1][u0]
    f11 = grid[v1][u1]
    f0 = [f00[k] * (1 - du) + f01[k] * du for k in range(len(f00))]
    f1 = [f10[k] * (1 - du) + f11[k] * du for k in range(len(f10))]
    return [f0[k] * (1 - dv) + f1[k] * dv for k in range(len(f0))]

class SDFFeatureGrid:
    def __init__(self, resolution=512, feature_dim=32):
        """Initialize 2D Feature Grids for SDF."""
        self.N = resolution
        self.K = feature_dim
        # Three 2D feature grids: xy, yz, zx. Shape: (N, N, K)
        self.M_xy = [[random.random() for _ in range(self.K)] for _ in range(self.N * self.N)]
        self.M_yz = [[random.random() for _ in range(self.K)] for _ in range(self.N * self.N)]
        self.M_zx = [[random.random() for _ in range(self.K)] for _ in range(self.N * self.N)]
        # MLP Decoder: 2 hidden layers of 256 dimensions
        self.w1 = [[0.0] * 256 for _ in range(3 * self.K)]
        self.b1 = [0.0] * 256
        self.w2 = [[0.0] * 256 for _ in range(256)]
        self.b2 = [0.0] * 256
        self.w3 = [[0.0] for _ in range(256)]
        self.b3 = [0.0]

    def forward(self, points):
        """Forward pass for SDF prediction."""
        results = []
        for point in points:
            x, y, z = point[0], point[1], point[2]
            # 1. Positional Encoding (3 frequencies)
            pe = positional_encoding([x, y, z], 3)
            # 2. Project to 2D planes and retrieve features
            m_xy = bilinear_interpolate(self.M_xy, [x, y], self.N)
            m_yz = bilinear_interpolate(self.M_yz, [y, z], self.N)
            m_zx = bilinear_interpolate(self.M_zx, [z, x], self.N)
            # 3. Concatenate
            features = m_xy + m_yz + m_zx
            # 4. Decode via MLP
            h1 = [max(0.0, sum(features[j] * self.w1[j][i] for j in range(len(features))) + self.b1[i]) for i in range(256)]
            h2 = [max(0.0, sum(h1[j] * self.w2[j][i] for j in range(256)) + self.b2[i]) for i in range(256)]
            sdf = sum(h2[j] * self.w3[j][0] for j in range(256)) + self.b3[0]
            # 5. Truncate SDF
            sdf = max(-0.1, min(0.1, sdf))
            results.append(sdf)
        return results
```

## Subtopics

### [2D Feature Grids for DDF](17218-2d-feature-grids-for-ddf.md)
A memory-efficient neural scene representation that factorizes a 6D feature grid into 15 separate 2D grids to represent Directional Distance Functions (DDF). It solves the $O(N^6)$ memory cost of a full 6D grid by assuming independence between feature distributions in orthogonal planes, enabling fast inverse rendering by replacing iterative sphere tracing with a single forward pass. It differs from its parent [2D Feature Grids for SDF](17216-2d-feature-grids-for-sdf.md) by operating on the 6D input space $(p, r) \in \mathbb{R}^6$ (point on unit sphere + direction) rather than the 3D space $\mathbb{R}^3$, allowing explicit encoding of directional information to resolve surface geometry along specific viewing directions without spatial ambiguity.

## Operating characteristics
*   **Memory Complexity:** $O(N^2 K)$ per plane, total $O(3 N^2 K)$, which is significantly lower than the $O(N^3 K)$ of a full 3D grid [S1].
*   **Training Time:** Approximately 2.5 seconds per batch on an Nvidia A100 GPU, with 1–4 days required per class depending on the number of shapes [S1].
*   **Inference Hardware:** Evaluated on Nvidia A40 GPU [S1].
*   **Strengths:** Memory efficiency, fast inference compared to iterative methods, and view-consistent geometric details [S1].
*   **Limitations:** Relies on the independence assumption between orthogonal planes, which may not hold for all geometries, and truncation of SDF values limits the range of representable distances [S1].
*   **When to Use:** Suitable for applications requiring efficient memory usage and fast inference for SDF-based representations, particularly when the scene geometry can be approximated by independent 2D feature distributions [S1].
*   **When Not to Use:** When high-fidelity representation of complex, non-separable 3D structures is required, or when the independence assumption is severely violated [S1].

## Background
The method originates from the paper "FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions" [S1]. It builds on recent efforts to factorize 3D grids into 2D grids, which have proven effective for reducing computational costs [S1]. The approach is part of a broader family of planar factorization methods for neural scene representations [S1].

## Sources
[S1] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
