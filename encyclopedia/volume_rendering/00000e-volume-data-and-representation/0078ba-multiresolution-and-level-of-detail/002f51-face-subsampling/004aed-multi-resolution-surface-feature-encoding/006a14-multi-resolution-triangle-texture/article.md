# Multi-resolution Triangle Texture
Also called: Learnable Feature Vectors at Vertices of Recursively Subdivided Triangle Grid

## Overview
Multi-resolution Triangle Texture is a parameterization for per-triangle textures using learnable feature vectors at the vertices of a recursively subdivided triangle grid, supporting multi-resolution optimization without requiring a 2D texture atlas [S1, unofficial]. It builds on [Multi-resolution Surface Feature Encoding](12891-multi-resolution-surface-feature-encoding.md) by applying learnable features directly to the triangle soup [S1, unofficial]. It sets itself apart from [Adaptive Multi-resolution LOD for Vertex Features](12898-adaptive-multi-resolution-lod-for-vertex-features.md) by maintaining explicit lower-resolution grids during training to improve optimization stability, while storing only the finest resolution at runtime [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle soup (set of triangles), target maximum resolution level $R_{max}$, minimum resolution level $R_{min}$ [S1, unofficial].
*   **Output:** A set of 8-bit PNG images representing the finest-resolution texture, where each pixel corresponds to a feature vector at a subdivision point [S1, unofficial].

**Data Structures:**
*   **Feature Vector:** 8-dimensional [S1, unofficial].
    *   7 dimensions: Color feature vector (32-bit float during training, encoded into 8-bit PNGs at storage) [S1, unofficial].
    *   1 dimension: Opacity/Alpha (32-bit float during training, encoded into 8-bit PNGs at storage) [S1, unofficial].
*   **Resolution Grids:** For each resolution level $R$ from $R_{min}$ to $R_{max}-1$, a grid of learnable feature vectors is maintained at the vertices of the recursively subdivided triangle grid [S1, unofficial].
*   **Vertex Count:** At level $R$, the number of feature vertices is $(2^{R-1} + 1)(2^R + 1)$ [S1, unofficial]. Level $R=0$ corresponds to original triangle vertices [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize learnable feature vectors for all vertices at resolution levels $R_{min}, \dots, R_{max}-1$ [S1, unofficial].
2.  **Querying (Training Time):** For a given evaluation point within a triangle, determine the micro-triangle containing the point at the finest resolution $R_{max}$ [S1, unofficial]. Query feature vectors from all lower-resolution grids ($R_{min}$ to $R_{max}-1$) that contribute to this region [S1, unofficial]. Accumulate these features onto the finest grid before rendering [S1, unofficial]. The source specifies accumulation but not the exact mathematical operator, so implementers use standard accumulation (e.g., sum) [G].
3.  **Activation:** Apply a sigmoid activation function to the accumulated features to constrain values to $[0, 1]$ prior to rasterization [S1, unofficial].
4.  **Decoding:** The 7-dimensional color feature vector is decoded into RGB using a small neural network (Neural Deferred Shading) [S1, unofficial]. The 8th dimension (opacity) is used directly [S1, unofficial].
5.  **Rasterization:** Render using the decoded RGB and opacity values via barycentric interpolation within the micro-triangle [S1, unofficial].
6.  **Storage (Post-Training):** After training, only the finest-resolution texture (at $R_{max}$) is retained [S1, unofficial]. The feature vectors are stored as 8-bit PNG images [S1, unofficial].

**Parameters:**
*   $R_{min}, R_{max}$: Define the range of resolution levels [S1, unofficial].
    *   Typical values: $R_{min} = R_{max} = 3$ for the first 5000 iterations; $R_{min} = 2, R_{max} = 5$ for the final 5000 iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Features are 32-bit floats during training but stored as 8-bit PNGs after training, potentially losing precision [S1, unofficial].
*   **Accumulation Operator:** The exact method of accumulating lower-resolution grids onto the finest grid is not specified beyond "accumulated" [S1, unofficial]. Implementers must define this (e.g., weighted interpolation or direct assignment) [G].
*   **Neural Network:** The "small neural network" for decoding color features is not detailed [S1, unofficial]. A standard MLP or linear layer is implied [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MultiResolutionTriangleTexture:
    def __init__(self, triangles, R_min, R_max):
        self.R_min = R_min
        self.R_max = R_max
        self.triangles = triangles
        self.features = {}
        for R in range(R_min, R_max):
            num_vertices = (2**(R-1) + 1) * (2**R + 1)
            self.features[R] = nn.Parameter(torch.randn(num_vertices, 8))
        self.color_decoder = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def query_and_accumulate(self, point, triangle, R_max):
        accumulated = torch.zeros(8)
        for R in range(self.R_min, R_max):
            # Determine the three vertex indices of the micro-triangle at level R containing the point
            # Grid indexing logic is implementation-specific [G]
            micro_vertex_indices = [0, 1, 2] 
            micro_vertices = self.features[R][micro_vertex_indices]
            # Compute barycentric coordinates for the point within the micro-triangle [G]
            v0, v1, v2 = micro_vertices
            v0v1 = v1 - v0
            v0v2 = v2 - v0
            v0p = point - v0
            d00 = torch.dot(v0v1, v0v1)
            d01 = torch.dot(v0v1, v0v2)
            d11 = torch.dot(v0v2, v0v2)
            d20 = torch.dot(v0p, v0v1)
            d21 = torch.dot(v0p, v0v2)
            denom = d00 * d11 - d01 * d01
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            bary_coords = torch.tensor([u, v, w])
            # Interpolate features at the micro-triangle vertices
            interp_features = torch.sum(micro_vertices * bary_coords.unsqueeze(1), dim=0)
            # Accumulate interpolated features onto the finest grid (standard sum accumulation) [G]
            accumulated += interp_features
        return accumulated

    def decode_and_rasterize(self, accumulated_features):
        # Apply sigmoid activation to constrain features to [0, 1] prior to rasterization [S1, unofficial]
        constrained = torch.sigmoid(accumulated_features)
        # Decode 7-dim color feature vector to RGB using a small neural network [S1, unofficial]
        rgb = self.color_decoder(constrained[:7])
        # Use 8th dimension directly as opacity [S1, unofficial]
        opacity = constrained[7]
        return rgb, opacity

    def save_texture(self):
        # After training, only the finest-resolution texture (accumulated at R_max) is retained [S1, unofficial]
        # Stored as 8-bit PNG images [S1, unofficial]
        pass
```

## Subtopics

### Triangle Texture Representation
Represents RGB color and opacity within each triangle by linearly interpolating values stored at subdivision points [S1, unofficial]. Each subdivision point stores eight 32-bit floating-point values: a 7-dimensional color feature vector and one opacity value [S1, unofficial]. The color feature vector is decoded into RGB using a small neural network, while the opacity is used directly [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training involves querying and accumulating features from multiple resolution levels, which may be more computationally expensive than single-resolution methods [S1, unofficial]. Rendering at runtime only queries the finest-resolution texture, which is efficient [S1, unofficial].
*   **Memory Complexity:** During training, memory usage scales with the number of resolution levels and the number of vertices at each level [S1, unofficial]. At runtime, only the finest-resolution texture is stored, which is compact [S1, unofficial].
*   **Performance:** The method yields noticeably sharper results than TexGS, which uses textured translucent primitives [S1, unofficial].
*   **Strengths:** Avoids multiple per-level texture lookups during rendering; preserves benefits of multi-resolution optimization; atlas-free texturing [S1, unofficial].
*   **Limitations:** Requires a neural network for color decoding; accumulation of lower-resolution grids is not fully specified; precision loss when storing as 8-bit PNGs [S1, unofficial].
*   **When to Use:** When high-frequency detail is required and multi-resolution optimization is beneficial [S1, unofficial].
*   **When Not to Use:** When runtime performance is critical and the overhead of the neural network decoding is unacceptable [S1, unofficial].

## Background
Originated in DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification [S1, unofficial]. The method adapts the "mesh color" approach for atlas-free texturing to support learnable feature vectors [S1, unofficial]. It is similar in spirit to texture mip-mapping but applied to a triangular grid [S1, unofficial].

## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
