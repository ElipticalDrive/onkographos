# Feature2Vertex Layer
## Overview
The Feature2Vertex Layer maps latent features associated with mesh vertices to vertex displacement vectors ($\Delta V$), which are used to update vertex positions in the Voxel2Mesh decoder [S1, unofficial]. It differs from the Features2Features Layer by explicitly outputting geometric displacements rather than transformed feature representations [S1, unofficial].
## How it works
**Inputs:**
1. `latent_features`: Tensor of latent features per vertex.
2. `A`: Adjacency matrix.
3. `D`: Degree matrix.
4. `vertices`: Current vertex positions.
5. `faces`: Face connectivity data.
*(Note: Exact tensor shapes for `A`, `D`, `vertices`, and `faces` are not given in the sources.)* [S1, unofficial]

**Outputs:**
1. `deltaV`: Displacement vector tensor representing the $(x, y, z)$ offset for each vertex [S1, unofficial].

**Data Structures:**
Not given in the sources. [S1, unofficial]

**Numbered Steps:**
1. The layer receives `latent_features`, `A`, `D`, `vertices`, and `faces` as inputs [S1, unofficial].
2. A neural network module processes the `latent_features` to produce the displacement output [S1, unofficial].
3. The output `deltaV` is returned for vertex position updates [S1, unofficial].

**Formulas:**
Vertex positions are updated using the formula $V'_i = V_i + \Delta V_i$, where $V_i$ is the initial vertex position, $\Delta V_i$ is the displacement vector, and $V'_i$ is the updated vertex position [G].

**Parameters:**
- Input channels: `self.latent_features_coount[i]` (e.g., 32) [S1, unofficial].
- Output channels: 3 (corresponding to $x$, $y$, $z$ dimensions) [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources. [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class Feature2VertexLayer(nn.Module):
    def __init__(self, latent_features_count):
        super().__init__()
        # Input channels: self.latent_features_coount[i] (e.g., 32)
        # Output channels: 3 (x, y, z displacement)
        self.displacement_head = nn.Linear(latent_features_count, 3)

    def forward(self, latent_features, A, D, vertices, faces):
        """
        Args:
            latent_features: Tensor of shape (N, C_in)
            A, D, vertices, faces: Passed as inputs per API specification
        Returns:
            deltaV: Tensor of shape (N, 3)
        """
        # The displacement calculation relies solely on latent_features based on the provided notes [S1, unofficial]
        deltaV = self.displacement_head(latent_features)
        return deltaV
```

## Subtopics

### Features2Features Layer
A graph convolutional layer that transforms latent features while preserving mesh topology, used in the Voxel2Mesh decoder's feature processing [S1, unofficial]. It takes `latent_features`, `A`, `D`, `vertices`, and `faces` as input and outputs updated `latent_features` [S1, unofficial]. Input channels are `self.skip_count[i] + dim` (or `self.skip_count[i] + self.latent_features_coount[i-1] + dim` for $i>0$), and output channels are `self.latent_features_coount[i]` (32) [S1, unofficial]. It is chosen when feature refinement without geometric change is required, unlike the Feature2Vertex Layer which produces geometry [S1, unofficial].

## Operating characteristics
Not given in the sources. [S1, unofficial]

## Background
Not given in the sources. [S1, unofficial]

## Sources
[S1] cvlab-epfl/voxel2mesh, https://github.com/cvlab-epfl/voxel2mesh, fetched 2026-10-27 (unofficial)
