# Grid Embedding
Also called: Learnable 4D Tensor Lookup Table, Shape-specific latent codes grid

## Overview
Grid Embedding is a learnable lookup table that maps discrete model identifiers to a dense 3D spatial grid of latent codes, structured as a 4D tensor [S1, unofficial][S2, unofficial]. It retrieves shape-specific latent codes indexed by model ID during the forward pass [S1, unofficial][S2, unofficial]. Unlike sibling methods that focus on coordinate-to-feature hashing or sparse storage, Grid Embedding explicitly structures the latent codes as a dense volumetric grid per model [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of model indices `indices` with shape `(n_models,)`, where each element is an integer ID corresponding to a specific model instance [S1, unofficial][S2, unofficial].
*   **Output:** A tensor of latent embeddings with shape `(n_models, grid_size + 1, grid_size + 1, grid_size + 1, latent_dim)` [S1, unofficial][S2, unofficial].

**Data Structures:**
The core data structure is a learnable parameter tensor `embeddings` [S1, unofficial][S2, unofficial].
*   **Shape:** `(n, grid_size + 1, grid_size + 1, grid_size + 1, latent_dim)` [S1, unofficial][S2, unofficial].
    *   `n`: Total number of distinct models supported by the embedding table [S1, unofficial][S2, unofficial].
    *   `grid_size`: Spatial resolution of the embedding grid (e.g., 32) [S1, unofficial].
    *   `latent_dim`: Dimensionality of the feature vector at each grid voxel (e.g., 512) [S1, unofficial].
*   **Data Type:** `float32` [S1, unofficial].
*   **Initialization:** The tensor is initialized with Gaussian noise [S1, unofficial].
*   **Storage:** Stored as a `nn.Parameter` to enable gradient tracking during backpropagation [S1, unofficial][S2, unofficial].

**Parameters:**
*   `grid_size`: Spatial resolution. Typical value: 32 [S1, unofficial].
*   `latent_dim`: Feature dimension. Typical value: 512 [S1, unofficial].

**Algorithm Steps:**
1.  **Gather:** Index into the `embeddings` tensor using the input `indices` [S2, unofficial]. This retrieves the specific 4D sub-grid for each model in the batch [S2, unofficial].
    $$ \text{gathered} = \text{embeddings}[\text{indices}] $$
2.  **Reshape:** Reshape the gathered tensor to `(n_models, grid_size + 1, grid_size + 1, grid_size + 1, -1)` to preserve the 4D grid structure across the batch dimension [S1, unofficial][S2, unofficial].
    $$ \text{output} = \text{reshape}(\text{gathered}, (n_{\text{models}}, g+1, g+1, g+1, -1)) $$
3.  **Return:** Output the reshaped tensor [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class GridEmbedding(nn.Module):
    def __init__(self, n_models, grid_size, latent_dim):
        super().__init__()
        # Initialize with Gaussian noise as per [S1, unofficial]
        # Shape: (n_models, grid_size+1, grid_size+1, grid_size+1, latent_dim)
        self.embeddings = nn.Parameter(
            torch.randn(n_models, grid_size + 1, grid_size + 1, grid_size + 1, latent_dim)
        )
        self.grid_size = grid_size
        self.latent_dim = latent_dim

    def forward(self, indices):
        """
        Args:
            indices: Tensor of shape (n_models,) containing model IDs.
        Returns:
            Tensor of shape (n_models, grid_size+1, grid_size+1, grid_size+1, latent_dim)
        """
        # Step 1: Gather embeddings for the specified model indices
        gathered = self.embeddings[indices]
        
        # Step 2: Reshape to preserve the 4D grid structure across the batch dimension
        # Matches the target layout defined in [S1, unofficial][S2, unofficial]
        output = gathered.view(indices.shape[0], self.grid_size + 1, self.grid_size + 1, self.grid_size + 1, -1)
        
        # Step 3: Return the reshaped tensor
        return output
```

**Edge Cases and Pitfalls:**
*   **Index Out of Bounds:** If an index in `indices` exceeds `n-1`, the gather operation will raise an error [G].
*   **Memory Usage:** The memory cost scales linearly with `n`, `grid_size^3`, and `latent_dim` [S1, unofficial]. For large `n` or high `grid_size`, this can exceed GPU memory limits [G].

## Subtopics

### Trainable 3D Saliency Grid
A trainable 3D tensor data structure $G$ with resolution $T \times T \times T$ that stores trainable values representing the saliency of features near each grid voxel, used to guide feature pruning [S3]. It differs from standard Grid Embedding by focusing on spatial importance rather than instance-specific latent codes [G]. It is chosen when compressing a NeRF model by identifying and pruning invisible or occluded regions [S3]. The grid is initialized as an all-ones tensor [S3]. During inference, for an input coordinate $x$, the 8 surrounding voxels are located, quantized to indices $(\hat{x}_i, \hat{y}_i, \hat{z}_i)$ between $0$ and $T-1$, and their saliency values $g_i$ are fetched [S3]. These values are trilinearly interpolated to produce a smoothed saliency distribution $P$, and a sigmoid is applied to ensure $0 < p < 1$ [S3]. The final feature vector $f$ from a hashgrid is weighted by $p$ to produce $v = pf$ [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Performance depends heavily on the size of `n` and `grid_size` [S1, unofficial].
*   **Strengths:** Provides a dense, spatially structured latent representation for each model [S1, unofficial][S2, unofficial].
*   **Limitations:** High memory consumption for large numbers of models or high resolutions [G].

## Background
Grid Embedding was introduced in the context of Voxel-based Continuous Normalizing Flows (VCCNF) and Voxel SDF generation [S1, unofficial][S2, unofficial]. It relies on PyTorch's `nn.Parameter` for differentiability [S1, unofficial][S2, unofficial].

## Sources
[S1] TurtleJayWang/VC-SDFGen2, https://github.com/TurtleJayWang/VC-SDFGen2, fetched 2026-10-28 (unofficial)
[S2] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
[S3] HollowNeRF: Pruning Hashgrid-Based NeRFs with Trainable Collision Mitigation, https://doi.org/10.1109/iccv51070.2023.00322, fetched 2026-10-26
