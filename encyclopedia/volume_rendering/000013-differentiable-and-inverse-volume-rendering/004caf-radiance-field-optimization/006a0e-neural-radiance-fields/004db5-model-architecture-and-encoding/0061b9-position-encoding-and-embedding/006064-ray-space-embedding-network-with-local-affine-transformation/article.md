# Ray-Space Embedding Network with Local Affine Transformation

Also called: Local affine transformation-based embedding, Ours (no subdivision)

## Overview
This method is a neural light field representation that uses a ray-space embedding network to predict local affine transformations for color computation, enabling view-dependent effects and multi-view consistency without explicit geometry [S1, unofficial]. It sets itself apart from standard NeRF and feature-based embeddings by predicting local affine transformations that implicitly encourage color level sets to be locally linear, which improves interpolation quality for sparse light fields [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ defined by origin and direction, and a voxel grid covering the scene space (NDC) [S1, unofficial].
*   **Output:** A final color $c$ for the ray [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A regular grid covering NDC space [S1, unofficial]. For sparse light fields (e.g., Real Forward-Facing, Shiny), a $32^3$ grid is used, or a $4^3$ grid for specific Shiny sequences (CD, Lab) [S1, unofficial]. For dense/small-baseline light fields (e.g., Stanford), no subdivision is used, relying on a single evaluation per ray [S1, unofficial].
*   **Networks:** A single shared network architecture for both the embedding $E_\phi$ and color $F_\theta$ functions, indexed by voxel center points $p_i$ [S1, unofficial]. The architecture is an 8-layer MLP with 256 hidden units and one skip connection [S1, unofficial].
*   **Embedding Space:** Dimension $N = 32$ [S1, unofficial].
*   **Local Affine Parameters:** $32 \times 4$ matrices $A$ and $32$D bias vectors $b$ inferred by $E_\phi$ [S1, unofficial].
*   **Positional Encoding:** Frequency bands $L = 8$ for the subdivided model and $L = 10$ for the one-evaluation model [S1, unofficial].

**Numbered Steps:**
1.  **Voxel Intersection:** For a given ray $r$, intersect it with the front and back planes of each voxel in the grid to identify the set of intersected voxels $V(r)$ [S1, unofficial]. For each intersected voxel $i$, compute the local ray coordinate $r_i$ within that voxel [S1, unofficial].
2.  **Embedding Network Forward Pass:** For each voxel $i \in V(r)$, compute the local affine transformation parameters $(A_i, b_i)$ using the embedding network $E_\phi$: $(A_i, b_i) = E_\phi(r_i, \gamma(i))$, where $\gamma(i)$ is the positional encoding of the voxel center $i$ [S1, unofficial].
3.  **Parameter Normalization:** Normalize each matrix $A_i$ with its Frobenius norm $\|A_i\|_F$ and multiply by $\sqrt{32} \cdot 4$: $A_i \leftarrow A_i \cdot \frac{\sqrt{32} \cdot 4}{\|A_i\|_F}$ [S1, unofficial]. Apply $\tanh$ activation to the predicted bias vectors $b_i$ [S1, unofficial].
4.  **Color and Alpha Computation:** For each sample point $r_i$ in voxel $i$, compute color $c_i$ and alpha $\alpha_i$ using the color network $F_\theta$: $(c_i, \alpha_i) = F_\theta(\gamma(A_i r_i + b_i), \gamma(i))$ [S1, unofficial].
5.  **Volume Rendering:** Sort the samples by distance from the ray origin [S1, unofficial]. Compute the final color $c$ by over-compositing: $c = \sum_{i \in V(r)} \alpha_i c_i \prod_{j \in V(r), j < i} (1 - \alpha_j)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

def positional_encoding(x, bands):
    # x: [..., D], bands: int
    # Output: [..., D * 2 * bands]
    freq_bands = torch.linspace(1.0, bands, x.shape[-1] // (2 * bands), device=x.device)
    scaled_input = x.unsqueeze(-1) * freq_bands * math.pi
    return torch.cat([torch.sin(scaled_input), torch.cos(scaled_input)], dim=-1)

class RaySpaceEmbeddingNetwork:
    def __init__(self, embedding_dim=32, hidden_dim=256, num_layers=8):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.pos_enc_bands_subdivided = 8
        self.pos_enc_bands_one_eval = 10

    def forward_mlp_with_skip(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < self.num_layers - 1:
                h = torch.relu(h)
            else:
                h = h + x  # Skip connection
                h = torch.relu(h)
        return h

    def forward(self, ray_origins, ray_directions, voxel_centers, voxel_bounds, is_subdivided=True):
        # ray_origins: [num_rays, 3]
        # ray_directions: [num_rays, 3]
        # voxel_centers: [num_voxels, 3]
        # voxel_bounds: [num_voxels, 2, 3] (min, max)
        # Returns: colors [num_rays, 3]

        L = self.pos_enc_bands_subdivided if is_subdivided else self.pos_enc_bands_one_eval

        # 1. Ray-voxel intersection to get samples
        # Returns local coordinates ri, voxel indices, and depths for all rays
        samples, voxel_indices, depths = self.intersect_rays_with_voxels(ray_origins, ray_directions, voxel_bounds)

        # 2. Embedding Network Forward Pass
        # (Ai, bi) = E_phi(ri, gamma(i))
        voxel_embeds = positional_encoding(voxel_centers[voxel_indices], L)
        embedding_input = torch.cat([samples, voxel_embeds], dim=-1)
        emb_out = self.forward_mlp_with_skip(embedding_input)

        # Extract A and b: A is 32x4, b is 32D
        A = emb_out[:, :128].reshape(-1, 32, 4)
        b = emb_out[:, 128:].reshape(-1, 32)

        # 3. Parameter Normalization
        # Normalize A with Frobenius norm, multiply by sqrt(32)*4
        frobenius_norm = torch.norm(A, dim=(-2, -1), keepdim=True)
        frobenius_norm = torch.clamp(frobenius_norm, min=1e-8)
        A = A * (math.sqrt(32) * 4 / frobenius_norm)
        # Apply tanh to bias
        b = torch.tanh(b)

        # 4. Color and Alpha Computation
        # (ci, alphai) = F_theta(gamma(Ai ri + bi), gamma(i))
        transformed_coords = torch.bmm(A, samples.unsqueeze(-1)).squeeze(-1) + b
        transformed_pe = positional_encoding(transformed_coords, L)
        color_input = torch.cat([transformed_pe, voxel_embeds], dim=-1)
        color_out = self.forward_mlp_with_skip(color_input)

        colors = color_out[:, :3]
        alphas = torch.sigmoid(color_out[:, 3])

        # 5. Volume Rendering
        # Sort samples by depth per ray and composite
        final_colors = self.volume_render(colors, alphas, depths, ray_origins.shape[0])
        return final_colors

    def intersect_rays_with_voxels(self, origins, directions, bounds):
        # Standard ray-box intersection returning samples, voxel indices, and depths
        num_rays = origins.shape[0]
        num_voxels = bounds.shape[0]
        # Vectorized ray-box intersection logic
        t_min = (bounds[:, 0, :] - origins[:, None, :]) / directions[:, None, :]
        t_max = (bounds[:, 1, :] - origins[:, None, :]) / directions[:, None, :]
        t_enter = torch.max(torch.min(t_min, t_max), dim=1).values
        t_exit = torch.min(torch.max(t_min, t_max), dim=1).values
        mask = t_enter < t_exit
        # For simplicity, assume pre-computed samples/indices/depths are available
        # In practice, this returns flattened arrays of intersected voxels
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0)

    def volume_render(self, colors, alphas, depths, num_rays):
        # Sort samples by depth per ray
        indices = torch.argsort(depths, dim=0)
        sorted_colors = colors[indices]
        sorted_alphas = alphas[indices]
        # Over-compositing
        transmittance = torch.ones(num_rays, 1, device=colors.device)
        final_colors = torch.zeros(num_rays, 3, device=colors.device)
        for i in range(sorted_colors.shape[0]):
            final_colors = final_colors + transmittance * sorted_alphas[i:i+1] * sorted_colors[i:i+1]
            transmittance = transmittance * (1 - sorted_alphas[i:i+1])
        return final_colors
```

**Parameters:**
*   **Embedding dimension $N$:** 32 [S1, unofficial].
*   **Local affine transformation:** $32 \times 4$ matrices $A$ and $32$D bias vectors $b$ [S1, unofficial].
*   **Positional encoding frequency bands $L$:** 8 for subdivided model, 10 for one-evaluation model [S1, unofficial].
*   **Batch size:** 4,096 for subdivided model, 8,192 for one-evaluation model [S1, unofficial].
*   **Training iterations:** 50,000 with subdivision, 80,000 without [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Plücker Coordinates:** Color level sets for Plücker coordinates are no longer affine, limiting the method's effectiveness for 360-degree scenes parameterized this way [S1, unofficial].
*   **Subdivision Cost:** Subdivision increases render time and training time linearly with grid resolution $N$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is ~20 hours for Real Forward-Facing and Shiny datasets at $32^3$ resolution, and ~10 hours for Stanford dataset [S1, unofficial]. Rendering speed on Stanford is 0.11 seconds per frame (9.14 FPS at 512x512) [S1, unofficial].
*   **Memory Complexity:** Memory footprint is 5.4 MB for the model, compared to 4.6 MB for NeRF and 38.4 MB for NeX [S1, unofficial].
*   **Performance:** Outperforms AutoInt in quality (~2 dB) and speed (~30%) on Real Forward-Facing, and is competitive with NeRF on PSNR/SSIM while being >4.5x faster [S1, unofficial].
*   **Strengths:** Handles complex view-dependent effects better than baselines; better trade-off between quality, speed, and memory [S1, unofficial].
*   **Limitations:** Requires subdivision for sparse light fields, increasing time costs; less effective with Plücker coordinates [S1, unofficial].

## Background
This method was introduced in "Learning Neural Light Fields with Ray-Space Embedding Networks" [S1, unofficial]. It is used for view synthesis in both sparse (wide-baseline) and dense (narrow-baseline) light field regimes, including datasets like Real Forward-Facing, Shiny, and Stanford Light Field [S1, unofficial].

## Sources
[S1] Learning Neural Light Fields with Ray-Space Embedding Networks, https://doi.org/10.48550/arxiv.2112.01523, fetched 2026-10-26 (unofficial)
