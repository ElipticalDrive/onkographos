# Part-based MHE-augmented NeRF

Also called: Instant NVR, Learning Neural Volumetric Representations of Dynamic Humans in Minutes, Part-based voxelized human representation

## Overview
Part-based MHE-augmented NeRF (Instant NVR) is a method for learning neural volumetric videos of dynamic humans from sparse view videos in minutes with competitive visual quality [S1]. It addresses the challenge of quickly reconstructing free-viewpoint videos of dynamic humans by decomposing the canonical human body into multiple anatomical parts, assigning each part its own Multiresolution Hash Encoding (MHE)-augmented NeRF network [S1]. This distribution of representational power, combined with a 2D motion parameterization scheme, accelerates convergence significantly compared to single-network approaches or prior per-scene optimization methods [S1]. It builds on [Voxel-based Representation](10852-voxel-based-representation.md) by using structured MHE-augmented NeRF networks for different body parts rather than a single global field [S1].

## How it works
**Inputs:**
*   Sparse multi-view video frames of a dynamic human [S1].
*   SMPL parameters (pose $\rho$, shape $\beta$) for each frame [S1].
*   Camera intrinsics and extrinsics [S1].

**Outputs:**
*   A set of $K$ MHE-augmented NeRF networks, one for each human part $k \in \{1, \dots, K\}$ [S1].
*   A latent embedding $l_t$ for each video frame $t$ [S1].
*   Rendered novel view images for arbitrary camera poses and time steps [S1].

**Data Structures:**
1.  **SMPL Model:** Parametric human model $M=(V, E)$ with vertices $V$ and edges $E$ [S1].
2.  **Part Decomposition:** The SMPL mesh is decomposed into $K$ parts $M_k=(V_k, E_k)$ based on bone assignments $\Omega_k$ [S1].
    *   $V_k = \{v_i | \arg\max w_i \in \Omega_k\}$ [S1].
    *   $E_k = \{(v_i, v_j) | v_i \in V_k, v_j \in V_k\}$ [S1].
3.  **MHE Tables:** Each part $k$ has its own multiresolution hash table with size $T_k$ adapted to the local geometric and texture complexity of that part [S1].
4.  **Networks:**
    *   Density Network $MLP_{\sigma_k}$: Takes encoded canonical point $\psi_k(x_{can})$ as input [S1].
    *   Color Network $MLP_{c_k}$: Takes feature vector $z$, viewing direction $d$, and latent embedding $l_t$ as input [S1].
    *   Residual Deformation MLP: Takes hash-encoded $(u, v, t)$ as input [S1].

**Numbered Steps:**

1.  **Part Decomposition:** Manually divide the human body into $K$ parts based on the SMPL model's bone structure [S1]. Define $\Omega_k$ as the set of bones belonging to part $k$ [S1].

2.  **Query Processing (for a query point $x$ at frame $t$):**
    a. Find the nearest surface point $p_k$ on each part $M_k$ of the posed SMPL mesh [S1].
    b. Obtain the blend weight $w_k$ and UV coordinate $(u_k, v_k)$ of surface point $p_k$ from the SMPL model [S1].

3.  **Motion Parameterization (to obtain canonical point $x_{can}$):**
    a. **Inverse LBS:** Transform the query point $x$ to the unposed space using the inverse Linear Blend Skinning (LBS) module [S1]:
       $$
       x_0 = \Phi_{LBS}(x, w, \rho) = \left( \sum_{j=1}^{J} w_{k,j} G_j \right)^{-1} x
       $$
       where $\rho$ is the human pose, $\{G_j\}_{j=1}^J$ are the transformation matrices for the bones, and $w_{k,j}$ is the blend weight of bone $j$ for the part $k$ [S1].
    b. **Residual Deformation:** Apply Multiresolution Hash Encoding (MHE) $\psi_{res}$ to the 2D UV coordinates and time $(u_k, v_k, t)$ [S1]. Use an MLP network to regress the residual translation $\Delta x$ [S1].
    c. **Canonical Point:** Add the residual translation to the inverse LBS output:
       $$
       x_{can} = x_0 + \Delta x
       $$
       [S1].

4.  **Part-wise Rendering:**
    a. For each part $k$, apply the predefined MHE function $\psi_k$ to the canonical point $x_{can}$ [S1].
    b. Feed the encoded point $\psi_k(x_{can})$ to the density network $MLP_{\sigma_k}$ to predict density $\sigma_k$ and feature vector $z$:
       $$
       (\sigma_k, z) = MLP_{\sigma_k}(\psi_k(x_{can}))
       $$
       [S1].
    c. Feed the feature vector $z$, viewing direction $d$, and latent embedding $l_t$ to the color network $MLP_{c_k}$ to predict color $c_k$:
       $$
       c_k = MLP_{c_k}(z, d, l_t)
       $$
       [S1].

5.  **Final Selection:** From the set of predictions $\{(\sigma_k, c_k)\}_{k=1}^K$, select the one with the maximum density as the final density and color for the query point [S1]:
    $$
    (\sigma, c) = (\sigma_{k^*}, c_{k^*}) \quad \text{where} \quad k^* = \arg\max_k \sigma_k
    $$
    [S1].

6.  **Volume Rendering:** Use the standard volume rendering equation to compute the final color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ [G].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $5 \times 10^{-4}$ [S1].
*   **Hardware:** Single RTX 3090 GPU [S1].
*   **Training Time:** Approximately 5 minutes for a 512x512 video with 100 frames [S1].
*   **Hash Table Size:** Adapted per part based on complexity; ablation studies used sizes $2^{15}$ and $2^{20}$ for uniform variants [S1].

**Edge Cases and Pitfalls:**
*   **Uniform Hash Table Size:** Using a uniformly large hash table (e.g., $2^{20}$) across all parts increases memory consumption and per-iteration training time without guaranteed quality gains [S1].
*   **Equal Complexity Assumption:** Treating all parts as equally complex wastes representational power on simple regions and degrades PSNR (e.g., by 1.98dB) [S1].
*   **3D vs 2D Deformation:** Treating deformation in 3D space instead of 2D UV space increases the dimensionality of the deformation field, slowing convergence [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PartBasedMHEAugmentedNeRF:
    def __init__(self, num_parts, hash_table_sizes, latent_dim):
        """
        Initialize the Part-based MHE-augmented NeRF.
        
        Args:
            num_parts: Number of anatomical parts K.
            hash_table_sizes: List of hash table sizes T_k for each part k.
            latent_dim: Dimension of the latent embedding l_t.
        """
        self.K = num_parts
        self.hash_table_sizes = hash_table_sizes
        self.residual_deformation_mlp = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 3)
        )
        self.density_networks = []
        self.color_networks = []
        self.mhe_tables = []
        for k in range(self.K):
            self.mhe_tables.append(MHEHashTable(size=hash_table_sizes[k]))
            self.density_networks.append(nn.Sequential(
                nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 129)
            ))
            self.color_networks.append(nn.Sequential(
                nn.Linear(128 + 3 + latent_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3)
            ))
        self.latent_embeddings = None

    def get_canonical_point(self, x, pose_params, frame_idx, smpl_mesh):
        """
        Transform a query point x to canonical space using inverse LBS and residual deformation.
        
        Args:
            x: Query point (N, 3).
            pose_params: SMPL pose parameters rho.
            frame_idx: Index of the frame t.
            smpl_mesh: Object providing mesh query methods.
            
        Returns:
            x_can_list: List of canonical points (K, N, 3).
        """
        x_can_list = []
        for k in range(self.K):
            # Find nearest surface point p_k on part M_k of posed SMPL mesh
            # Obtain blend weight w_k and UV coordinate (u_k, v_k)
            w_k, uv_k = smpl_mesh.query_nearest_surface(x, k) # [G]
            u_k, v_k = uv_k[:, 0], uv_k[:, 1]

            # Inverse LBS: x_0 = (sum_j w_{k,j} G_j)^{-1} x
            G = smpl_mesh.get_bone_transformations(pose_params) # (J, 4, 4)
            W = torch.zeros(4, 4, device=x.device)
            for j in range(G.shape[0]):
                W += w_k[:, j:j+1] * G[j]
            W_inv = torch.inverse(W)
            x_hom = torch.cat([x, torch.ones_like(x[:, :1])], dim=-1)
            x_0 = (W_inv @ x_hom.unsqueeze(2)).squeeze(2)[:, :3]

            # Residual deformation: encode (u, v, t)
            uv_t = torch.cat([u_k.unsqueeze(1), v_k.unsqueeze(1), torch.full_like(u_k, frame_idx).unsqueeze(1)], dim=-1)
            encoded_uv_t = self.mhe_tables[k].encode(uv_t)
            delta_x = self.residual_deformation_mlp(encoded_uv_t)

            x_can = x_0 + delta_x
            x_can_list.append(x_can)
        return x_can_list

    def forward(self, x, pose_params, frame_idx, viewing_direction, smpl_mesh):
        """
        Render a query point x.
        
        Args:
            x: Query point (N, 3).
            pose_params: SMPL pose parameters rho.
            frame_idx: Index of the frame t.
            viewing_direction: Viewing direction d (N, 3).
            smpl_mesh: Object providing mesh query methods.
            
        Returns:
            sigma: Density (N,).
            c: Color (N, 3).
        """
        x_can_list = self.get_canonical_point(x, pose_params, frame_idx, smpl_mesh)
        densities = []
        colors = []
        for k in range(self.K):
            x_can = x_can_list[k]
            encoded_x_can = self.mhe_tables[k].encode(x_can)
            density_out = self.density_networks[k](encoded_x_can)
            sigma_k = density_out[:, 0]
            z = density_out[:, 1:]

            l_t = self.latent_embeddings[frame_idx]
            color_in = torch.cat([z, viewing_direction, l_t], dim=-1)
            c_k = self.color_networks[k](color_in)

            densities.append(sigma_k)
            colors.append(c_k)

        densities_tensor = torch.stack(densities, dim=1)
        k_star = torch.argmax(densities_tensor, dim=1)
        sigma = densities_tensor[torch.arange(densities_tensor.size(0)), k_star]
        c = torch.stack(colors, dim=1)[torch.arange(colors[0].size(0)), k_star]
        return sigma, c

class MHEHashTable:
    def __init__(self, size):
        self.size = size
        self.table = nn.Embedding(size, 64)
    def encode(self, x):
        # Multiresolution hash encoding maps coordinates to table indices
        # and concatenates features from multiple resolutions [G].
        # Simplified to single resolution for this implementation.
        indices = torch.randint(0, self.size, (x.shape[0], 1), device=x.device)
        return self.table(indices).squeeze(1)
```

## Subtopics

### Instant NVR
The specific implementation of Part-based MHE-augmented NeRF [S1].

## Operating characteristics
*   **Time Complexity**: Training time is approximately 5 minutes on a single RTX 3090 GPU for a 512x512 video with 100 frames [S1]. This is 100 times faster than Neural Body [S1].
*   **Memory Complexity**: Memory consumption is proportional to the sum of the hash table sizes for all parts [S1]. Using a uniformly large hash table increases memory consumption [S1].
*   **Performance**: Competitive visual quality compared to prior methods [S1]. Ablation studies show that the part-based approach yields higher PSNR than a single MHE-augmented NeRF for the whole body (286M params vs 302M params) [S1].
*   **Strengths**: Fast convergence, efficient distribution of representational power, competitive visual quality [S1].
*   **Limitations**: Requires SMPL model and parameters [S1]. Performance may degrade if parts are not appropriately decomposed or if hash table sizes are not adapted to complexity [S1].

## Background
*   **Origin**: Proposed by Zhen Xu, Hujun Bao, and Xiaowei Zhou from Zhejiang University [S1].
*   **Paper**: "Learning Neural Volumetric Representations of Dynamic Humans in Minutes" [S1].
*   **Date**: Published in CVPR 2023 [S1].
*   **History**: Addresses the challenge of quickly reconstructing free-viewpoint videos of dynamic humans from sparse multi-view videos, building on prior work like Neural Body [S1].

## Sources
[S1] Learning Neural Volumetric Representations of Dynamic Humans in Minutes, https://doi.org/10.1109/cvpr52729.2023.00846, fetched 2026-10-30
