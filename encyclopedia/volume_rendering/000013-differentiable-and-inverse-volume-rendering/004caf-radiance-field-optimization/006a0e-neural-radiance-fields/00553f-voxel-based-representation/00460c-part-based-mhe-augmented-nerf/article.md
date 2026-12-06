# Part-based MHE-augmented NeRF

Also called: Instant NVR, Learning Neural Volumetric Representations of Dynamic Humans in Minutes, Part-based voxelized human representation

## Overview
Part-based MHE-augmented NeRF is a method for learning neural volumetric videos of dynamic humans from sparse view videos in minutes with competitive visual quality [S1]. It addresses the challenge of quickly reconstructing free-viewpoint videos of dynamic humans by decomposing the canonical human body into multiple anatomical parts, assigning each part its own Multiresolution Hash Encoding (MHE)-augmented NeRF network [S1]. This approach efficiently distributes representational power to handle varying shape and texture complexity across different body parts (e.g., face vs. torso) and accelerates training convergence compared to a single unified NeRF [S1]. It builds on [Voxel-based Representation](10852-voxel-based-representation.md) by using a structured set of voxelized NeRF networks rather than a single global field [G].

## How it works
**Inputs:**
*   Sparse multi-view video frames of a dynamic human [S1].
*   SMPL parameters for each frame: pose $\rho$, shape $\beta$, and camera extrinsics/intrinsics [S1].
*   For each query point $\mathbf{x}$ at frame $t$, the method requires finding the nearest surface point on the posed SMPL mesh [S1].

**Outputs:**
*   Density $\sigma$ and color $\mathbf{c}$ for any query point $\mathbf{x}$ in space and time $t$ [S1].
*   Rendered novel view images via volume rendering [G].

**Data Structures:**
1.  **SMPL Model:** Parametric human model $M=(V, E)$ with vertices $V$ and edges $E$ [S1]. Contains blend weights $w_i$ for each vertex $v_i$ and UV coordinates $(u_i, v_i)$ for the template mesh [S1].
2.  **Part Decomposition:** The body is divided into $K$ parts [S1]. For each part $k$, a subset of bones $\Omega_k$ is defined [S1]. The mesh for part $k$ is $M_k = (V_k, E_k)$, where $V_k = \{v_i \mid \arg\max w_i \in \Omega_k\}$ [S1].
3.  **MHE Tables:** Each part $k$ has its own multiresolution hash table with size $T_k$ adapted to the local complexity of that part [S1].
4.  **Networks:**
    *   Density Network $MLP_{\sigma_k}$: Takes encoded canonical point $\psi_k(\mathbf{x}_{can})$ as input. Outputs density $\sigma_k$ and feature vector $\mathbf{z}$ [S1].
    *   Color Network $MLP_{c_k}$: Takes feature vector $\mathbf{z}$, viewing direction $\mathbf{d}$, and latent embedding $\mathbf{l}_t$ as input. Outputs color $\mathbf{c}_k$ [S1].
    *   Residual Deformation MLP: Takes hash-encoded $(u, v, t)$ as input. Outputs residual translation $\Delta \mathbf{x}$ [S1].
5.  **Latent Embeddings:** A latent vector $\mathbf{l}_t$ for each frame $t$ to model temporally-varying appearance [S1].

**Numbered Steps:**

1.  **Part Decomposition:** Manually divide the human body into $K$ parts based on the SMPL model's blend weights [S1].

2.  **Query Processing (Per Part):** For a query point $\mathbf{x}$ at frame $t$:
    a. Find the nearest surface point $\mathbf{p}_k$ on each part $M_k$ of the posed SMPL mesh [S1].
    b. Obtain the blend weight $w_k$ and UV coordinate $(u_k, v_k)$ of surface point $\mathbf{p}_k$ from the SMPL model [S1].

3.  **Motion Parameterization (Canonical Space Mapping):**
    a. **Inverse LBS:** Transform the query point $\mathbf{x}$ to the unposed space using inverse Linear Blend Skinning (LBS) [S1]. Given pose $\rho$, blend weight $w_k$, and query point $\mathbf{x}$, the transformed point $\mathbf{x}_0$ is calculated as [S1]:
       $$
       \mathbf{x}_0 = \Phi_{LBS}(\mathbf{x}, w_k, \rho) = \left( \sum_{j=1}^{J} w_{k,j} G_j \right)^{-1} \mathbf{x}
       $$
       where $\rho$ denotes the human pose, $\{G_j\}_{j=1}^J$ are the transformation matrices for the bones, and $w_{k,j}$ is the weight of bone $j$ for the part [S1].
    b. **Residual Deformation:** Apply Multiresolution Hash Encoding (MHE) $\psi_{res}$ to the 2D UV coordinates and time $(u_k, v_k, t)$ [S1]. Feed the encoded point to the residual deformation MLP to regress the residual translation $\Delta \mathbf{x}$ [S1].
    c. **Canonical Point:** Add the residual translation to the inverse LBS output to obtain the canonical point $\mathbf{x}_{can}$ [S1]:
       $$
       \mathbf{x}_{can} = \mathbf{x}_0 + \Delta \mathbf{x}
       $$
       [S1]

4.  **Density and Color Prediction (Per Part):**
    a. Predefine the MHE function $\psi_k$ for part $k$ [S1]. Apply $\psi_k$ to the canonical point $\mathbf{x}_{can}$ to get the encoded point [S1].
    b. Feed $\psi_k(\mathbf{x}_{can})$ to the density network $MLP_{\sigma_k}$ to predict density $\sigma_k$ and feature vector $\mathbf{z}$ [S1]:
       $$
       (\sigma_k, \mathbf{z}) = MLP_{\sigma_k}(\psi_k(\mathbf{x}_{can}))
       $$
       [S1]
    c. Feed $\mathbf{z}$, viewing direction $\mathbf{d}$, and latent embedding $\mathbf{l}_t$ to the color network $MLP_{c_k}$ to predict color $\mathbf{c}_k$ [S1]:
       $$
       \mathbf{c}_k = MLP_{c_k}(\mathbf{z}, \mathbf{d}, \mathbf{l}_t)
       $$
       [S1]

5.  **Final Selection:** From the set of predictions $\{(\sigma_k, \mathbf{c}_k)\}_{k=1}^K$ for all $K$ parts, select the one with the maximum density as the final density and color for the query point [S1]:
    $$
    (\sigma, \mathbf{c}) = (\sigma_{k^*}, \mathbf{c}_{k^*}), \quad \text{where } k^* = \arg\max_k \sigma_k
    $$
    [S1]

6.  **Rendering:** Use the standard volume rendering equation [44-radiance-field-optimization.md] to compute the pixel color from the sampled points along the ray [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MHE:
    """Multiresolution hash encoding [G]."""
    def __init__(self, num_levels, level_dim, resolution):
        self.num_levels = num_levels
        self.level_dim = level_dim
        self.resolutions = [resolution * (2**i) for i in range(num_levels)]
        self.embeddings = nn.ModuleList([
            nn.Embedding(res * res * res, level_dim) for res in self.resolutions
        ])

    def forward(self, coords):
        features = []
        for i, emb in enumerate(self.embeddings):
            scaled = coords * self.resolutions[i]
            grid = torch.floor(scaled).long() % self.resolutions[i]
            idx = grid[:, 0] * (self.resolutions[i]**2) + grid[:, 1] * self.resolutions[i] + grid[:, 2]
            features.append(emb(idx))
        return torch.cat(features, dim=-1)

class PartBasedMHENeRF:
    def __init__(self, num_parts, hash_sizes, mhe_levels, mhe_dim, mhe_res, latent_dim):
        self.K = num_parts
        self.latent_embeddings = nn.Embedding(100, latent_dim)
        self.parts = []
        for k in range(num_parts):
            self.parts.append({
                'mhe': MHE(mhe_levels, mhe_dim, mhe_res),
                'density_net': nn.Sequential(nn.Linear(mhe_dim, 256), nn.ReLU(), nn.Linear(256, 1)),
                'feature_net': nn.Sequential(nn.Linear(mhe_dim, 256), nn.ReLU(), nn.Linear(256, 256)),
                'color_net': nn.Sequential(nn.Linear(256 + 3 + latent_dim, 256), nn.ReLU(), nn.Linear(256, 3)),
                'res_mhe': MHE(mhe_levels, mhe_dim, mhe_res),
                'res_net': nn.Sequential(nn.Linear(mhe_dim, 256), nn.ReLU(), nn.Linear(256, 3))
            })

    def inverse_lbs(self, x, w, pose_matrices):
        # x: (N, 3), w: (N, J), pose_matrices: (J, 4, 4)
        T = torch.zeros(x.shape[0], 4, 4, device=x.device)
        for j in range(pose_matrices.shape[0]):
            T += w[:, j:j+1] * pose_matrices[j]
        T_inv = torch.inverse(T)
        x_hom = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
        return (T_inv @ x_hom.unsqueeze(-1)).squeeze(-1)[:, :3]

    def _nearest_surface(self, query_points, mesh_vertices, mesh_uv, mesh_weights):
        # Standard nearest-neighbor search on mesh vertices [G]
        # Returns blend weights and UV coordinates for the nearest vertices
        dists = torch.cdist(query_points, mesh_vertices)
        nearest_idx = torch.argmin(dists, dim=1)
        return mesh_weights[nearest_idx], mesh_uv[nearest_idx]

    def forward(self, query_points, frame_indices, poses, view_directions, part_meshes, smpl_data):
        densities = []
        colors = []
        for k in range(self.K):
            part = self.parts[k]
            # Find nearest surface point on part k's mesh
            blend_weights, uvs = self._nearest_surface(query_points, part_meshes[k]['vertices'], smpl_data[k]['uv'], smpl_data[k]['weights'])

            # Inverse LBS
            x0 = self.inverse_lbs(query_points, blend_weights, poses)

            # Residual Deformation
            t_coords = (frame_indices.float() / 100.0).unsqueeze(1)
            res_encoded = part['res_mhe'](torch.cat([uvs, t_coords], dim=1))
            delta_x = part['res_net'](res_encoded)
            x_can = x0 + delta_x

            # Density & Feature
            encoded_x = part['mhe'](x_can)
            sigma_k = part['density_net'](encoded_x).squeeze(-1)
            z = part['feature_net'](encoded_x)

            # Color
            latent = self.latent_embeddings(frame_indices)
            c_k = part['color_net'](torch.cat([z, view_directions, latent], dim=1))

            densities.append(sigma_k)
            colors.append(c_k)

        densities_stack = torch.stack(densities, dim=1)
        k_star = torch.argmax(densities_stack, dim=1)
        final_densities = densities_stack.gather(1, k_star.unsqueeze(1)).squeeze(1)
        colors_stack = torch.stack(colors, dim=1)
        final_colors = colors_stack.gather(1, k_star.unsqueeze(1).unsqueeze(2).expand(-1, -1, 3)).squeeze(1)
        return final_densities, final_colors
```

**Parameters:**
*   **Hash Table Size:** Adapted per part based on complexity [S1]. Uniformly large tables (e.g., $2^{20}$) increase memory and training time without quality gains [S1].
*   **Learning Rate:** $5 \times 10^{-4}$ (Adam optimizer) [S1].
*   **Training Time:** Approximately 5 minutes on a single RTX 3090 GPU for a 512x512 video with 100 frames [S1].

**Edge Cases and Pitfalls:**
*   **Uniform Hash Table Size:** Using a uniformly large hash table across all parts increases memory consumption and per-iteration training time without guaranteed quality gains [S1].
*   **Equal Complexity Assumption:** Treating all parts as equally complex wastes representational power on simple regions and degrades PSNR (e.g., by 1.98dB) [S1].
*   **Motion Parameterization:** Human motion occurs around a surface; points near the surface projected to neighboring regions on a parametric model have similar motion behavior [S1]. Ignoring this 2D structure (e.g., using 3D coordinates) reduces convergence rate [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to prior methods [S1]. It is approximately 100 times faster than Neural Body [58], which typically requires more than 10 hours of training [S1].
*   **Memory Complexity:** Memory usage is optimized by adapting hash table sizes per part [S1]. Uniformly large tables increase memory consumption [S1].
*   **Measured Performance:** On the ZJU-MoCap dataset, the method achieves competitive PSNR [S1]. Ablation studies show that the part-based approach (286M params) yields higher PSNR than a single MHE-augmented NeRF (302M params) [S1]. Removing the UV-based residual deformation reduces PSNR from 32.09dB to 31.40dB [S1].
*   **Strengths:** Fast convergence (minutes vs. hours), efficient distribution of representational power, competitive visual quality [S1].
*   **Limitations:** Requires SMPL parameters and sparse multi-view videos [S1].

## Background
*   **Origin:** Proposed by Zhen Xu, Hujun Bao, and Xiaowei Zhou from Zhejiang University [S1].
*   **Paper:** "Learning Neural Volumetric Representations of Dynamic Humans in Minutes" (CVPR 2023) [S1].
*   **History:** Addresses the limitation of per-scene optimization methods that require hours of training [S1]. Builds on Neural Body [58] and generalizable NeRF models [34, 99] but focuses on rapid per-scene optimization without sacrificing fidelity [S1].
*   **Usage:** Used for creating volumetric videos of human performers for immersive telepresence, video games, and movie production [S1].

## Sources
[S1] Learning Neural Volumetric Representations of Dynamic Humans in Minutes, https://doi.org/10.1109/cvpr52729.2023.00846, fetched 2026-10-30
