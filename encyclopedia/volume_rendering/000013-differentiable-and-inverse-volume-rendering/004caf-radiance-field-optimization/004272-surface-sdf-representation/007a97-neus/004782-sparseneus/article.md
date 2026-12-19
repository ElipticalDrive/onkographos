# SparseNeus

Also called: SparseNeuS

## Overview
SparseNeuS is a neural rendering-based method for surface reconstruction from multi-view images that generalizes to new scenes and works with sparse inputs (as few as 2 or 3 images) [S2]. It improves upon [NeuS](6060-neus.md) by introducing a geometry encoding volume with learnable image features as a hybrid representation, allowing it to recover surfaces in a coarse-to-fine manner without requiring dense views or time-consuming per-scene optimization from scratch [S1, S2]. Unlike [NeuS](6060-neus.md), which suffers from distorted and incomplete geometry with only three images due to radiance ambiguity, SparseNeuS produces high-quality, complete meshes by leveraging generalizable priors learned from image features [S2].

## How it works
The pipeline consists of three parts: Geometry reasoning, Appearance prediction, and Per-scene fine-tuning [S2].

### Inputs and Outputs
**Inputs:**
*   $N$ input images $\{I_i\}_{i=0}^{N-1}$ (typically $N=3$) [S2].
*   Camera parameters for each input image [S2].
*   A bounding box covering the region of interest, defined in the camera coordinate system of the centered input image and gridded into regular voxels [S2].

**Outputs:**
*   A Signed Distance Function (SDF) field representing the surface geometry [S2].
*   Synthesized views of the scene [S2].

### Data Structures
1.  **Geometry Encoding Volume ($M$):** A 3D sparse convolutional volume implemented with a U-Net-like architecture using `torchsparse` [S2].
    *   **Coarse Volume:** Resolution $96 \times 96 \times 96$ [S2].
    *   **Fine Volume:** Resolution $192 \times 192 \times 192$ [S2].
2.  **Cost Volume ($B$):** A 3D volume where each voxel $v$ stores the variance of projected features [S2].
3.  **Feature Maps ($F_i$):** 2D feature maps extracted from input images $I_i$ using a Feature Pyramid Network [S2].
4.  **SDF Prediction Network ($f_\theta$):** An MLP that takes the combination of positional encoding $\operatorname{PE}(q)$ and interpolated features $M(q)$ as input to predict SDF values [S2].

### Steps

#### 1. Geometry Reasoning
This stage constructs cascaded geometry encoding volumes to recover surfaces in a coarse-to-fine manner [S2].

1.  **Feature Extraction:** Extract 2D feature maps $\{F_i\}_{i=0}^{N-1}$ from the input images $\{I_i\}_{i=0}^{N-1}$ using a Feature Pyramid Network [S2].
2.  **Projection:** For each vertex $v$ of the bounding box, project it to each feature map $F_i$ using the camera parameters of image $I_i$ [S2]. Let $\pi_i(v)$ denote the projected pixel location [S2]. Obtain the features $F_i(v) = F_i(\pi_i(v))$ by interpolation [S2].
3.  **Cost Volume Construction:** Calculate the variance of all projected features for each vertex $v$ to build the cost volume $B$:
    $$ B(v) = \operatorname{Var}\left( \{F_i(v)\}_{i=0}^{N-1} \right) $$
    where $\operatorname{Var}$ computes the variance across the $N$ feature vectors [S2].
4.  **Geometry Encoding Volume Generation:** Apply a sparse 3D CNN $\Psi$ to the cost volume $B$ to obtain the geometry encoding volume $M$:
    $$ M = \Psi(B) $$
    [S2].
5.  **Surface Extraction (Coarse):** For an arbitrary 3D location $q$, apply positional encoding $\operatorname{PE}$ to its 3D coordinates [S2]. Interpolate the features from the coarse geometry encoding volume $M_{\text{coarse}}(q)$ [S2]. Combine $\operatorname{PE}(q)$ and $M_{\text{coarse}}(q)$ and pass them through the coarse SDF prediction network $f_{\theta, \text{coarse}}$ to predict the SDF $s(q)$ [S2].
6.  **Surface Extraction (Fine):** Use the coarse geometry to guide the fine level [S2]. Interpolate features from the fine geometry encoding volume $M_{\text{fine}}(q)$ [S2]. Combine $\operatorname{PE}(q)$ and $M_{\text{fine}}(q)$ and pass them through the fine SDF prediction network $f_{\theta, \text{fine}}$ to predict the refined SDF $s(q)$ [S2].

#### 2. Appearance Prediction
This stage predicts colors and renders synthesized views [S2].

1.  **Color Blending:** Use a multi-scale color blending module to predict colors by aggregating information from the input images [S2]. The module uses a patch-based blending strategy with a patch size of $5 \times 5$ [S2].
2.  **Volume Rendering:** Combine the estimated geometry (SDF) with the predicted colors to render synthesized views using volume rendering [S2]. The rendering loss is minimized between the rendered view and the ground truth view [S2].

#### 3. Per-Scene Fine-Tuning
This stage improves the obtained geometry with fine-grained details [S2].

1.  **Consistency-Aware Loss:** Introduce a consistency-aware fine-tuning scheme to control inconsistent regions caused by occlusion and noise [S2]. The loss function includes a rendering loss and a consistency term that encourages consistent SDF values for points behind visible surfaces [S2].
2.  **Optimization:** Optimize the model using the same $N$ input images without adding new images [S2]. The optimization runs for 10k iterations [S2].
3.  **SDF Rescaling:** Use a hyperparameter $\tau$ to rescale the SDF value of sampled points behind visible surfaces [S2]. This encourages SDF values to be far from 0, avoiding uncontrollable free surfaces when extracting the 0-level set [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseNeuS:
    def __init__(self, N, coarse_res=96, fine_res=192, patch_size=5):
        self.N = N
        self.coarse_res = coarse_res
        self.fine_res = fine_res
        self.patch_size = patch_size
        
        # 2D feature extraction network (Feature Pyramid Network) [S2]
        self.feature_extractor = nn.Sequential(...) # [G]
        
        # Sparse 3D CNN (U-Net-like architecture) [S2]
        self.sparse_cnn = nn.Sequential(...) # [G]
        
        # SDF prediction MLPs
        self.sdf_coarse = nn.Sequential(...) # [G]
        self.sdf_fine = nn.Sequential(...) # [G]
        
        # Multi-scale color blending module [S2]
        self.color_blender = nn.Sequential(...) # [G]
        
        # Hyperparameter for SDF rescaling behind visible surfaces [S2]
        self.tau = None  # Value not specified in sources

    def extract_features(self, images):
        # images: (N, C, H, W)
        return self.feature_extractor(images) # [G]

    def project_and_interpolate(self, vertices, feature_maps, camera_params):
        # vertices: (V, 3)
        # feature_maps: list of (N, C, H, W)
        # camera_params: list of projection matrices
        projected_features = []
        for i in range(self.N):
            # Project 3D vertices to 2D pixel coordinates [G]
            pixel_coords = self._project_to_pixel(vertices, camera_params[i])
            # Normalize to [-1, 1] for grid_sample [G]
            pixel_coords_norm = self._normalize_pixel_coords(pixel_coords, feature_maps[i].shape[2:])
            # Interpolate features Fi(v) = Fi(πi(v)) [S2]
            feat = F.grid_sample(feature_maps[i].unsqueeze(0), pixel_coords_norm.unsqueeze(0).unsqueeze(0), mode='bilinear', align_corners=False).squeeze(0).squeeze(1)
            projected_features.append(feat)
        return torch.stack(projected_features, dim=1)  # (V, N, C)

    def build_cost_volume(self, projected_features):
        # Compute variance across the N dimension [S2]
        return torch.var(projected_features, dim=1, keepdim=True)  # (V, 1, C)

    def build_geometry_volume(self, cost_volume):
        # Apply sparse 3D CNN Ψ [S2]
        return self.sparse_cnn(cost_volume)  # (V, C_out)

    def predict_sdf(self, vertices, geometry_volume):
        # Interpolate features M(q) at query points q [S2]
        features = self._trilinear_interpolate(geometry_volume, vertices)
        # Positional encoding PE(q) [S2]
        pe = self._positional_encoding(vertices)
        # Combine PE(q) and M(q) as input to MLP fθ [S2]
        input_tensor = torch.cat([pe, features], dim=-1)
        return self.sdf_network(input_tensor)

    def _project_to_pixel(self, vertices, camera_params):
        # Standard perspective projection [G]
        pass

    def _normalize_pixel_coords(self, coords, img_size):
        # Standard normalization [G]
        pass

    def _trilinear_interpolate(self, volume, points):
        # Standard trilinear interpolation [G]
        pass

    def _positional_encoding(self, x):
        # Standard positional encoding [G]
        pass

    def render(self, rays, sdf, colors):
        # Volume rendering with SDF-based opacity [S2]
        # Alpha derived from SDF truncation [G]
        pass

    def train_generic(self, images, camera_params):
        # Stage 1: Coarse level (150k iterations) [S2]
        feature_maps = self.extract_features(images)
        vertices_coarse = self._get_voxel_grid(self.coarse_res)
        proj_feats_coarse = self.project_and_interpolate(vertices_coarse, feature_maps, camera_params)
        cost_vol_coarse = self.build_cost_volume(proj_feats_coarse)
        M_coarse = self.build_geometry_volume(cost_vol_coarse)
        
        for _ in range(150000):
            points = self._sample_points(vertices_coarse)
            sdf = self.predict_sdf(points, M_coarse)
            colors = self.color_blender(points, feature_maps, camera_params)
            loss = self._rendering_loss(sdf, colors, images, camera_params)
            loss.backward()
            self.sdf_coarse.step()

        # Stage 2: Fine level (150k iterations), coarse fixed [S2]
        vertices_fine = self._get_voxel_grid(self.fine_res)
        proj_feats_fine = self.project_and_interpolate(vertices_fine, feature_maps, camera_params)
        cost_vol_fine = self.build_cost_volume(proj_feats_fine)
        M_fine = self.build_geometry_volume(cost_vol_fine)
        
        for _ in range(150000):
            points = self._sample_points(vertices_fine)
            sdf = self.predict_sdf(points, M_fine)
            colors = self.color_blender(points, feature_maps, camera_params)
            loss = self._rendering_loss(sdf, colors, images, camera_params)
            loss.backward()
            self.sdf_fine.step()

    def fine_tune(self, images, camera_params):
        # Per-scene fine-tuning (10k iterations) [S2]
        for _ in range(10000):
            points = self._sample_points()
            sdf = self.predict_sdf(points, M_fine)
            colors = self.color_blender(points, feature_maps, camera_params)
            # Consistency-aware loss with τ rescaling [S2]
            loss = self._consistency_aware_loss(sdf, colors, images, camera_params, self.tau)
            loss.backward()
            self.sdf_fine.step()
```

### Parameters
*   $N$: Number of input images. Typically 2 or 3 [S2].
*   $\Psi$: Sparse 3D CNN used to aggregate the cost volume [S2].
*   $\tau$: Hyperparameter to rescale the SDF value of sampled points behind visible surfaces. Value: Not specified in the sources [S2].
*   `batch_size`: Number of rays processed per training iteration. Value: 512 [S2].
*   `coarse_volume_resolution`: 3D grid resolution for the coarse geometry encoding volume. Value: $96 \times 96 \times 96$ [S2].
*   `fine_volume_resolution`: 3D grid resolution for the fine geometry encoding volume. Value: $192 \times 192 \times 192$ [S2].
*   `patch_size`: Spatial size of patches used in the patch-based blending strategy. Value: $5 \times 5$ [S2].
*   `coarse_training_iterations`: Number of iterations for the first training stage. Value: 150k [S2].
*   `fine_training_iterations`: Number of iterations for the second training stage. Value: 150k [S2].
*   `fine_tuning_iterations`: Number of iterations for per-scene fine-tuning. Value: 10k [S2].
*   `fine_tuning_time`: Approximate wall-clock time for 10k iteration fine-tuning. Value: 20 mins [S2].

### Edge Cases and Pitfalls
*   **Radiance Ambiguity:** With sparse views (e.g., 3 images), radiance ambiguity can cause distorted and incomplete geometry in methods like [NeuS](6060-neus.md) and [MVSNerf](9325-hame-nerf.md) [S2].
*   **Weak Textures:** Conventional MVS methods like COLMAP fail with weak textures [S2].
*   **Background Handling:** DTU dataset images contain large black backgrounds and considerable noise, which are handled via a simple threshold prior [S2].
*   **Per-Scene Optimization Requirements:** Unlike [IDR](6060-neus.md), SparseNeuS does not require extra object masks for per-scene optimization [S2]. Unlike [MVSNerf](9325-hame-nerf.md), SparseNeuS successfully fine-tunes with only three input images, whereas MVSNerf fails under the same condition [S2].

## Subtopics

### [SparseNeuS Per-Scene Fine-Tuning](18088-sparseneus-per-scene-fine-tuning.md)
A stage that further improves the obtained geometry with fine-grained details using a consistency-aware fine-tuning scheme. It optimizes the model using the same input images without adding new ones, running for 10k iterations.

## Operating characteristics
*   **Time Complexity:** The generic model training involves two stages of 150k iterations each [S2]. Per-scene fine-tuning takes 10k iterations, approximately 20 minutes [S2].
*   **Memory Complexity:** Uses sparse 3D CNNs with resolutions $96 \times 96 \times 96$ and $192 \times 192 \times 192$ [S2].
*   **Performance:** Outperforms state-of-the-art methods (PixelNeRF, IBRNet, MVSNerf, IDR, NeuS, VolSDF, UniSurf, COLMAP) on DTU and BlendedMVS datasets with 3 input images [S2].
*   **Strengths:** Generalizes to new scenes, works with sparse views (2-3 images), produces high-quality complete meshes, avoids radiance ambiguity issues of [NeuS](6060-neus.md) and [MVSNerf](9325-hame-nerf.md), does not require object masks [S2].
*   **Limitations:** Requires known camera parameters [S2]. Performance depends on the quality of the 2D feature extraction network [S2].
*   **When to Use:** When only sparse multi-view images are available and generalization to new scenes is required [S2].
*   **When Not to Use:** When camera parameters are unknown [S2].

## Background
SparseNeuS was introduced by Xiaoxiao Long, Cheng Lin, Peng Wang, Taku Komura, and Wenping Wang from The University of Hong Kong, Tencent Games, and Texas A&M University [S2]. It was published on arXiv on 2 Aug 2022 [S2]. The method was trained on 75 non-overlapping scenes from the DTU dataset and tested on 15 DTU scenes and 7 challenging scenes from the BlendedMVS dataset [S2]. It addresses the limitations of existing neural reconstruction approaches that heavily depend on dense views and require time-consuming per-scene optimization, lacking generalization [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
