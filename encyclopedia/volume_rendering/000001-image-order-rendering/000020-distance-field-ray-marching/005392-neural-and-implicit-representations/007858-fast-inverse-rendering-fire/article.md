# Fast Inverse Rendering (FIRe)

Also called: FIRe

## Overview
Fast Inverse Rendering (FIRe) is a method for reconstructing 3D shapes from posed depth maps or silhouettes by replacing the computationally intensive sphere tracing step with a single neural network evaluation per ray [S1]. It achieves this by learning a Directional Distance Function (DDF) alongside a standard Signed Distance Function (SDF), allowing for real-time rendering and significantly faster optimization compared to methods like DIST that require multiple network evaluations per ray [S1].

## How it works
FIRe operates by jointly optimizing a latent code for a specific shape instance, an SDF model, and a DDF model [S1]. The SDF provides the geometric prior, while the DDF approximates the distance to the surface along specific viewing directions, enabling direct ray-surface intersection prediction without iterative marching [S1].

### Inputs and Outputs
**Inputs:**
*   Posed depth map (or silhouette mask) of the target object [S1].
*   Camera parameters (origin and direction for each pixel) [G].

**Outputs:**
*   Optimized latent code $z$ representing the shape [S1].
*   Reconstructed 3D shape (via SDF mesh extraction or DDF rendering) [S1].

### Data Structures
The method relies on two neural representations and a latent code:
1.  **Latent Code ($z$):** A vector optimized during inference to represent the specific instance of the shape [S1].
2.  **SDF Model ($f_{sdf}$):** A neural network that takes a 3D point $\mathbf{p}$ and the latent code $z$ as input, outputting the signed distance to the surface [S1]. It is conditioned on 2D feature grids [S1].
3.  **DDF Model ($f_{ddf}$):** A neural network that takes a 3D point $\mathbf{p}$ on the unit sphere (or normalized direction) and the latent code $z$ as input [S1]. It outputs two values:
    *   The distance to the surface along the direction [S1].
    *   The probability (or confidence) that the ray hits the surface [S1].
    *   The DDF is conditioned on 2D feature grids [S1].

### Parameters
*   **DDF Ray Hit Threshold:** 0.8. Used during rendering to determine if a ray hits the surface based on the DDF's probability output [S1].
*   **SDF Mesh Extraction Level-set:** $s = 0.001$. The isosurface value used to extract meshes from the learned SDF [S1].
*   **SDF Truncation Distance:** $\tau = 0.1$. SDF values greater than $0.1$ are clamped to $0.1$, and values less than $-0.1$ are clamped to $-0.1$ [S1].
*   **Training Loss Weights:**
    *   SDF loss ($w_s$): 1.0 [S1]
    *   DDF loss ($w_d$): 1.0 [S1]
    *   Ray hit loss ($w_\sigma$): 1.0 [S1]
    *   TV regularizer ($w_{tv}$): 100.0 [S1]
    *   Track-SDF regularizer ($w_{ts}$): 0.1 [S1]
    *   Latent code regularizer ($w_l$): 0.0001 [S1]
*   **Training Learning Rates:**
    *   Models: 0.0005 [S1]
    *   Latent codes: 0.001 [S1]
    *   Decay: By 2 every 750 iterations (for 3000 total) or 500 iterations (for 2000 total) [S1].
*   **Inference Loss Weights (Depth Reconstruction):**
    *   Silhouette loss ($w_S$): 1.0 [S1]
    *   Depth loss ($w_D$): 1.0 [S1]
    *   Latent regularizer ($w_l$): 0.0001 [S1]
*   **Inference Loss Weights (Silhouette Reconstruction):**
    *   Silhouette loss ($w_S$): 1.0 [S1]
    *   Depth loss ($w_D$): 0.0 [S1]
    *   Latent regularizer ($w_l$): 0.005 [S1]
*   **Inference Optimization:**
    *   Iterations: 1000 [S1]
    *   Step size: 0.001 for first 500 iterations, 0.0005 for remaining 500 [S1].

### Network Architecture Details
*   **DDF Model:**
    *   **Feature Grids:** 15 2D feature grids, each of resolution $512 \times 512$ and feature dimension 32 [S1].
    *   **MLP:** 3 blocks of fully-connected layers. Each block has 1 hidden layer of 512 dimensions [S1]. Skip connections from input to each block [S1]. ReLU activations for all layers except the last [S1].
*   **SDF Model:**
    *   Conditioned on 2D feature grids (specific resolution not detailed in the provided notes, but implied to be similar or related to the DDF setup) [S1].

### Numbered Steps

**Training Phase (Pre-training on Shape Classes):**
1.  **Data Preparation:** Load 3D shapes from a dataset (e.g., ShapeNet) [S1].
2.  **Feature Grid Initialization:** Initialize 2D feature grids for the SDF and DDF models [S1].
3.  **Forward Pass (SDF):** For a sample point $\mathbf{p}$, query the SDF model with $\mathbf{p}$ and the current latent code to get $d_{sdf}$ [S1].
4.  **Forward Pass (DDF):** For the same point $\mathbf{p}$ (normalized to unit sphere direction), query the DDF model to get distance $d_{ddf}$ and hit probability $\sigma$ [S1].
5.  **Loss Computation:**
    *   Compute SDF loss (e.g., against ground truth distances) [S1].
    *   Compute DDF loss (e.g., against ground truth distances) [S1].
    *   Compute Ray hit loss (e.g., against binary visibility) [S1].
    *   Compute Total Variation (TV) regularizer on the DDF features [S1].
    *   Compute Track-SDF regularizer (ensuring DDF predictions align with SDF) [S1].
    *   Compute Latent code regularizer [S1].
6.  **Backpropagation:** Update model weights and feature grids using the weighted sum of losses [S1].
7.  **Repeat:** Iterate for 3000 or 2000 total iterations with learning rate decay [S1].

**Inference Phase (Reconstruction from Depth Map):**
1.  **Initialization:** Initialize the latent code $z$ (e.g., randomly or from a prior). Initialize model weights from the pre-trained class-specific models [S1].
2.  **Rendering Loop (for each iteration):**
    *   For each pixel in the input depth map, define a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
    *   **DDF Evaluation:** Query the DDF model with the ray direction (normalized) and current latent code $z$ [S1].
    *   **Hit Prediction:** If the DDF's hit probability $\sigma > 0.8$, predict the surface distance $t_{pred}$ from the DDF output. Otherwise, the ray misses [S1].
    *   **Depth Comparison:** Compare the predicted depth $t_{pred}$ with the observed depth from the input map [S1].
    *   **Silhouette Comparison:** Determine if the ray should hit based on the input mask [S1].
3.  **Loss Computation:**
    *   Compute Silhouette Loss ($L_S$) between rendered silhouette and input mask [S1].
    *   Compute Depth Loss ($L_D$) between predicted depth and input depth [S1].
    *   Compute Latent Regularizer ($L_l$) on $z$ [S1].
4.  **Optimization:** Update the latent code $z$ using Adam optimizer with the specified learning rates and decay schedule [S1].
5.  **Repeat:** Iterate for 1000 steps [S1].
6.  **Mesh Extraction:** Extract the mesh from the final SDF model using the marching cubes algorithm at level-set $s = 0.001$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def sample_2d_grids(grids, direction):
    """
    Samples features from 2D feature grids given a direction vector.
    Standard bilinear interpolation is used to project direction to grid coordinates [G].
    """
    # Normalize direction to [0, 1] range for grid sampling
    coords = (direction + 1.0) / 2.0
    coords = coords.unsqueeze(1).unsqueeze(1) # Shape: (B, 1, 1, 2)
    features_list = []
    for grid in grids:
        # grid shape: (C, H, W)
        # grid_sample expects (B, C, H, W)
        grid_expanded = grid.unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(grid_expanded, coords, align_corners=True)
        features_list.append(sampled.squeeze(3).squeeze(2))
    return torch.cat(features_list, dim=-1)

class DDFModel(nn.Module):
    def __init__(self, num_grids=15, grid_res=512, feature_dim=32, hidden_dim=512):
        super().__init__()
        self.grids = nn.ParameterList([
            nn.Parameter(torch.randn(feature_dim, grid_res, grid_res))
            for _ in range(num_grids)
        ])
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(num_grids * feature_dim + hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(3)
        ])
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, direction, latent_code):
        features = sample_2d_grids(self.grids, direction)
        input_vec = torch.cat([features, latent_code], dim=-1)
        x = input_vec
        for block in self.blocks:
            x = block(x) + x
        out = self.output_layer(x)
        distance = out[..., 0]
        probability = torch.sigmoid(out[..., 1])
        return distance, probability

class SDFModel(nn.Module):
    def __init__(self):
        super().__init__()
        # SDF model structure mirrors DDF but outputs a single scalar distance
        pass

    def forward(self, point, latent_code):
        # Query SDF with 3D point and latent code
        # Feature sampling from 2D grids based on 3D point projection
        # Sources do not specify exact 3D-to-2D grid sampling logic [G].
        features = torch.zeros(latent_code.shape[0], 15 * 32)
        input_vec = torch.cat([features, latent_code], dim=-1)
        # MLP processing...
        return torch.zeros_like(input_vec[:, 0])

def fi_re_inference(depth_map, camera_origins, camera_directions, sdf_model, ddf_model, latent_code, num_iterations=1000):
    """
    Reconstructs 3D shape from depth map using FIRe.
    
    Args:
        depth_map: Tensor of shape (H, W) containing observed depths.
        camera_origins: Tensor of shape (H, W, 3) camera origins.
        camera_directions: Tensor of shape (H, W, 3) normalized ray directions.
        sdf_model: Pre-trained SDF model.
        ddf_model: Pre-trained DDF model.
        latent_code: Tensor of shape (Z,) to be optimized.
        num_iterations: Number of optimization steps.
        
    Returns:
        Optimized latent_code.
    """
    latent_code.requires_grad = True
    optimizer = optim.Adam([latent_code], lr=0.001)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)
    
    for i in range(num_iterations):
        optimizer.zero_grad()
        if i == 500:
            for param_group in optimizer.param_groups:
                param_group['lr'] = 0.0005
                
        directions_normalized = camera_directions / torch.norm(camera_directions, dim=-1, keepdim=True)
        ddf_distance, ddf_probability = ddf_model(directions_normalized, latent_code)
        
        hit_mask = ddf_probability > 0.8
        predicted_depth = torch.where(hit_mask, ddf_distance, torch.full_like(ddf_distance, float('inf')))
        
        rendered_silhouette = hit_mask.float()
        input_silhouette = (depth_map < float('inf')).float()
        silhouette_loss = nn.functional.binary_cross_entropy(rendered_silhouette, input_silhouette)
        
        valid_depth_mask = (depth_map < float('inf')) & hit_mask
        depth_loss = nn.functional.mse_loss(
            predicted_depth[valid_depth_mask], 
            depth_map[valid_depth_mask]
        ) if valid_depth_mask.sum() > 0 else torch.tensor(0.0)
        
        latent_reg = torch.norm(latent_code)
        
        w_S = 1.0
        w_D = 1.0
        w_l = 0.0001
        
        total_loss = w_S * silhouette_loss + w_D * depth_loss + w_l * latent_reg
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()
        
    return latent_code.detach()

def extract_mesh(sdf_model, latent_code, level_set=0.001, truncation=0.1):
    """
    Extracts mesh from SDF using Marching Cubes.
    """
    # Define bounding box for marching cubes
    # Query SDF on a grid
    # Clamp SDF values to [-truncation, truncation]
    # Run Marching Cubes at level_set
    pass
```

### Edge Cases and Pitfalls
*   **Missing DDF Ray Hit Predictions:** Without the DDF's hit probability predictions, the rendering becomes incomplete because the method relies on these predictions to determine ray termination, leading to poor accuracy [S1].
*   **Missing TV Regularizer:** Without the Total Variation (TV) regularizer on the DDF features, reconstructions become noisy around the surface. This results in high SDF accuracy but higher DDF error due to noisy distance predictions [S1].
*   **Track-SDF Regularizer on SDF:** If the SDF model is allowed to train with gradients from the Track-SDF regularizer, reconstructions degrade because the SDF model may incorrectly learn to place a surface at the DDF's predictions rather than learning the true geometry [S1].
*   **Missing DDF Silhouette Loss:** Without the silhouette loss for the DDF, the DDF renders become inconsistent with the SDF reconstructions. Since the DDF is used to render the SDF, this inconsistency decreases the overall reconstruction quality of the SDF [S1].
*   **Missing SDF Silhouette Losses:** Without any SDF silhouette losses, the SDF reconstructions miss structural details, leading to poor accuracy. Specifically, without foreground SDF silhouette loss, the background loss overpowers the reconstruction, causing missing regions. Without background SDF silhouette loss, the SDF reconstruction can expand beyond the true mask, also leading to poor accuracy [S1].
*   **3D Feature Grids:** Using a 3D feature grid with the same number of parameters as a 2D feature grid results in lower resolution, causing the model to perform worse and produce smoother, less detailed reconstructions [S1].
*   **Independent Latent Optimization:** Optimizing latent codes independently for SDF and DDF models leads to inaccuracies because the models cannot adapt together, causing inconsistencies between the DDF and SDF representations [S1].

## Operating characteristics
*   **Speed:** FIRe is approximately 15.5 times faster per iteration than competing methods like DIST when reconstructing 3D shapes from single-view depth images [S1]. This speedup is attributed to replacing sphere tracing (multiple network evaluations per ray) with a single DDF evaluation per ray [S1].
*   **Rendering Performance:** FIRe can render $256 \times 256$ images in real-time using just one forward pass through the DDF model [S1].
*   **Accuracy:** FIRe outperforms DIST and IF-NET in shape reconstruction accuracy across various shape classes, as measured by Chamfer distance [S1]. The improvement is attributed to the method itself rather than just the SDF model, as DIST with the same SDF model performs only marginally better than DeepSDF [S1].
*   **Memory:** The method uses 2D feature grids (e.g., $15 \times 512 \times 512 \times 32$ for DDF), which are more memory-efficient than 3D grids for the same parameter count [S1].
*   **Limitations:** 3D inconsistency is a persistent problem with directional representations, though the joint SDF/DDF approach aims to maintain view consistency [S1].

## Background
*   **Origin:** FIRe was introduced in the paper "FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions" [S1].
*   **Context:** It addresses the bottleneck in neural 3D implicit representations where rendering images requires evaluating the network multiple times per camera ray (e.g., via sphere tracing), which is computationally expensive for inverse problems like 3D reconstruction [S1].
*   **Comparison:** It is closely related to DIST [S1], which also reconstructs shapes from depth maps but requires multiple network evaluations per ray. FIRe improves upon this by introducing the DDF representation [S1].
*   **Applications:** Used for 3D shape reconstruction from depth maps, silhouettes, and videos [S1].

## Sources
[S1] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
