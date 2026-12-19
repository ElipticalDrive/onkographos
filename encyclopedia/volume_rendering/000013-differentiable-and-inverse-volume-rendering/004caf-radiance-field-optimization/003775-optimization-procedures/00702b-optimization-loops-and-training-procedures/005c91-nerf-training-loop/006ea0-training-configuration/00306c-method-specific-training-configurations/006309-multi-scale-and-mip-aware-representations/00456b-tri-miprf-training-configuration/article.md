# Tri-MipRF Training Configuration
Also called: Tri-MipRF Training
## Overview
Tri-MipRF Training optimizes a tri-plane based radiance field representation to achieve anti-aliased novel view synthesis by explicitly modeling multi-scale features [S1]. It distinguishes itself from standard NeRF training by scaling the photometric loss by the pixel footprint area, following MipNeRF's area loss formulation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Calibrated multi-view 2D images and corresponding camera poses [S1].
*   **Outputs:** Optimized Tri-Mip encoding parameters (mipmap textures) and a small MLP mapping features to volume density ($\sigma$) and color ($\mathbf{c}$) [S1].

**Data Structures:**
*   **Tri-Mip Encoding ($M$):** A set of tri-planes (XY, YZ, XZ) organized as mipmaps [S1].
    *   Base level ($M_{l0}$) dimensions: Height $H=512$, Width $W=512$, Channels $C=16$ [S1].
    *   Higher levels are generated via standard downsampling of the base level [G].
*   **MLP:** A small multi-layer perceptron that maps concatenated features from the tri-planes to $\sigma$ and $\mathbf{c}$ [G].

**Numbered Steps:**
1.  **Ray Sampling:** Generate rays from camera poses and sample points along them [G].
2.  **Tri-Mip Query:** Project each sampled point onto the three planes (XY, YZ, XZ) and sample features using the `nvdiffrast` library for efficient, differentiable texture sampling [S1].
3.  **Feature Aggregation:** Concatenate the sampled features from the three planes [G].
4.  **Network Evaluation:** Pass aggregated features through the MLP to predict density $\sigma$ and color $\mathbf{c}$ [S1].
5.  **Volume Rendering:** Integrate $\sigma$ and $\mathbf{c}$ along the ray using differentiable volume rendering to produce predicted pixel color $\hat{C}$ [G].
6.  **Loss Calculation:** Compute the Area Loss ($L_{area}$) by scaling the pixel-wise photometric loss by the area of the pixel's footprint on the image plane [S1].
    $$ L_{area} = \sum_{p} A_p \cdot L(\hat{C}_p, C_{gt, p}) $$
    Where $A_p$ is the footprint area of pixel $p$, and $L$ is a photometric loss (e.g., L1 or L2) [S1].
7.  **Optimization:** Update parameters using the AdamW optimizer [S1].

**Parameters:**
*   **Optimizer:** AdamW [S1].
*   **Weight Decay:** $1 \times 10^{-5}$ [S1].
*   **Learning Rate (MLP):** $2 \times 10^{-3}$ [S1].
*   **Learning Rate (Tri-Mip Encoding):** $2 \times 10^{-2}$ (scaled up 10$\times$ relative to the MLP) [S1].
*   **Iterations:** 25,000 [S1].
*   **LR Schedule:** MultiStepLR [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
trip_mip = torch.zeros(3, num_levels, 512, 512, 16)  # Base level M_l0 [S1]
mlp = SmallMLP()
optimizer = AdamW([{'params': trip_mip, 'lr': 2e-2}, 
                   {'params': mlp.parameters(), 'lr': 2e-3}], 
                  weight_decay=1e-5)  # [S1]
scheduler = MultiStepLR(optimizer, milestones=[...], gamma=0.1)  # Milestones not given in sources [G]

for iteration in range(25000):  # [S1]
    # 1. Sample rays and points
    rays, points = sample_rays(camera_poses)
    
    # 2. Query Tri-Mip Encoding (differentiable texture sampling) [S1]
    f_xy = sample_texture(trip_mip[0], points.xy)
    f_yz = sample_texture(trip_mip[1], points.yz)
    f_xz = sample_texture(trip_mip[2], points.xz)
    features = torch.cat([f_xy, f_yz, f_xz], dim=-1)
    
    # 3. Evaluate MLP
    sigma, color = mlp(features)
    
    # 4. Volume Rendering (standard alpha compositing) [G]
    rendered_color = volume_render(points, sigma, color, rays)
    
    # 5. Compute Area Loss (scale photometric loss by footprint area) [S1]
    pixel_loss = torch.abs(rendered_color - ground_truth_images)
    loss = torch.sum(pixel_loss * footprint_areas)
    
    # 6. Backpropagate and Update
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
```

**Edge Cases and Pitfalls:**
*   **Precision:** The mipmap query relies on `nvdiffrast` for differentiable texture sampling; ensure this library is correctly integrated for gradient flow [S1].
*   **Degenerate Input:** If ray footprints are extremely small or large, ensure the mipmap level selection logic handles edge cases to avoid sampling from uninitialized or overly blurred levels [G].

## Subtopics

### [LoD-NeuS](23284-lod-neus.md)
LoD-NeuS is a neural implicit surface reconstruction method that encodes features with a continuous level of detail (LoD) from a tri-plane-based representation to adaptively reconstruct high-fidelity geometry and address aliasing concerns. It builds on Tri-MipRF Training Configuration by introducing multi-scale tri-plane position encoding and multi-convolved featurization to approximate ray integrals within a cone, distinguishing itself from standard NeuS by reducing MLP queries while maintaining high-frequency detail.

## Operating characteristics
*   **Time Complexity:** Depends on the number of sampled points and the cost of tri-plane queries. The use of `tiny-cuda-nn` and `nvdiffrast` optimizes the mipmap query process, making it efficient compared to dense MLP evaluations for high-frequency details [S1].
*   **Memory Complexity:** The base mipmap size is $512 \times 512 \times 16$ per plane. With three planes, the memory footprint is compact relative to dense voxel grids or large hash tables [S1].
*   **Measured Performance:** Evaluated on the multi-scale Blender dataset (downscaled by factors of 2, 4, 8) to probe reconstruction accuracy and anti-aliasing [S1].
*   **Strengths:** Effective anti-aliasing in multi-resolution scenes; compact representation; efficient rendering via optimized texture sampling libraries [S1].
*   **Limitations:** Requires calibrated multi-view images [S1].
*   **When to Use:** When anti-aliasing is critical and the scene contains significant multi-scale details; when computational efficiency for high-frequency rendering is needed [S1].

## Background
Tri-MipRF was introduced in the paper "Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields" [S1]. The method was designed to address aliasing issues in neural radiance fields when rendering scenes at varying resolutions [S1].

## Sources
[S1] Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01811, fetched 2026-10-26
