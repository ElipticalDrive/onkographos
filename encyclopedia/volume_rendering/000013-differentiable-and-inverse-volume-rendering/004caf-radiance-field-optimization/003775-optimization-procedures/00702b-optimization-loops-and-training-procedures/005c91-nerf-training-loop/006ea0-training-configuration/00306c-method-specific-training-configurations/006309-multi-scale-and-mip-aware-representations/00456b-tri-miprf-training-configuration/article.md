# Tri-MipRF Training Configuration
Also called: Tri-MipRF Training
## Overview
Tri-MipRF Training is the optimization procedure for the Tri-MipRF representation, which uses three orthogonal tri-planes with multi-scale mipmap encoding to achieve anti-aliased neural radiance field reconstruction [S1]. It distinguishes itself from standard NeRF training by explicitly scaling the photometric loss by the pixel footprint area ("area loss") and using a specialized learning rate schedule that accelerates the tri-plane encoding parameters relative to the MLP, leveraging efficient GPU-based mipmap queries via nvdiffrast [S1].
## How it works
**Inputs and Outputs:**
- Inputs: Calibrated multi-view 2D images, camera poses, and intrinsic parameters [S1].
- Outputs: Optimized tri-plane mipmap tensors ($M_{l0}$) and MLP weights [S1].

**Data Structures:**
- **Tri-Mip Encoding ($M$):** Three orthogonal planes [S1]. The base level ($l0$) of each mipmap is a tensor with dimensions $H \times W \times C$ [S1].
  - Base shape ($M_{l0}$): $H=512$, $W=512$, $C=16$ [S1].
  - Mipmap levels are generated via downsampling for multi-scale queries [G].
- **MLP:** A small multi-layer perceptron that decodes features from the sampled tri-plane values into color and density [S1].

**Numbered Steps:**
1. **Initialization:** Initialize the base tri-plane mipmap $M_{l0}$ with shape $512 \times 512 \times 16$ [S1]. Initialize the MLP weights randomly [G].
2. **Optimizer Setup:** Configure the AdamW optimizer [S1].
   - Global learning rate: $\eta = 2 \times 10^{-3}$ [S1].
   - Weight decay: $\lambda = 1 \times 10^{-5}$ [S1].
   - Learning rate schedule: MultiStepLR [S1].
3. **Learning Rate Scaling:** Set the learning rate for the Tri-Mip encoding parameters to $10 \times \eta$ (i.e., $2 \times 10^{-2}$), while keeping the MLP learning rate at $\eta$ [S1]. This is because the Tri-Mip parameters directly represent the scene geometry/appearance, whereas the MLP acts as a decoder [S1].
4. **Rendering Loop (per iteration):**
   a. Sample rays from the input images [G].
   b. Query the Tri-Mip encoding at ray positions. Use a differentiable mipmap texture sampling function to perform multi-scale filtering required for anti-aliasing [S1].
   c. Pass the sampled features through the MLP to predict volume density and color [S1].
   d. Render the pixel color by integrating along the ray using standard differentiable volume rendering [G].
5. **Loss Calculation:** Compute the photometric loss between the rendered pixel color and the ground truth image color [S1]. Scale this loss by the area of the pixel's footprint on the image plane to form the "area loss" $L_{area}$ [S1]. This follows the MipNeRF approach to account for the cone of rays passing through a pixel [S1].
6. **Backpropagation and Update:** Compute gradients and update parameters using the AdamW optimizer [S1].
7. **Iteration:** Repeat steps 4-6 for 25,000 iterations [S1].

**Parameters:**
- Base mipmap shape: $512 \times 512 \times 16$ [S1].
- Total iterations: 25,000 [S1].
- AdamW weight decay: $1 \times 10^{-5}$ [S1].
- Base learning rate: $2 \times 10^{-3}$ [S1].
- Tri-Mip LR multiplier: $10\times$ [S1].

**Edge Cases and Pitfalls:**
- **Mipmap Query Efficiency:** Standard texture sampling is not differentiable or efficient for this specific use case [G]. The implementation relies on the nvdiffrast library for optimized, differentiable mipmap queries [S1].
- **Precision:** The compact representation ($512 \times 512 \times 16$) is chosen empirically to balance detail and memory [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class TriMipRF:
    def __init__(self, h=512, w=512, c=16):
        # Initialize base tri-plane mipmap M_l0
        # Shape: [3, h, w, c] for 3 orthogonal planes
        self.M_l0 = nn.Parameter(torch.randn(3, h, w, c))
        
        # Initialize small MLP
        self.mlp = nn.Sequential(
            nn.Linear(c, 64),
            nn.ReLU(),
            nn.Linear(64, 4) # 3 for color, 1 for density
        )
        
        # Optimizer setup
        # Separate parameter groups for different learning rates
        params = [
            {'params': self.M_l0.parameters(), 'lr': 2e-2}, # 10x LR for Tri-Mip
            {'params': self.mlp.parameters(), 'lr': 2e-3}   # Base LR for MLP
        ]
        self.optimizer = optim.AdamW(params, weight_decay=1e-5)
        # Typical milestones not specified in sources [G]
        self.scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=[10000, 15000, 20000], gamma=0.1)

    def query(self, positions):
        # positions: [N, 2] normalized coordinates [0,1]
        # Differentiable mipmap texture sampling with LOD selection [G]
        features = torch.nn.functional.grid_sample(
            self.M_l0.permute(0, 3, 1, 2).unsqueeze(0), 
            positions.unsqueeze(0).unsqueeze(0), 
            mode='bilinear', padding_mode='border', align_corners=False
        ).squeeze()
        return features

    def render(self, rays):
        # Ray marching logic not specified in sources [G]
        positions = torch.linspace(0.0, 1.0, steps=128).repeat(rays.shape[0], 1)
        
        # Query Tri-Mip encoding
        features = self.query(positions)
        
        # Decode with MLP
        outputs = self.mlp(features)
        color = torch.sigmoid(outputs[..., :3])
        density = torch.relu(outputs[..., 3])
        
        # Volume rendering integration
        alphas = 1.0 - torch.exp(-density * 0.01)
        weights = alphas * torch.cumprod(torch.ones_like(alphas) - alphas + 1e-10, dim=-1)
        return torch.sum(weights * color, dim=-1)

    def train_step(self, gt_image, rays, pixel_footprint_area):
        rendered_color = self.render(rays)
        
        # Compute photometric loss per pixel
        pixel_loss = (rendered_color - gt_image) ** 2
        
        # Scale loss by pixel footprint area (Area Loss L_area) [S1]
        area_loss = torch.mean(pixel_loss * pixel_footprint_area)
        
        self.optimizer.zero_grad()
        area_loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        
        return area_loss.item()
```
## Subtopics

### [LoD-NeuS](23284-lod-neus.md)
LoD-NeuS is a neural implicit surface reconstruction method that encodes features with a continuous level of detail (LoD) from a tri-plane-based representation to adaptively reconstruct high-fidelity geometry and address aliasing concerns. It builds on [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md) by introducing multi-scale tri-plane position encoding and multi-convolved featurization to approximate ray integrals within a cone, distinguishing itself from standard NeuS by reducing MLP queries while maintaining high-frequency detail.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** The base mipmap shape is $512 \times 512 \times 16$ per plane, totaling $3 \times 512 \times 512 \times 16$ floats [S1]. This is described as a "compact representation for the scene" [S1].
- **Measured Performance:** Evaluated on the multi-scale Blender dataset (downscaled by factors of 2, 4, and 8) to probe reconstruction accuracy and anti-aliasing [S1].
- **Strengths:** Efficient anti-aliasing via mipmap queries; compact representation; reduced MLP queries compared to standard NeRF when combined with LoD techniques [S1].
- **Limitations:** Requires calibrated multi-view images; relies on specific libraries (nvdiffrast, tiny-cuda-nn) for efficient implementation [S1].
- **When to use:** When anti-aliasing is critical and multi-view calibrated images are available [S1].
- **When not to use:** For uncalibrated or single-view scenarios [G].
## Background
Tri-MipRF was introduced in the paper "Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields" [S1]. It builds on the principles of MipNeRF by applying multi-scale mipmap encoding to tri-plane representations [S1]. The method is implemented using PyTorch, tiny-cuda-nn, and nvdiffrast [S1].
## Sources
[S1] Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01811, fetched 2026-10-26
