# Tri-MipRF Training Configuration

Also called: Tri-MipRF Training

## Overview
Tri-MipRF Training Configuration defines the optimization protocol for Tri-MipRF, a method that represents radiance fields using tri-planar mipmaps to achieve efficient anti-aliasing [S1]. It distinguishes itself from standard NeRF training by replacing continuous position encoding with discrete, multi-scale tri-plane textures, allowing the model to approximate cone integrals via optimized texture sampling [S1]. This configuration adapts the MipNeRF principle of area-weighted loss to a discrete mipmap-based representation, optimizing for both geometry and appearance with specific hyperparameters tailored to the tri-plane structure [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Calibrated multi-view 2D images of the scene [S1].
- **Outputs:** Optimized Tri-Mip encoding (mipmaps) and a multi-layer perceptron (MLP) for color and opacity prediction [G].

**Data Structures:**
- **Tri-Mip Encoding ($M$):** A set of tri-planar mipmaps. The base level ($M_{l0}$) has dimensions $H=512$, $W=512$, and channel depth $C=16$ [S1]. Higher levels are generated via standard downsampling [G].
- **MLP:** A multi-layer perceptron that maps sampled features to color and opacity [G].

**Parameters:**
- **Optimizer:** AdamW [S1].
- **Weight Decay:** $1 \times 10^{-5}$ [S1].
- **Base Learning Rate:** $2 \times 10^{-3}$ [S1].
- **Tri-Mip Learning Rate Scale:** $10\times$ the base learning rate [S1].
- **MLP Learning Rate:** Base learning rate (unchanged) [S1].
- **Schedule:** MultiStepLR [S1].
- **Iterations:** 25,000 [S1].
- **Loss Function:** Area loss $L_{area}$, scaling pixel loss by the footprint area on the image plane [S1].

**Numbered Steps:**
1. **Initialization:** Initialize the base Tri-Mip mipmap $M_{l0}$ with shape $512 \times 512 \times 16$ [S1]. Initialize the MLP parameters [G].
2. **Rendering:** For each training image, compute the ray footprint area on the image plane [S1]. Use the nvdiffrast library to query the Tri-Mip encoding at the appropriate mipmap level based on the ray's cone angle, approximating the integral over the footprint efficiently [S1].
3. **Color Prediction:** Pass the sampled features through the MLP to predict color and opacity [G].
4. **Loss Calculation:** Compute the photometric loss between rendered pixels and captured images. Scale this loss by the pixel's footprint area to obtain $L_{area}$ [S1].
5. **Optimization:** Update parameters using AdamW with weight decay $1 \times 10^{-5}$ and base learning rate $2 \times 10^{-3}$ [S1]. Apply a $10\times$ multiplier to the learning rate for the Tri-Mip encoding parameters [S1]. Use MultiStepLR for the schedule [S1].
6. **Iteration:** Repeat steps 2–5 for 25,000 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

# Data structures
# Tri-Mip encoding: 3 planes (XY, XZ, YZ), each H=512, W=512, C=16
trip_mip = nn.Parameter(torch.zeros(3, 512, 512, 16))
# MLP: standard feedforward network mapping features to RGB and alpha
mlp = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))

# Optimizer and scheduler
optimizer = optim.AdamW([
    {'params': trip_mip, 'lr': 2e-3 * 10},
    {'params': mlp.parameters(), 'lr': 2e-3}
], weight_decay=1e-5)
# Milestones not given in the sources [G]
scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[...], gamma=0.1)

# Training loop
for iteration in range(25000):
    for image, camera_params in training_data:
        # Query Tri-Mip encoding via nvdiffrast for efficient GPU texture sampling
        # This approximates the cone integral by sampling the appropriate mipmap level
        features = query_mipmap(trip_mip, camera_params) # Standard mipmap texture sampling [G]
        rendered_color = mlp(features)
        
        # Compute pixel footprint area on the image plane
        footprint_area = compute_footprint_area(camera_params) # Standard geometric calculation [G]
        
        # Area loss: scale photometric loss by footprint area
        pixel_loss = (rendered_color - image) ** 2
        loss = torch.mean(pixel_loss * footprint_area)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
```

**Edge Cases and Pitfalls:**
- **Precision:** Not given in the sources.
- **Boundaries:** The base mipmap size is fixed at $512 \times 512$ [S1].
- **Degenerate Input:** The method requires calibrated multi-view images; uncalibrated inputs are not supported [S1].

## Subtopics

### [LoD-NeuS](23284-lod-neus.md)
LoD-NeuS is a neural implicit surface reconstruction method that encodes features with a continuous level of detail (LoD) from a tri-plane-based representation to adaptively reconstruct high-fidelity geometry and address aliasing concerns. It builds on [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md) by introducing multi-scale tri-plane position encoding and multi-convolved featurization to approximate ray integrals within a cone, distinguishing itself from standard NeuS by reducing MLP queries while maintaining high-frequency detail.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** The base Tri-Mip encoding uses $3 \times 512 \times 512 \times 16 \times 4$ bytes $\approx 12$ MB for float32, plus smaller higher levels and the MLP [S1].
- **Measured Performance:** Evaluated on the multi-scale Blender dataset (downscaled by factors of 2, 4, and 8) [S1].
- **Scaling:** The compact representation ($512 \times 512 \times 16$) is designed for efficiency [S1].
- **Strengths:** Efficient anti-aliasing via optimized mipmap texture sampling [S1].
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not:** Not given in the sources.

## Background
Tri-MipRF was introduced in 2023 by the authors of "Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields" [S1]. It builds on the MipNeRF concept of area-weighted loss [S1] and adapts it to a tri-planar mipmap representation. The method is implemented using PyTorch, tiny-cuda-nn, and nvdiffrast [S1].

## Sources
[S1] Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01811, fetched 2026-10-26
