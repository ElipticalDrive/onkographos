# Ray Marching with Neural SDF

Also called: DeepSDF Rendering, Neural SDF Ray Marching

## Overview
Ray Marching with Neural SDF is a rendering technique that approximates a Signed Distance Field (SDF) using a deep neural network and renders images by marching rays along the estimated distance field [S1, unofficial]. It replaces texture lookups or voxel traversal with neural network queries to enable continuous, resolution-independent surface representation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A trained neural network $f_\theta$ representing the SDF, camera parameters (position, direction, width, height), and lighting configuration [S1, unofficial].
- **Outputs:** A 2D image (height $\times$ width) representing the rendered scene [S1, unofficial].

**Data Structures:**
- **Camera:** Defined by `width` (int), `height` (int), `fov` (float, default $\pi/3$), `position` (torch.Tensor), and `aspect_ratio` (float, `width/height`) [S1, unofficial].
- **Ray Positions:** A tensor of shape `[width * height, 3]` representing the 3D coordinates of ray origins or current marching positions [S1, unofficial].
- **Distances:** A tensor of shape `[width * height, 1]` (or `[width, height]`) storing the remaining distance to the surface for each ray [S1, unofficial].

**Parameters:**
- `max_steps`: Maximum number of ray marching iterations. Default is 30 [S1, unofficial].
- `epsilon`: Convergence threshold. If the remaining distance is less than `epsilon`, the ray is considered to have hit the surface. Default is $10^{-3}$ [S1, unofficial].
- `max_dist`: Maximum distance a ray can travel before being clipped. Default is 10.0 [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Initialize a distances tensor to zeros with shape `[width * height, 1]` on the GPU device [S1, unofficial].
2. **Ray Setup:** Calculate ray origins from the camera and initial positions as `origins + distances * directions` [S1, unofficial]. Note: In the reference implementation, initial distances are zero, so initial positions equal origins [S1, unofficial].
3. **Marching Loop:** Iterate up to `max_steps` times:
    a. Query the neural SDF network for distances at the current ray positions: $d = f_\theta(\mathbf{p})$ [S1, unofficial].
    b. **Convergence Check:** If all distances are less than `epsilon`, break the loop [S1, unofficial].
    c. **Update:** Update distances by adding the sampled SDF value: $d_{new} = d_{old} + d$ [S1, unofficial]. Recalculate positions: $\mathbf{p}_{new} = \mathbf{p}_{old} + d \cdot \mathbf{direction}$ [S1, unofficial].
    d. **Clipping Check:** If all rays have either converged (distance < `epsilon`) or exceeded `max_dist`, break the loop [S1, unofficial].
4. **Normal Estimation:** Estimate normals at the final positions using central finite differences with step size $e=10^{-3}$ [S1, unofficial]:
   $$ \mathbf{n} = \text{normalize}([f_\theta(\mathbf{p} + [e,0,0]) - f_\theta(\mathbf{p} - [e,0,0]), \dots]) $$
   *Pitfall:* The reference implementation hardcodes the normal estimation to use only the first object (`objects[0]`) even if multiple objects are passed [S1, unofficial].
5. **Shading:** Calculate brightness using a single directional light by clamping the dot product of normals and light direction to $[0, 1]$ [S1, unofficial].
6. **Clipping:** Set brightness to 0 for pixels where the final distance exceeds `max_dist` [S1, unofficial].
7. **Output:** Reshape brightness to `height x width`, convert to numpy, scale by 255, and cast to `uint8` for the final image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def render_neural_sdf(camera, sdf_network, light_dir, max_steps=30, epsilon=1e-3, max_dist=10.0):
    device = camera.position.device
    dtype = camera.position.dtype
    
    # 1. Initialize distances tensor to zeros [width * height, 1]
    distances = torch.zeros((camera.width * camera.height, 1), device=device, dtype=dtype)
    
    # 2. Ray Setup: initial positions = origins + distances * directions
    # Since distances are 0, positions = camera.position
    positions = camera.position.expand(camera.width * camera.height, -1)
    directions = camera.directions
    
    for step in range(max_steps):
        # 3a. Query neural SDF
        sdf_values = sdf_network(positions)  # Shape: [width*height, 1]
        
        # 3c. Update distances and positions
        distances = distances + sdf_values
        positions = positions + sdf_values * directions
        
        # 3b & 3d. Convergence and clipping checks
        hit = distances < epsilon
        exceeded = distances.abs() > max_dist
        all_done = hit | exceeded
        if torch.all(all_done):
            break
    
    # 4. Normal Estimation: central finite differences, e=1e-3
    e = 1e-3
    dx = torch.tensor([e, 0, 0], device=device, dtype=dtype)
    dy = torch.tensor([0, e, 0], device=device, dtype=dtype)
    dz = torch.tensor([0, 0, e], device=device, dtype=dtype)
    
    grad_x = sdf_network(positions + dx) - sdf_network(positions - dx)
    grad_y = sdf_network(positions + dy) - sdf_network(positions - dy)
    grad_z = sdf_network(positions + dz) - sdf_network(positions - dz)
    
    normals = torch.stack([grad_x, grad_y, grad_z], dim=-1)
    normals = torch.nn.functional.normalize(normals, dim=-1)
    
    # 5. Shading: clamp dot product to [0, 1]
    brightness = torch.clamp(torch.sum(normals * light_dir, dim=-1, keepdim=True), 0.0, 1.0)
    
    # 6. Clipping: set brightness to 0 where distance > max_dist
    clipped = distances.abs() > max_dist
    brightness[clipped] = 0.0
    
    # 7. Output: reshape, numpy, scale, uint8
    brightness = brightness.reshape(camera.height, camera.width)
    image_np = (brightness.cpu().numpy() * 255).astype(np.uint8)
    
    return image_np
```

## Subtopics

### Differentiable Ray Marching (SDFs)
Reconstructs surfaces represented by SDFs by making the ray marching and shading process differentiable [S2]. A neural network represents the SDF, and a differentiable ray marcher steps along the ray to find the zero-crossing [S2]. The surface normal is computed via automatic differentiation of the SDF network, allowing gradients from a pixel reconstruction loss to propagate back to the network [S2]. This is used for high-fidelity 3D shape reconstruction, as demonstrated by frameworks like NeuS [S2].

## Operating characteristics
- **Performance:** The reference implementation uses 30-40 steps [S1, unofficial].
- **Limitations:** Hard-coded limitations in reference implementation (e.g., single object support) [S1, unofficial].

## Background
The technique is based on the concept of DeepSDF, which uses a deep neural network to represent a continuous signed distance function [S1, unofficial]. The specific implementation details provided are from an unofficial project "RayMarchingAI" by Kulakov-Nikita [S1, unofficial]. The concept of differentiable ray marching for SDFs is also discussed in the context of frameworks like NeuS [S2].

## Sources
[S1] Kulakov-Nikita/RayMarchingAI, https://github.com/Kulakov-Nikita/RayMarchingAI, fetched 2026-10-26 (unofficial)
[S2] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29
