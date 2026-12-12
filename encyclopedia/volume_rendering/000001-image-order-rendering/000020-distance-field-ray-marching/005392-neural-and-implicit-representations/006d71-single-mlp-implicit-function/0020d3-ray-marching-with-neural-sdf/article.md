# Ray Marching with Neural SDF

Also called: DeepSDF Rendering, Neural SDF Ray Marching

## Overview
Ray Marching with Neural SDF is a rendering technique that approximates a Signed Distance Field (SDF) using a deep neural network and renders images by marching rays along the estimated distance field [S1, unofficial]. It differs from traditional ray marching by replacing explicit geometric queries (e.g., mesh intersection or voxel traversal) with continuous neural function evaluations, allowing rendering directly from learned implicit representations [S1, unofficial].

## How it works
**Inputs:**
* A trained neural network $f_\theta$ representing the SDF, taking 3D coordinates $\mathbf{x}$ (and optionally a latent code $\mathbf{z}$) and outputting a scalar distance value $d$ [S1, unofficial].
* Camera parameters: position $\mathbf{c}$, width $W$, height $H$, field of view $fov$, and aspect ratio $ar$ [S1, unofficial].
* Rendering parameters: `max_steps` (default 30–40), `epsilon` (convergence threshold, default $10^{-3}$), `max_dist` (clipping distance, default 10.0) [S1, unofficial].
* Lighting configuration: at least one directional light with direction $\mathbf{l}$ [S1, unofficial].

**Outputs:**
* A 2D image of size $H \times W$ representing the rendered scene brightness or color [S1, unofficial].

**Data Structures:**
* **Camera:** Stores `width`, `height`, `fov` (default $\pi/3$), `position` (torch.Tensor), and `aspect_ratio` ($W/H$) [S1, unofficial].
* **Ray Buffer:** A tensor of shape $[W \times H, 1]$ storing the current accumulated distance along each ray, initialized to zeros on the GPU [S1, unofficial].
* **Position Buffer:** A tensor of shape $[W \times H, 3]$ storing the 3D coordinates of the ray marcher's current position for each pixel [G].

**Algorithm Steps:**

1. **Ray Initialization:**
   For each pixel $(u, v)$ in the image grid:
   * Compute normalized device coordinates in $[-1, 1]$ [S1, unofficial].
   * Calculate the ray direction $\mathbf{d}_{uv}$ based on the camera's `fov`, `aspect_ratio`, and pixel position [S1, unofficial].
   * Normalize $\mathbf{d}_{uv}$ [S1, unofficial].
   * Initialize the distance buffer $D_{uv} = 0$ for all pixels [S1, unofficial].
   * Calculate initial positions $\mathbf{P}_{uv} = \mathbf{c} + D_{uv} \cdot \mathbf{d}_{uv} = \mathbf{c}$ [S1, unofficial].

2. **Ray Marching Loop:**
   Iterate up to `max_steps` times:
   * **Query SDF:** Evaluate the neural network for all current positions $\mathbf{P}_{uv}$ [S1, unofficial].
   * **Convergence Check:** If all $d_k < \epsilon$, break the loop (convergence) [S1, unofficial].
   * **Step Update:** Update the distance buffer by adding the sampled SDF value: $D_{uv} \leftarrow D_{uv} + d_k$ [S1, unofficial].
   * **Position Update:** Recalculate positions: $\mathbf{P}_{uv} \leftarrow \mathbf{c} + D_{uv} \cdot \mathbf{d}_{uv}$ [S1, unofficial].
   * **Clipping Check:** If all rays have either converged (distance $< \epsilon$) or exceeded `max_dist`, break the loop [S1, unofficial].

3. **Normal Estimation:**
   * Estimate normals at the final positions using central finite differences with step size $e = 10^{-3}$ [S1, unofficial].
   * *Pitfall:* Some implementations hardcode the normal estimation to a single object index, failing when multiple objects are passed [S1, unofficial].

4. **Shading:**
   * Calculate brightness using a single directional light by clamping the dot product of normals and light direction to $[0, 1]$ [S1, unofficial].
   * Set brightness to 0 for pixels where the final distance exceeds `max_dist` [S1, unofficial].

5. **Post-processing:**
   * Reshape the brightness tensor $B$ from $[W \times H]$ to $[H, W]$ [S1, unofficial].
   * Convert to numpy array, scale by 255, and cast to `uint8` for the final image [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

def render_neural_sdf(camera, sdf_model, lights, max_steps=30, epsilon=1e-3, max_dist=10.0):
    """
    Renders an image using ray marching with a neural SDF.
    
    Args:
        camera: Object with attributes width, height, fov, position, aspect_ratio.
        sdf_model: Neural network function f_theta(x) returning SDF values.
        lights: List of light objects with direction attribute.
        max_steps: Maximum ray marching iterations.
        epsilon: Convergence threshold.
        max_dist: Maximum ray travel distance.
        
    Returns:
        numpy array of shape (height, width) representing brightness.
    """
    device = next(sdf_model.parameters()).device
    dtype = next(sdf_model.parameters()).dtype
    
    # 1. Ray Initialization
    # Generate ray directions for all pixels (W * H)
    y, x = torch.meshgrid(torch.linspace(-1, 1, camera.height, device=device, dtype=dtype),
                          torch.linspace(-1, 1, camera.width, device=device, dtype=dtype))
    directions = torch.stack([x.flatten(), y.flatten(), torch.full((camera.width * camera.height,), 1.0, device=device, dtype=dtype)], dim=-1)
    directions = torch.nn.functional.normalize(directions, dim=-1)
    
    ray_origins = camera.position.expand(camera.width * camera.height, 3)
    
    # Distance buffer: shape (num_rays, 1) initialized to zeros
    distances = torch.zeros((camera.width * camera.height, 1), device=device, dtype=dtype)
    
    # 2. Ray Marching Loop
    for _ in range(max_steps):
        # Calculate current positions: origin + distance * direction
        positions = ray_origins + distances * directions
        
        # Query SDF for all current positions
        sdf_values = sdf_model(positions)
        
        # Convergence Check: If all distances are less than epsilon, break
        if torch.all(sdf_values < epsilon):
            break
            
        # Update distances by adding the sampled SDF value
        distances += sdf_values
        
        # Check if all rays have either converged or exceeded max_dist
        accumulated_dist = distances.squeeze(1)
        if torch.all((accumulated_dist >= max_dist) | (sdf_values < epsilon)):
            break
            
    # 3. Normal Estimation
    # Final positions
    final_positions = ray_origins + distances * directions
    
    # Estimate normals using central finite differences with step size e=1e-3
    e = 1e-3
    dx = torch.tensor([e, 0, 0], device=device, dtype=dtype)
    dy = torch.tensor([0, e, 0], device=device, dtype=dtype)
    dz = torch.tensor([0, 0, e], device=device, dtype=dtype)
    
    normals = torch.stack([
        sdf_model(final_positions + dx) - sdf_model(final_positions - dx),
        sdf_model(final_positions + dy) - sdf_model(final_positions - dy),
        sdf_model(final_positions + dz) - sdf_model(final_positions - dz)
    ], dim=-1)
    normals = torch.nn.functional.normalize(normals, dim=-1)
    
    # 4. Shading
    # Calculate brightness using a single directional light
    light_dir = torch.nn.functional.normalize(lights[0].direction, dim=-1)
    brightness = torch.clamp(torch.sum(normals * light_dir, dim=-1), 0.0, 1.0)
    
    # Set brightness to 0 for pixels where the final distance exceeds max_dist
    brightness = torch.where(accumulated_dist < max_dist, brightness, torch.zeros_like(brightness))
    
    # 5. Post-processing
    # Reshape brightness to height x width
    image = brightness.reshape(camera.height, camera.width)
    # Convert to numpy, scale by 255, and cast to uint8
    image_np = image.detach().cpu().numpy()
    image_uint8 = (image_np * 255).astype(np.uint8)
    
    return image_uint8
```

## Subtopics

### Differentiable Ray Marching (SDFs)
Reconstructs surfaces represented by SDFs by making the ray marching and shading process differentiable [S2]. Unlike standard rendering which outputs an image for visualization, this variant computes gradients from a pixel reconstruction loss back through the network to update the 3D scene representation [S2]. It uses automatic differentiation to compute surface normals from the SDF network and applies shading models (e.g., Phong) to compare against target images [S2]. This enables high-fidelity 3D shape reconstruction from 2D images, as demonstrated in frameworks like NeuS [S2].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1, unofficial].
* **Memory Complexity:** Not given in the sources [S1, unofficial].
* **Performance:** Batched GPU queries for all pixels can be efficient, but the central finite difference normal estimation is a significant computational bottleneck [S1, unofficial].
* **Strengths:** Continuous surface representation without explicit mesh or voxel storage [S1, unofficial].
* **Limitations:** High computational cost per pixel due to repeated network evaluations; normal estimation via finite differences is expensive; convergence depends on `max_steps` and network approximation quality; some implementations hardcode object indices for normal estimation [S1, unofficial].

## Background
The technique originates from applying deep neural networks to approximate Signed Distance Fields (SDFs) for rendering [S1, unofficial]. The specific implementation details and parameters are documented in an unofficial research project exploring SDF approximation via deep learning for ray marching [S1, unofficial]. The differentiable variant of this approach is further developed in frameworks like NeuS for 3D reconstruction from multi-view imagery [S2].

## Sources
[S1] Kulakov-Nikita/RayMarchingAI, https://github.com/Kulakov-Nikita/RayMarchingAI, fetched 2026-10-26 (unofficial)
[S2] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29
