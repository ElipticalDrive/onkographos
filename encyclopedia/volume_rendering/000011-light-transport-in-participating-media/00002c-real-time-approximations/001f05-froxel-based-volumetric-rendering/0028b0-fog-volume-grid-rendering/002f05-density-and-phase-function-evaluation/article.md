# Density and Phase Function Evaluation

Also called: Fog Density and Material Properties Evaluation, Froxel Property Update

## Overview
This method evaluates fog density and material properties for every cell in a froxel-based volumetric grid [S1, unofficial]. It initializes the medium's optical properties before the light injection pass [S1, unofficial]. It differs from sibling methods by focusing solely on material property assignment rather than optimization or entity management [G].

## How it works
**Inputs:**
- 3D grid dimensions $(W, H, D)$ representing the froxel volume [S1, unofficial][G].
- Fog type: Uniform or Dynamic [S1, unofficial].
- Material parameters: Scattering coefficient $\sigma_s$, Absorption coefficient $\sigma_a$, Asymmetry parameter $g$ [S1, unofficial].
- Auxiliary 3D noise texture (for dynamic fog) [S1, unofficial].
- View-projection matrix and camera near/far planes (for world-space reconstruction) [S1, unofficial][G].

**Outputs:**
- 3D texture storing per-froxel data: Extinction coefficient $\sigma_t$, Phase function parameters, and potentially albedo/emission [S1, unofficial][G].

**Data Structures:**
- Each froxel cell stores packed float values containing $\sigma_t$, $g$, and other material properties as defined by the parent [Fog Volume Grid Rendering](4350-fog-volume-grid-rendering.md) [G].

**Steps:**
1. **Dispatch Compute Shader:** Execute a compute shader pass using `glDispatchCompute` (or equivalent) with thread groups covering the 3D grid dimensions [S1, unofficial].
2. **Reconstruct World Position:** For the current froxel at grid index $(x, y, z)$, map the index to clip space, apply the inverse view-projection matrix, and divide by the homogeneous $w$ component to determine the world-space center [S1, unofficial]. The mapping from view-space depth $z$ to normalized texture coordinate $w$ follows:
   $$w = \frac{\ln(z / z_{near})}{\ln(z_{far} / z_{near})}$$
   [S1, unofficial]
3. **Evaluate Density:** For uniform fog, set density parameters to constant values defined by the material [S1, unofficial]. For dynamic fog, sample an auxiliary 3D noise texture (e.g., Perlin-Worley noise) using the reconstructed world-space position of the froxel [S1, unofficial].
4. **Compute Extinction Coefficient:** Calculate the total extinction coefficient:
   $$\sigma_t = \sigma_s + \sigma_a$$
   where $\sigma_s$ is the scattering coefficient and $\sigma_a$ is the absorption coefficient [S1, unofficial].
5. **Evaluate Phase Function:** Compute the Henyey-Greenstein phase function value for the current froxel:
   $$p(\theta) = \frac{1}{4\pi} \frac{1 - g^2}{(1 + g^2 - 2g \cos\theta)^{3/2}}$$
   where $g \in (-1, 1)$ is the asymmetry parameter controlling forward or backward scattering relative to the view vector and light direction [S1, unofficial]. The angle $\theta$ depends on light and view directions and is typically computed during the light injection pass [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mat_mul_vec(matrix, vec):
    return [sum(matrix[i][j] * vec[j] for j in range(4)) for i in range(4)]

def evaluate_froxel(grid_pos, W, H, D, inv_vp, z_near, z_far, sigma_s, sigma_a, g, fog_type):
    x, y, z = grid_pos
    # Map grid index to normalized device coordinates
    ndc = [(x + 0.5) / W * 2.0 - 1.0, (y + 0.5) / H * 2.0 - 1.0, (z + 0.5) / D * 2.0 - 1.0]
    # Logarithmic depth mapping
    w = math.log(ndc[2] / z_near) / math.log(z_far / z_near)
    clip_pos = [ndc[0], ndc[1], w, 1.0]
    # Apply inverse view-projection matrix and perspective divide
    world_pos = mat_mul_vec(inv_vp, clip_pos)
    world_pos = [p / world_pos[3] for p in world_pos]
    # Density evaluation
    if fog_type == "dynamic":
        # Noise texture sampling implementation not specified in sources [G]
        density = 1.0
    else:
        density = 1.0
    # Compute extinction coefficient
    sigma_t = sigma_s + sigma_a
    return sigma_t, g
```

**Parameters:**
- $\sigma_s$: Scattering coefficient. Typical values depend on fog density [S1, unofficial].
- $\sigma_a$: Absorption coefficient [S1, unofficial].
- $g$: Asymmetry parameter. Range $(-1, 1)$ [S1, unofficial].
- Noise Texture: 3D texture containing Perlin-Worley or similar noise [S1, unofficial].

**Edge Cases:**
- **Boundary Conditions:** Ensure world-space reconstruction handles froxels outside the camera frustum if the grid extends beyond it [G].
- **Noise Sampling:** Handle wrap modes for the noise texture to avoid artifacts at grid boundaries [G].
- **Precision:** Use sufficient precision for $\sigma_t$ and $g$ to avoid banding in the final render [G].

## Subtopics

### [Froxel-diagonal inverse-square bias](21230-froxel-diagonal-inverse-square-bias.md)
This method bounds the near-field singularity of a point or spot light's inverse-square attenuation in volumetric fog by adding a bias term to the denominator, preventing extreme aliasing and jitter artifacts when samples land very close to the light source. Unlike Godot's fixed floor or Unity's normalized range clamping, this technique uses a bias scaled to the froxel's physical size, ensuring the bound adapts to the resolution and depth of the volume cell.

## Operating characteristics
- **Time Complexity:** $O(W \times H \times D)$, where $W, H, D$ are the grid dimensions [G].
- **Memory Complexity:** $O(W \times H \times D)$ for storing the froxel properties [G].
- **Performance:** The compute shader pass is highly parallelizable and efficient on modern GPUs [G].
- **Strengths:** Simple to implement, flexible for uniform and dynamic fog, provides accurate optical properties for subsequent light transport [G].
- **Limitations:** Requires a 3D texture for the froxels and an auxiliary noise texture [G].
- **When to Use:** When accurate volumetric fog rendering is required, especially with dynamic or patchy fog [G].
- **When Not to Use:** For simple uniform fog where constant values suffice, or when memory bandwidth is a critical bottleneck [G].

## Background
This method is part of the froxel-based volumetric rendering pipeline, specifically the step that initializes the medium properties [S1, unofficial]. It builds on [Fog Volume Grid Rendering](4350-fog-volume-grid-rendering.md) [G]. The implementation uses the Henyey-Greenstein phase function to model angular scattering [S1, unofficial]. The reconstruction of world-space positions from grid indices is a common technique in volumetric rendering to ensure correct spatial sampling of noise and light sources [G].

## Sources
[S1] Volumetric Fog Using 3D Textures in OpenGL - opengl, https://salivity.github.io/opengl/article/volumetric-fog-using-3-d-textures-in-open-gl, fetched 2026-10-27 (unofficial)
