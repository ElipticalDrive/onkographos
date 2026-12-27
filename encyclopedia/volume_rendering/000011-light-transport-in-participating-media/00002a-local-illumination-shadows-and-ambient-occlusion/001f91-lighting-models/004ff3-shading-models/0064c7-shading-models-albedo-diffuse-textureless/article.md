# Shading Models (Albedo, Diffuse, Textureless)

Also called: Albedo, Diffuse, Textureless Shading, Three Shading Types

## Overview
This method defines three distinct shading primitives for volume rendering: albedo (direct color), diffuse (lighting with normals), and textureless (white diffuse) [S1]. It is primarily used in optimization-based 3D reconstruction pipelines to provide varied visual feedback during training [S1].

## How it works
The method operates on a volumetric representation defined by density $\sigma$ and color $c$ [S1]. The core logic involves computing surface normals from the density field and applying one of three shading equations based on a stochastic schedule [S1].

**Inputs:**
- Density field $\sigma(u)$ and color field $c(u)$ at position $u$ [S1].
- Light position $l$ and light color $l_\rho$ [S1].
- Ambient light color $l_a$ [S1].
- Current training step count [S1].

**Outputs:**
- Rendered color $I(u)$ at position $u$ [S1].

**Data Structures:**
- Position $u$: 3D vector $(u_x, u_y, u_z)$ [G].
- Normal $n$: 3D vector, normalized [G].
- Light parameters: $l$ (3D vector), $l_\rho$ (scalar or RGB vector), $l_a$ (scalar or RGB vector) [S1].

**Step 1: Compute Surface Normal**
The surface normal $n$ is computed using central finite differences on the density field with step size $\epsilon$ [S1].
$$
n = \frac{1}{2\epsilon} \begin{pmatrix} \sigma(u + \epsilon_x) - \sigma(u - \epsilon_x) \\ \sigma(u + \epsilon_y) - \sigma(u - \epsilon_y) \\ \sigma(u + \epsilon_z) - \sigma(u - \epsilon_z) \end{pmatrix}
$$
where $\epsilon_x = (\epsilon, 0, 0)$, $\epsilon_y = (0, \epsilon, 0)$, and $\epsilon_z = (0, 0, \epsilon)$ [S1]. The resulting vector is normalized to unit length [G]. If the density gradient is zero (degenerate), $n$ defaults to $(0,0,1)$ [G].

**Step 2: Determine Shading Type**
The shading type is selected based on the rendering context [S1].
1. **Reconstruction View:** Always uses **Albedo** shading [S1].
2. **Random View (Training):**
   - If step $< 1000$: Use **Albedo** shading with $l_a = 1.0$ and $l_\rho = 0.0$ [S1].
   - If step $\ge 1000$: Use $l_a = 0.1$ and $l_\rho = 0.9$, and stochastically select between Albedo, Diffuse, and Textureless with probabilities $0.2$, $0.4$, and $0.4$ respectively [S1].

**Step 3: Calculate Color**
Let $I_\rho(u)$ be the base color output by the volume model $R(u; \sigma, c)$ [S1].

- **Albedo Shading:**
  $$
  I(u) = I_\rho(u)
  $$
  [S1]

- **Diffuse Shading:**
  $$
  I(u) = I_\rho(u) \circ \left( l_\rho \circ \max\left(0, n \cdot \frac{l-u}{\|l-u\|}\right) + l_a \right)
  $$
  [S1]

- **Textureless Shading:**
  Same as Diffuse, but replace $I_\rho(u)$ with white $(1, 1, 1)$ [S1].
  $$
  I(u) = (1, 1, 1) \circ \left( l_\rho \circ \max\left(0, n \cdot \frac{l-u}{\|l-u\|}\right) + l_a \right)
  $$
  [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import random

def compute_normal(density_field, u, epsilon=1e-3):
    """Compute surface normal using central finite differences on the density field."""
    eps_x = np.array([epsilon, 0.0, 0.0])
    eps_y = np.array([0.0, epsilon, 0.0])
    eps_z = np.array([0.0, 0.0, epsilon])
    
    grad_x = density_field(u + eps_x) - density_field(u - eps_x)
    grad_y = density_field(u + eps_y) - density_field(u - eps_y)
    grad_z = density_field(u + eps_z) - density_field(u - eps_z)
    
    normal = np.array([grad_x, grad_y, grad_z]) / (2.0 * epsilon)
    norm_len = np.linalg.norm(normal)
    if norm_len > 1e-8:
        return normal / norm_len
    else:
        return np.array([0.0, 0.0, 1.0])  # Default normal for degenerate gradient [G]

def apply_shading(u, l, l_rho, l_a, shading_type, density_field, color_model):
    """Apply the selected shading model to volume data."""
    n = compute_normal(density_field, u)
    
    if shading_type == 'textureless':
        i_rho = np.array([1.0, 1.0, 1.0])
    else:
        i_rho = color_model(u)
        
    if shading_type == 'albedo':
        return i_rho
    else:
        direction = l - u
        dist = np.linalg.norm(direction)
        if dist > 1e-8:
            light_dir = direction / dist
        else:
            light_dir = np.array([0.0, 0.0, 0.0])
            
        diffuse_factor = np.maximum(0.0, np.dot(n, light_dir))
        lighting = l_rho * diffuse_factor + l_a
        return i_rho * lighting

def render_step(u, l, step_count, density_field, color_model):
    """Main entry point for shading selection based on training schedule."""
    if step_count < 1000:
        shading_type = 'albedo'
        l_a = 1.0
        l_rho = 0.0
    else:
        r = random.random()
        if r < 0.2:
            shading_type = 'albedo'
        elif r < 0.6:
            shading_type = 'diffuse'
        else:
            shading_type = 'textureless'
        l_a = 0.1
        l_rho = 0.9
        
    return apply_shading(u, l, l_rho, l_a, shading_type, density_field, color_model)
```

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample for shading calculation, assuming density evaluation is $O(1)$ [G]. Normal computation requires 6 density evaluations [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Strengths:** Simple to implement; provides diverse visual cues for optimization (albedo for color, diffuse for shape, textureless for geometry-only) [G].
- **Limitations:** Uses a single point light; no shadow rays; stochastic switching may introduce noise if not averaged over multiple samples [G].
- **When to use:** Optimization-based 3D reconstruction where view-dependent shading helps regularize geometry [S1].
- **When not to use:** Real-time rendering requiring consistent lighting; scenes with complex global illumination [G].

## Background
Used within the rendering loop of an optimization process to guide the learning of density and color fields [S1]. It builds on [Shading models](837-shading-models.md) by providing specific implementations for albedo, diffuse, and textureless shading [S1].

## Sources
[S1] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
