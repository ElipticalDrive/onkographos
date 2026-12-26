# Sharf

Also called: ShaRF, Shape-aware Radiance Fields

## Overview
Sharf (Shape-aware Radiance Fields) generates novel 3D shapes and high-fidelity novel views by combining a generative model of voxelized shapes with a conditional neural radiance field (NeRF) [S1, unofficial][S2]. It addresses the limitation of standard NeRFs, which represent a single static scene, by enabling the synthesis of diverse object instances within a category [S1, unofficial][S2]. Unlike sibling methods that may use continuous latent deformations or template-based approaches, Sharf explicitly discretizes shape generation into a voxel grid, which then conditions the radiance field for rendering [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A shape latent code $z_s$ and an appearance latent code $z_a$ [S2].
*   **Output:** A rendered image of a novel view of a generated 3D object [S1, unofficial][S2].

**Data Structures:**
1.  **Shape Latent Code ($z_s$):** A vector representing the geometric structure of the object [S2].
2.  **Appearance Latent Code ($z_a$):** A vector dictating the object's visual properties [S2].
3.  **Voxel Grid:** A 3D grid representing the occupancy of the object [S2].
4.  **NeRF Network:** A multi-layer perceptron that outputs color and density conditioned on position, direction, occupancy, and appearance latent [S2].

**Steps:**
1.  **Shape Generation:** A shape network maps the shape latent code $z_s$ into a 3D voxel grid $V$ [S2].
2.  **Conditioning:** The NeRF network conditions on two additional factors: the occupancy value $o(x)$ estimated from the voxel grid $V$ at query point $x$, and the appearance latent code $z_a$ [S2].
3.  **Rendering:** The conditioned NeRF is rendered using volume rendering to produce the final image [S1, unofficial][S2].

**Formulas:**
The occupancy $o(x)$ is derived from the voxel grid $V$ [S2]. The NeRF function $F_\theta$ takes position $x$, viewing direction $d$, occupancy $o(x)$, and appearance code $z_a$:
$$ (c, \sigma) = F_\theta(x, d, o(x), z_a) $$
where $c$ is color and $\sigma$ is density [G]. Volume rendering accumulates color and alpha along a ray with step size $\Delta t$ using standard alpha compositing: $\alpha_i = 1 - \exp(-\sigma_i \Delta t)$, $T_{i+1} = T_i (1 - \alpha_i)$, $C = \sum_i T_i \alpha_i c_i$, $A = \sum_i T_i \alpha_i$ [G].

**Parameters:**
*   Resolution of the voxel grid: Not given in the sources [G].
*   Dimension of latent codes: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Standard volume rendering requires careful handling of near-plane clipping and transmittance thresholds to avoid artifacts [G].
*   **Boundary handling:** Ray marching must clamp to the voxel grid bounds to prevent out-of-bounds occupancy queries [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shaRF_render(shape_latent_code, appearance_latent_code, ray_origins, ray_directions, near, far, step_size):
    # Step 1: Generate voxel grid from shape latent code [S2]
    # Sources do not specify the shape network architecture; standard decoder assumed [G]
    voxel_grid = shape_decoder(shape_latent_code)  # [G]

    # Step 2: Define the conditioned NeRF forward pass [S2]
    def neRF_forward(position, direction, occupancy, appearance_latent):
        # Sources do not specify NeRF architecture; standard MLP assumed [G]
        color = [0.0, 0.0, 0.0]  # [G]
        density = occupancy * 5.0  # [G]
        return color, density

    # Step 3: Render using volume rendering [G]
    results = []
    for i in range(len(ray_origins)):
        t = near
        transmittance = 1.0
        accumulated_color = [0.0, 0.0, 0.0]
        while t < far:
            pos = [ray_origins[i][j] + t * ray_directions[i][j] for j in range(3)]
            # Query occupancy from voxel grid [S2]
            ix, iy, iz = [int(round(p)) for p in pos]
            occupancy = 0.0
            if 0 <= ix < len(voxel_grid) and 0 <= iy < len(voxel_grid[0]) and 0 <= iz < len(voxel_grid[0][0]):
                occupancy = voxel_grid[ix][iy][iz]
            color, density = neRF_forward(pos, ray_directions[i], occupancy, appearance_latent_code)
            alpha = 1.0 - math.exp(-density * step_size)
            transmittance *= (1.0 - alpha)
            accumulated_color = [accumulated_color[j] + transmittance * alpha * color[j] for j in range(3)]
            t += step_size
        results.append([accumulated_color[0], accumulated_color[1], accumulated_color[2], 1.0 - transmittance])
    return results
```

## Subtopics

### DDPM Sampling at Inference
Uses a Denoising Diffusion Probabilistic Model (DDPM) to generate voxelized shapes by learning a parameterized Markov chain that produces novel samples after finite time steps [G]. It sets itself apart from direct latent decoding methods by iteratively refining noise into structured voxel grids [G]. Choose it when high-fidelity shape generation requires iterative refinement over direct mapping [G]. [18300-ddpm-sampling-at-inference.md]

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Enables high-fidelity novel view synthesis by leveraging the explicit shape representation of the voxel grid [S1, unofficial][S2].
*   **When to use:** When generating diverse 3D shapes within a category and requiring high-quality novel views [S1, unofficial][S2].

## Background
Sharf was introduced by [RMBF21] as a method to generate voxelized shapes of objects in a category, which condition a higher resolution neural radiance field for novel view synthesis [S1, unofficial][S2]. It builds on the idea of using latent codes to represent 3D structures, extending it to include explicit voxel-based shape generation [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
