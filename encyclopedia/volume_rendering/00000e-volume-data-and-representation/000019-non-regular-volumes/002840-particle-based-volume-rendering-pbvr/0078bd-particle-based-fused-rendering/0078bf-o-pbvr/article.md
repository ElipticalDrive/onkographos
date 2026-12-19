# O-PBVR

Also called: Opacity-based Particle-Based Volume Rendering

## Overview
O-PBVR is a particle-based volume rendering technique that generates particles consistent with a density function derived from a transfer function, projects them onto the image plane using a Z-buffer for occlusion, and achieves semi-transparent appearance through an ensemble average [S1, book]. It sets itself apart from its sibling [I-PBVR](24054-i-pbvr-implicit-particle-based-volume-rendering.md) by explicitly modeling particle density and size based on opacity, whereas I-PBVR decomposes cells into tetrahedra and triangles [S1, book]. It solves the artifact problem of visible cell boundaries in [Particle-Based Fused Rendering](24049-particle-based-fused-rendering.md) by treating volume data as a stochastic distribution of opaque particles [S1, book].

## How it works
**Inputs:** Scalar volume data, a user-specified transfer function mapping scalar values to opacity $\alpha$, and image resolution [S1, book].
**Outputs:** A rendered image with semi-transparent appearance [S1, book].

**Data Structures:**
*   **Particle Buffer:** Stores projected particle attributes (position, radius, color) for Z-buffer occlusion testing [S1, book].
*   **Sub-pixel Grid:** Each pixel is divided into sub-pixels to facilitate the ensemble average; the number of divisions is the sub-pixel level [S1, book].

**Parameters:**
*   **Particle Shape:** Spherical [S1, book].
*   **Particle Diameter:** Equal to the side length of a sub-pixel [S1, book].
*   **Sub-pixel Level:** Equals the number of divisions per pixel and determines the number of ensemble iterations [S1, book].

**Steps:**

1.  **Particle Generation:**
    *   Estimate particle density $\rho$ from the transfer function. The density describes the probability that a particle is present at a given point [S1, book].
    *   Calculate the number of particles $N$ in a volume cell as:
        $$N = \int_{\text{Cell}} \rho dv \quad (14)$$
    *   Generate particles cell-by-cell. In each cell, determine particle locations stochastically in the local coordinate system (e.g., barycentric coordinates) [S1, book].
    *   **Metropolis Sampling:** To reduce blocky noise from uniform sampling, use Metropolis sampling. This uses the ratio of density at the current position to that at the candidate position to accept or reject candidate particles [S1, book].
    *   **Radius Adjustment:** If the opacity $\alpha_k$ is changed to $\alpha'_k$, the particle radius $r$ must be adjusted to maintain constant density. The new radius $r'$ is:
        $$r' = r \sqrt{\frac{\log(1 - \alpha_k)}{\log(1 - \alpha'_k)}} \quad (13)$$
        [S1, book]

2.  **Particle Projection:**
    *   Project the generated particles onto the image plane [S1, book].
    *   Store particles in the particle buffer [S1, book].
    *   Perform particle occlusion using a Z-buffer algorithm. This incorporates particle collision effects, preventing some particles from reaching the image plane [S1, book].
    *   Assume particles are completely opaque. No alpha blending or visibility ordering is required during projection [S1, book].

3.  **Ensemble Average:**
    *   Repeat the particle generation and projection steps $N$ times [S1, book].
    *   Accumulate brightness values for each pixel across all iterations [S1, book].
    *   Average the accumulated brightness values to produce the final image, achieving a semi-transparent appearance [S1, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def o_pbvr_render(volume_data, transfer_function, image_width, image_height, sub_pixel_level):
    # Initialize output image and Z-buffer
    rendered_image = [[0.0] * image_width for _ in range(image_height)]
    z_buffer = [[float('inf')] * image_width for _ in range(image_height)]
    # Sub-pixel size equals particle diameter
    sub_pixel_size = 1.0 / sub_pixel_level

    for y in range(image_height):
        for x in range(image_width):
            accumulated_brightness = 0.0
            # Ensemble average repeats generation and projection N times
            for iteration in range(sub_pixel_level):
                # 1. Particle Generation
                # Estimate density field from transfer function
                density_field = [transfer_function(val) for val in volume_data]
                # Calculate number of particles per cell: N = integral of density over cell
                # (Exact integration method not given in the sources.)
                N_particles_per_cell = 1
                # Generate particles cell-by-cell with stochastic locations
                # (Stochastic location generation in local coordinates not given in the sources.)
                particle_pos = (random.random(), random.random(), random.random())
                # Metropolis sampling: uses ratio of density at current to candidate position
                # (Exact Metropolis logic not given in the sources.)
                candidate_pos = (random.random(), random.random(), random.random())
                current_density = density_field[hash(particle_pos) % len(density_field)]
                candidate_density = density_field[hash(candidate_pos) % len(density_field)]
                if candidate_density > 0 and random.random() < candidate_density / current_density:
                    particle_pos = candidate_pos
                # Radius adjustment for opacity change
                # r' = r * sqrt(log(1 - alpha_k) / log(1 - alpha'_k))
                r = sub_pixel_size / 2.0
                alpha_k = 0.5
                alpha_prime_k = 0.8
                r_prime = r * math.sqrt(math.log(1 - alpha_k) / math.log(1 - alpha_prime_k))

                # 2. Particle Projection
                # Project particles onto image plane
                # (Exact projection mapping not given in the sources.)
                proj_x, proj_y, proj_z = int(particle_pos[0] * image_width), int(particle_pos[1] * image_height), particle_pos[2]
                # Z-buffer occlusion
                if 0 <= proj_x < image_width and 0 <= proj_y < image_height:
                    if proj_z < z_buffer[proj_y][proj_x]:
                        z_buffer[proj_y][proj_x] = proj_z
                        # Accumulate brightness (particles are completely opaque)
                        accumulated_brightness += 1.0

            # 3. Ensemble Average
            if sub_pixel_level > 0:
                rendered_image[y][x] = accumulated_brightness / sub_pixel_level
            else:
                rendered_image[y][x] = 0.0
    return rendered_image
```

**Subtopics:**
*   **I-PBVR (Implicit Particle-Based Volume Rendering):** Decomposes cells into tetrahedra and triangles for stochastic rasterization, avoiding explicit particle generation. Choose when cell decomposition is more efficient than particle density estimation. [S1, book] [Link](24054-i-pbvr-implicit-particle-based-volume-rendering.md)

## Operating characteristics
*   **Time Complexity:** Proportional to the number of volume cells, the number of particles per cell (determined by density integral), and the sub-pixel level (ensemble iterations) [S1, book].
*   **Memory Complexity:** Depends on the particle buffer size, which scales with the number of projected particles [S1, book].
*   **Strengths:** No visibility sorting required; handles multiple irregular volumes integrally; avoids cell boundary artifacts [S1, book].
*   **Limitations:** Blocky noise if uniform sampling is used (mitigated by Metropolis sampling); semi-transparent appearance is difficult to produce if the number of projected particles is small (e.g., one per pixel), requiring ensemble average [S1, book].
*   **When to use:** When rendering multiple irregular volumes without visibility sorting is needed, and semi-transparent appearance is desired via ensemble averaging [S1, book].

## Background
O-PBVR was introduced as part of Particle-Based Fused Rendering [S1, book]. It is described in the book "Particle-Based Fused Rendering" [S1, book]. The method uses Metropolis sampling, a technique widely used in chemistry and physics, to improve particle distribution [S1, book].

## Sources
[S1] Particle-Based Fused Rendering, https://doi.org/10.5772/intechopen.81191, fetched 2026-10-26 (book)
