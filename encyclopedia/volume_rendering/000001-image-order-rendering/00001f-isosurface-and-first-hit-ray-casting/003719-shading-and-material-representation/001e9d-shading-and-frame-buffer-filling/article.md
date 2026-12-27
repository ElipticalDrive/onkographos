# Shading and Frame Buffer Filling

Also called: ISORender, Lambertian shading with no shadows, Packet Ray Casting with Lambertian Shading, Simple Lambertian shading with no shadows is used for fast ray casting of the isosurface, Simple Lambertian shading with no shadows

## Overview
This method performs fast ray casting of an isosurface using simple Lambertian shading with no shadows [S2][S3, unofficial]. It is distinguished from sibling methods by explicitly avoiding deferred normal computation to prevent prohibitive memory and computational costs associated with per-ray cell storage or repeated neighbor-finding [S1, unofficial][S2][S3, unofficial]. While the underlying ray traversal remains single-ray based, the shading phase aggregates rays into packets to exploit parallelism [S1, unofficial][S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A texture `uClosest` containing hit data for each pixel, sampled at fragment coordinates `vPosition` [S1, unofficial]. Uniforms `uLight` (light direction vector) and `uDiffuse` (diffuse color/material property) [S1, unofficial].
*   **Output:** `oColor`, the final fragment color [S1, unofficial].

**Data Structures:**
*   `uClosest`: A texture storing the closest intersection data per pixel, accessed via `vPosition` [S1, unofficial].

**Steps:**
1.  **Sample Hit Position:** Read the closest hit data from the `uClosest` texture using the fragment's texture coordinates `vPosition` [S1, unofficial].
    $$ \text{closest} = \text{texture}(uClosest, vPosition) $$
2.  **Check Intersection:** If the distance component `closest.w` is greater than $0$, an isosurface intersection exists [S1, unofficial]. Otherwise, output white [S1, unofficial].
3.  **Compute Normal:** If an intersection exists, compute the surface normal $\mathbf{n}$ using gradient-based normal estimation [S1, unofficial]. The gradient is computed via central differences with a step size $h = 0.005$ [S1, unofficial].
    $$ \mathbf{n} = \frac{\nabla f(\mathbf{p})}{|\nabla f(\mathbf{p})|} $$
    where $\nabla f(\mathbf{p})$ is the gradient of the scalar field at the hit point $\mathbf{p}$ [S1, unofficial].
4.  **Compute Diffuse Factor:** Calculate the Lambertian diffuse factor using the dot product of the normal $\mathbf{n}$ and the light direction $\mathbf{l}$ (from `uLight`) [S1, unofficial].
    $$ \text{lambert} = \max(\mathbf{n} \cdot \mathbf{l}, 0.0) $$
5.  **Output Color:** Multiply the `uDiffuse` color by the `lambert` factor and output as RGBA with alpha $1.0$ if an intersection exists; otherwise output white [S1, unofficial].
    $$ oColor = \text{vec4}(uDiffuse \times \text{lambert}, 1.0) \quad \text{or} \quad oColor = \text{vec4}(1.0) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment shader logic for Shading and Frame Buffer Filling
# Inputs: v_position (vec2), u_closest (sampler2D), u_light (vec3), u_diffuse (vec3)
# Output: o_color (vec4)

def shading_and_frame_buffer_filling(v_position, u_closest, u_light, u_diffuse):
    # Step 1: Sample closest hit position
    closest = texture(u_closest, v_position)
    
    # Step 2: Check if intersection exists
    if closest.w > 0.0:
        p = closest.xyz
        h = 0.005
        
        # Step 3: Compute normal using central differences [G]
        # Standard gradient estimation for a scalar field volume
        grad_x = sample_scalar(p + vec3(h, 0.0, 0.0)) - sample_scalar(p + vec3(-h, 0.0, 0.0))
        grad_y = sample_scalar(p + vec3(0.0, h, 0.0)) - sample_scalar(p + vec3(0.0, -h, 0.0))
        grad_z = sample_scalar(p + vec3(0.0, 0.0, h)) - sample_scalar(p + vec3(0.0, 0.0, -h))
        normal = normalize(vec3(grad_x, grad_y, grad_z) / (2.0 * h))
        
        # Step 4: Compute Lambertian diffuse factor
        light_dir = normalize(u_light)
        lambert = max(dot(normal, light_dir), 0.0)
        
        # Step 5a: Output shaded color
        o_color = vec4(u_diffuse * lambert, 1.0)
    else:
        # Step 5b: Output white for no hit
        o_color = vec4(1.0)
        
    return o_color

def sample_scalar(p):
    # [G] Standard volume texture lookup for the scalar field value at point p
    return texture(u_scalar_field, p).r
```

**Parameters:**
*   `uLight`: Uniform `vec3` representing the light direction [S1, unofficial].
*   `uDiffuse`: Uniform `vec3` representing the diffuse color/material property [S1, unofficial].
*   `h`: Step size for gradient computation, typically $0.005$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Normal Computation Cost:** Deferring normal computation is avoided due to the prohibitive cost of storing each cell per ray or repeating the neighbor-finding process [S2][S3, unofficial].
*   **Traversal vs. Shading:** The traversal itself does not employ packets; only the ray generation and shading phases use a packet architecture [S2][S3, unofficial].

## Subtopics

### [Lambertian Shading with Packet Architecture](2241-lambertian-shading-with-packet-architecture.md)
This method performs fast, shadow-less Lambertian shading for isosurfaces extracted from thresholded volumes by batching ray generation and shading operations using a packet architecture. It is distinguished from sibling methods by explicitly avoiding deferred normal computation to prevent prohibitive memory and computational costs associated with per-ray cell storage or repeated neighbor-finding. While the underlying ray traversal remains single-ray based, the shading phase aggregates rays into packets to exploit parallelism.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Fast ray casting of the isosurface; batch processing of diffuse shading via packet architecture provides speedup over conventional single-ray tracers [S2][S3, unofficial].
*   **Limitations:** No shadows; simple Lambertian shading only; no indirect lighting [S2][S3, unofficial].
*   **When to use:** When fast isosurface visualization is required and shadow accuracy is not critical [S2][S3, unofficial].

## Background
This method is described in the context of interactive isosurface ray tracing of large octree volumes [S2][S3, unofficial]. It was presented as a practical approach for achieving real-time performance by simplifying the shading model to Lambertian without shadows and optimizing the shading phase through packet batching [S2][S3, unofficial].

## Sources
[S1] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://collections.lib.utah.edu/dl_files/1d/58/1d589a03a725c9d894a3866ad32f1386f0613f9d.pdf, fetched 2026-10-28
[S3] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
