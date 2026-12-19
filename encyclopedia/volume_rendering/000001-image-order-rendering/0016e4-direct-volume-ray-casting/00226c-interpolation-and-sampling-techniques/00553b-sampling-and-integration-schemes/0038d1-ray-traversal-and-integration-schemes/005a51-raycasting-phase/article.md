# Raycasting Phase

Also called: Two-Pass Raycasting with Back-Face Depth Buffering

## Overview
The Raycasting Phase integrates optical properties along rays to produce pixel colors in image-order volume rendering [S1]. It is distinguished from sibling methods by its specific implementation as a two-pass OpenGL-based technique that uses back-face depth buffering to determine ray entry points and step vectors, avoiding explicit ray-triangle intersection tests for the volume bounds [S2].

## How it works

### Inputs and Outputs
*   **Inputs:** Volumetric dataset (scalar field) [S1]. Camera parameters (view and projection matrices) [G]. Rendering parameters: step length $d$, slab thickness ($2d$), transfer function, and shading model (e.g., Phong) [S1, S2]. Auxiliary buffers from Pass 1: front-facing texture coordinates and back-facing depth/coordinates [S2].
*   **Outputs:** Rendered image (color and opacity per pixel) [S1]. Intermediate fragment buffers for distributed/hybrid implementations [S1].

### Data Structures
*   **Auxiliary Buffers (Pass 1 Output):** `FrontFacingTexCoords`: texture storing 3D texture coordinates $(u, v, w)$ for the front intersection of the volume bounding box [S2]. `BackFacingBuffer`: texture storing depth or coordinates for the back intersection, used to validate if a ray intersects the volume [S2].
*   **Ray Parameters:** Step vector $\vec{s}$: derived from the difference between back and front coordinates, scaled by step length $d$ [S2]. Number of iterations $N$: determined by the ray length divided by $d$ [S2].

### Algorithm Steps

The method consists of two rendering passes using OpenGL extensions (specifically `GL_ARB_draw_buffers` and back-face culling) [S2].

**Pass 1: Depth Buffering and Coordinate Extraction** [S2]
1.  Bind the front-facing and back-facing auxiliary buffers as render targets [S2].
2.  Project a viewport-filling quadrilateral (or the volume bounding box geometry) onto the screen [S2].
3.  Enable back-face culling [S2].
4.  Render the geometry to populate the `BackFacingBuffer` with depth/coordinate data for the rear surface [S2].
5.  Disable back-face culling (or render front faces) to populate the `FrontFacingTexCoords` with entry coordinates [S2].
    *   *Note:* The exact mechanism relies on the GPU's ability to distinguish front vs. back faces via the back-face register [S2].

**Pass 2: Ray Integration and Shading**
1.  Bind `FrontFacingTexCoords` and `BackFacingBuffer` to distinct texture units [S2].
2.  Project a viewport-filling quadrilateral [S2].
3.  For each pixel (fragment):
    a.  Fetch the back-facing coordinate/depth from `BackFacingBuffer` [S2].
    b.  If the back-facing coordinate is invalid (no intersection), discard the fragment [S2].
    c.  Otherwise, fetch the front-facing coordinate from `FrontFacingTexCoords` [S2].
    d.  Compute the step vector $\vec{s}$ along the ray according to the predefined step length $d$: [S2]
        $$ \vec{s} = \text{normalize}(\vec{p}_{back} - \vec{p}_{front}) \cdot d $$
    e.  Calculate the total number of iterations $N$ to proceed: [S2]
        $$ N = \left\lfloor \frac{\|\vec{p}_{back} - \vec{p}_{front}\|}{d} \right\rfloor + 1 $$
    f.  Initialize the current position $\vec{p}_{curr} = \vec{p}_{front}$ [G].
    g.  Initialize accumulated color $C_{acc} = (0,0,0,0)$ and opacity $A_{acc} = 0$ [G].
    h.  **Integration Loop:** For $i = 0$ to $N-1$: [G]
        i.  Sample the volume at $\vec{p}_{curr}$ using trilinear interpolation to get density $\rho$ [S1].
        ii. Apply the transfer function to map $\rho$ to opacity $\alpha$ and color $C_{vol}$ [G].
        iii. Apply shading (e.g., Phong model) to $C_{vol}$ based on the gradient at $\vec{p}_{curr}$ [S1].
        iv. Perform front-to-back compositing: [G]
            $$ C_{acc} = C_{acc} + C_{vol} \cdot \alpha \cdot (1 - A_{acc}) $$
            $$ A_{acc} = A_{acc} + \alpha \cdot (1 - A_{acc}) $$
        v.  Advance position: $\vec{p}_{curr} = \vec{p}_{curr} + \vec{s}$ [G].
    i.  Write $C_{acc}$ to the final color buffer [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import Tuple, List

def raycasting_phase(front_tex: List[Tuple[float, float, float]], back_tex: List[Tuple[float, float, float]],
                     volume_data, step_length_d: float, transfer_function, shading_model) -> List[Tuple[float, float, float, float]]:
    """
    Implements the two-pass raycasting phase.
    front_tex: Texture containing 3D coordinates of front face intersections [S2].
    back_tex: Texture containing depth/coordinates of back face intersections [S2].
    volume_data: 3D scalar field for trilinear sampling [S1].
    step_length_d: Predefined step length for integration [S2].
    """
    results = []
    for pixel_uv in range(len(front_tex)):
        back_coord = back_tex[pixel_uv]
        if not back_coord.is_valid:
            results.append((0.0, 0.0, 0.0, 0.0))
            continue
        front_coord = front_tex[pixel_uv]
        ray_vector = (back_coord.x - front_coord.x, back_coord.y - front_coord.y, back_coord.z - front_coord.z)
        ray_length = math.sqrt(ray_vector[0]**2 + ray_vector[1]**2 + ray_vector[2]**2)
        num_steps = int(ray_length / step_length_d) + 1
        if num_steps <= 0:
            results.append((0.0, 0.0, 0.0, 0.0))
            continue
        inv_len = 1.0 / ray_length
        step_vector = (ray_vector[0] * inv_len * step_length_d,
                       ray_vector[1] * inv_len * step_length_d,
                       ray_vector[2] * inv_len * step_length_d)
        current_pos = front_coord
        acc_color = (0.0, 0.0, 0.0, 0.0)
        acc_opacity = 0.0
        for i in range(num_steps):
            density = volume_data.sample_trilinear(current_pos)
            alpha, base_color = transfer_function(density)
            gradient = volume_data.compute_finite_differences(current_pos)
            shaded_color = shading_model(base_color, gradient)
            factor = alpha * (1.0 - acc_opacity)
            acc_color = (acc_color[0] + shaded_color[0] * factor,
                         acc_color[1] + shaded_color[1] * factor,
                         acc_color[2] + shaded_color[2] * factor, acc_color[3])
            acc_opacity = acc_opacity + factor
            current_pos = (current_pos.x + step_vector[0],
                           current_pos.y + step_vector[1],
                           current_pos.z + step_vector[2])
        results.append(acc_color)
    return results
```

### Parameters and Typical Values
*   **Step Length ($d$):** Determines sampling density [S2]. Smaller $d$ increases accuracy but raises $N$ and runtime [G].
*   **Slab Thickness:** Defined as $2d$ in some implementations, grouping samples for pre-integration [S2].
*   **Concurrency:** Strong scaling tested up to 216,000 cores [S1]. Weak scaling tested up to 216,000 cores [S1].
*   **Measurement Protocol:** Use ten different views and report the average runtime to understand average behavior [S1].

### Edge Cases and Pitfalls
*   **Performance Variance:** The final raycasting time is determined by the runtime of the thread that takes the most integration steps, which depends on the view and decomposition geometry interaction [S1].
*   **Perspective Projection:** Causes variation in the number of samples each thread must calculate [S1]. This variation increases at scale as each core operates on a smaller portion of the view frustum, accounting for a 20% performance degradation [S1].
*   **Memory Overflow:** Increasing image size to $23040^3$ caused temporary buffers for image fragments to overflow [S1]. To accommodate the fragment buffer, data size had to be scaled down to $19200^3$ (7.1 trillion cells) instead of $23040^3$ (12.2 trillion cells) [S1].
*   **Hybrid vs. Distributed Memory:** At higher concurrencies, the interaction between decomposition geometry and camera direction can cause the hybrid-memory implementation to underperform distributed memory by 10% due to irregular block sizes in GPU clusters [S1].
*   **Superlinear Scaling Artifact:** The distributed-memory result at 216,000-way concurrency appears misleadingly superlinear because the data size per core could not be maintained to avoid out-of-memory errors [S1].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Measured Performance
*   **Strong Scaling:** Linear scaling achieved up to 216,000-way concurrency for the raycasting phase with distributed memory [S1].
*   **Weak Scaling:** Hybrid-memory implementation maintained 80% scalability out to 216,000 cores [S1].
*   **Absolute Performance:** At 448-way concurrency with the $4608^3$ dataset, the hybrid/CUDA implementation averaged 1.18s for raycasting [S1].
*   **Relative Cost:** At 216,000 cores, raycasting is less than 20% of the total runtime, with compositing becoming the bottleneck [S1].

### Strengths and Limitations
*   **Strengths:** Avoids explicit ray-triangle intersection for bounding volumes using back-face depth buffering [S2]. Demonstrates good scaling for distributed memory [S1].
*   **Limitations:** Performance is sensitive to view direction and decomposition geometry [S1]. Perspective projection causes load imbalance [S1]. Fragment buffer memory constraints limit maximum resolution [S1].

## Background

### Origin and History
The specific two-pass raycasting technique using back-face depth buffering was described in the context of hybrid parallelism for volume rendering on large multi- and many-core systems [S1, S2]. It leverages OpenGL extensions (`GL_ARB_draw_buffers`) to implement the raycasting phase efficiently on GPUs [S2].

### Usage
This method is used in high-performance volume rendering systems that require efficient integration of volumetric data, particularly in scientific visualization contexts where large datasets (e.g., $4608^3$ cells) are rendered on clusters with hybrid CPU/GPU architectures [S1].

## Sources

[S1] Hybrid Parallelism for Volume Rendering on Large, Multi- and Many-core Systems, https://digital.library.unt.edu/ark:/67531/metadc840908/?q=out-of-core volume rendering, fetched 2026-10-28
[S2] Second Order Pre-Integrated Volume Rendering, https://people.freedesktop.org/~marcheu/pacificvis08.pdf, fetched 2026-10-29
