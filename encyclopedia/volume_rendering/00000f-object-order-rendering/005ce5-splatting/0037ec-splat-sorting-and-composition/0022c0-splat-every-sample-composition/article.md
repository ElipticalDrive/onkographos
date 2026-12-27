# Splat-Every-Sample Composition

Also called: Simple composition, Splat-every-sample

## Overview
Splat-Every-Sample Composition is a volume rendering technique that projects every volumetric sample directly into the final accumulation buffer, bypassing intermediate per-slice buffers [S2, unofficial]. It differs from slice-by-slice composition by eliminating the overhead of per-slice additions, but produces darker images due to incorrect visibility determination [S1, unofficial]. Builds on [Splat Sorting and Composition](8126-splat-sorting-and-composition.md).

## How it works
**Inputs:** A set of volumetric samples $\mathscr{S}$, each defined by position $\mathbf{p}_k$, color $c_k$, intrinsic opacity $\alpha_k$, and kernel width $\sigma_k$. Camera parameters (position $\mathbf{c}$, projection matrix). [G]
**Outputs:** A 2D image buffer $I$ with color values $C(x,y)$. [G]
**Data Structures:** Not given in the sources. [G]

**Steps:**
1. **Depth Metric Calculation:** For each sample $k \in \mathscr{S}$, compute the depth $d_k$ as the Euclidean distance between the camera position $\mathbf{c}$ and the sample's mean position $\mathbf{p}_k$ in global space: $d_k = \| \mathbf{p}_k - \mathbf{c} \|$ [G]. In perspective projections, this may be replaced by the depth along the view ray or the $z$-component in clip space [G].
2. **Sorting:** Sort the splats in descending order of depth $d_k$ (back-to-front) [G]. This ensures correct occlusion via alpha blending [G].
3. **Rasterize and Accumulate:** For each pixel $(x,y)$ in the image, initialize accumulated color $C_{acc} = 0$ and transmittance $T = 1$ [G]. Iterate through the sorted splats. For each splat $i$ overlapping the pixel:
   * Calculate the distance $r$ from the pixel center to the splat center [G].
   * Evaluate the 2D kernel $G(r)$ (typically Gaussian) [G].
   * Compute the splat's opacity at the pixel: $\alpha_i = \alpha_k \cdot G(r)$ [G].
   * Clamp negative color values $c_i$ to zero [S1, unofficial].
   * Update the pixel color: $C_{acc} = C_{acc} + c_i \cdot \alpha_i \cdot T$ [G].
   * Update transmittance: $T = T \cdot (1 - \alpha_i)$ [G].
   * If $T < \epsilon$ (threshold), break loop [G].
4. **Finalize:** Store $C_{acc}$ in the image buffer [G].

**Formulas:**
* Depth: $d_k = \| \mathbf{p}_k - \mathbf{c} \|$
* Opacity: $\alpha_i = \alpha_k \cdot G(r)$
* Color accumulation: $C = \sum_{i \in \mathscr{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$
Where $C$ is the final pixel color, $\mathscr{N}$ is the set of overlapping splats, $c_i$ is the splat color, $\alpha_i$ is the opacity at the pixel, and the product term is the accumulated transmittance from previous splats [S1, unofficial].

**Parameters:** Kernel width $\sigma_k$ (typically 1–3 pixels for EWA splatting) [G]. Transmittance threshold $\epsilon$ (typically $10^{-6}$) [G].

**Edge Cases and Pitfalls:** Precision loss in floating-point accumulation buffers can cause darkening artifacts; using normalized buffers requires alpha-premultiplied blending with source blend factor set to one [S1, unofficial]. Degenerate input (zero kernel width or identical positions) requires fallback handling [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def splat_every_sample(splats, width, height, camera):
    # 1. Transform and Project
    for s in splats:
        s.screen_x, s.screen_y = camera.project(s.position)
        s.depth = camera.get_depth(s.position)
    # 2. Sort back-to-front
    splats.sort(key=lambda s: s.depth, reverse=True)
    # 3. Initialize buffers
    color_buf = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    transmittance_buf = [[1.0 for _ in range(width)] for _ in range(height)]
    # 4. Rasterize and Accumulate
    for s in splats:
        r_max = 3.0 * s.sigma
        min_x = max(0, int(s.screen_x - r_max))
        max_x = min(width, int(s.screen_x + r_max) + 1)
        min_y = max(0, int(s.screen_y - r_max))
        max_y = min(height, int(s.screen_y + r_max) + 1)
        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                dx = x - s.screen_x
                dy = y - s.screen_y
                r_sq = dx*dx + dy*dy
                # Evaluate 2D Gaussian kernel G(r)
                kernel = math.exp(-r_sq / (2.0 * s.sigma * s.sigma))
                # Compute opacity at pixel: alpha_i = alpha_k * G(r)
                alpha_i = s.alpha * kernel
                if alpha_i < 1e-6:
                    continue
                T = transmittance_buf[y][x]
                if T < 1e-6:
                    continue
                # Clamp negative color values to zero
                c_i = tuple(max(0.0, c) for c in s.color)
                # Alpha blending: C_acc = C_acc + c_i * alpha_i * T
                color_buf[y][x] = tuple(c_old * T + c_new * alpha_i for c_old, c_new in zip(color_buf[y][x], c_i))
                # Update transmittance: T = T * (1 - alpha_i)
                transmittance_buf[y][x] *= (1.0 - alpha_i)
    return color_buf
```

## Operating characteristics
* **Performance:** Faster than slice-by-slice composition because it avoids the memory overhead and processing of intermediate per-slice buffers [S1, unofficial].
* **Visual Quality:** Produces darker images due to incorrect visibility determination [S1, unofficial].
* **Memory:** Lower memory usage compared to slice-based methods as no intermediate buffers are required [S2, unofficial].
* **Use Case:** Suitable for real-time applications where performance is critical and slight darkening is acceptable [G]. Not suitable for high-fidelity offline rendering where accurate lighting and occlusion are required [G].
* **Complexity and Scaling:** Not given in the sources. [G]

## Background
Described in the context of hardware-accelerated adaptive EWA volume splatting [S2, unofficial]. It was proposed as a simpler alternative to slice-by-slice composition by rendering splats directly into the accumulation buffer without using an intermediate buffer [S2, unofficial].

## Sources
[S1] Hardwareaccelerated adaptive ewa volume splatting, https://core.ac.uk/works/16783031, fetched 2026-10-28 (unofficial)
[S2] Hardware-Accelerated Adaptive EWA Volume Splatting, https://studylib.net/doc/14460374/hardware-accelerated-adaptive-ewa-volume-splatting, fetched 2026-11-16 (unofficial)
