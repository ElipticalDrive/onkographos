# UNISURF

Also called: UniSurf, Unifying Implicit Surfaces and Radiance Fields, Unifying NeRFs with implicit surfaces

## Overview
UNISURF is a hybrid neural representation that unifies volume rendering (radiance fields) and surface rendering (implicit surfaces) to achieve high-quality geometry and sharp textures without requiring mask supervision [S3, unofficial]. It improves upon standard NeRF by replacing the density function with an occupancy network, offering a more robust representation of surface geometry [S2]. Unlike pure surface rendering which requires mask supervision and suffers from blurry texture mapping, UNISURF provides high-quality novel views and sharp colors by leveraging volume rendering in early optimization stages and surface rendering in later stages [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of posed RGB images $\{I_i\}$, camera poses, and intrinsic parameters [G].
- **Outputs:** A trained occupancy field network $f_{\text{occ}}$ and a color network $f_{\text{color}}$, and a reconstructed 3D mesh extracted via marching cubes [G].

**Data Structures:**
- **Occupancy Network ($f_{\text{occ}}$):** A multi-layer perceptron (MLP) that takes a 3D coordinate $\mathbf{x}$ as input and outputs a scalar occupancy value $o \in [0, 1]$ [G]. The occupancy at the $i^{\text{th}}$ sample corresponds to an indicator of surface presence [S3, unofficial].
- **Color Network ($f_{\text{color}}$):** An MLP that takes the 3D coordinate $\mathbf{x}$ and the viewing direction $\mathbf{d}$ as input and outputs the view-dependent color $\mathbf{c}$ [G].

**Method Steps:**
1. **Ray Sampling with Root Finding:** For a given ray, UNISURF treats the volume as an occupancy field and uses root finding to locate a "surface" intersection point where the occupancy transitions from 0 to 1 [S1, unofficial].
2. **Interval Sampling:** Volume rendering samples are distributed only within a specific interval around the found surface intersection point [S1, unofficial].
3. **Progressive Interval Narrowing:** The width of this sampling interval monotonically decreases over the course of optimization [S1, unofficial].
   - **Early Stage:** The wide interval allows volume rendering to supervise the whole training volume, enabling optimization without mask supervision [S3, unofficial].
   - **Late Stage:** The method uses a narrower interval to more efficiently refine the surface with tightly spaced samples, transitioning towards surface rendering to extract level-set surfaces [S1, unofficial][S3, unofficial].
4. **Rendering:** The final pixel color is computed by integrating the color and occupancy along the sampled points within the interval [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def linspace(start, stop, num):
    if num == 1: return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]

def zeros(n):
    return [0.0] * n

def find_root(f, a, b, tol=1e-4, max_iter=100):
    fa, fb = f(a), f(b)
    if fa * fb > 0: return a
    for _ in range(max_iter):
        m = (a + b) / 2.0
        fm = f(m)
        if abs(fm - 0.5) < tol or (b - a) < tol: return m
        if (fa - 0.5) * (fm - 0.5) < 0: b = m
        else: a = m
    return (a + b) / 2.0

def render_ray(origin, direction, t_near, t_far, net_occ, net_color, t_surf, width):
    t_start = max(t_near, t_surf - width / 2.0)
    t_end = min(t_far, t_surf + width / 2.0)
    num_samples = 32
    t_samples = linspace(t_start, t_end, num_samples)
    rendered_color = zeros(3)
    rendered_depth = 0.0
    T = 1.0
    for i in range(num_samples):
        t = t_samples[i]
        p = [origin[j] + t * direction[j] for j in range(3)]
        o_raw = net_occ(p)
        o = sigmoid(o_raw)
        c = net_color(p, direction)
        delta_t = t_samples[i] - (t_samples[i-1] if i > 0 else t_start)
        if delta_t <= 0: delta_t = 1e-6
        alpha = 1.0 - math.exp(-o * delta_t)
        T *= (1.0 - alpha)
        rendered_color = [rendered_color[j] + T * alpha * c[j] for j in range(3)]
        rendered_depth += T * alpha * t
    return rendered_color, rendered_depth

def train_step(images, poses, net_occ, net_color, t_near, t_far, width_scheduler):
    t_surfaces = []
    for ray in rays:
        t_surf = find_root(lambda t: net_occ(ray.origin + t * ray.direction), t_near, t_far)
        t_surfaces.append(t_surf)
    current_width = width_scheduler.get_width()
    rendered_images = []
    for i, ray in enumerate(rays):
        color, depth = render_ray(ray.origin, ray.direction, t_near, t_far, net_occ, net_color, t_surfaces[i], current_width)
        rendered_images.append(color)
    loss = compute_loss(rendered_images, images)
    loss.backward()
    optimizer.step()
    width_scheduler.decrease()
```

**Parameters:**
- **Interval Width:** Starts wide and monotonically decreases [S1, unofficial]. Typical values not given in sources.
- **Number of Samples:** 32 [G].

**Edge Cases and Pitfalls:**
- **No Eikonal Regularization:** UNISURF does not leverage Eikonal regularization because its underlying model is an occupancy network, not a Signed Distance Field (SDF) [S2].
- **Surface Extraction:** Surfaces extracted from neural densities using marching cubes can be noisy; UNISURF addresses this by using the occupancy network for a more robust representation [S2].

## Operating characteristics
- **Time Complexity:** Not given in sources [G].
- **Memory Complexity:** Not given in sources [G].
- **Strengths:** High-quality geometry and sharp textures without mask supervision [S3, unofficial]. More robust surface representation than standard NeRF densities [S2].
- **Limitations:** Does not use Eikonal regularization, which may limit geometric smoothness compared to SDF-based methods like NeuS [S2].
- **When to use:** When high-quality geometry and sharp textures are needed without access to mask labels [G].
- **When not to use:** When Eikonal regularization is desired for smoother surfaces, or when SDF-based methods are preferred [G].

## Background
UNISURF was proposed by Oechsle et al. in ICCV 2021 [S3, unofficial]. It addresses the issue that surfaces extracted from standard NeRFs are not accurate and depend heavily on the threshold used for extraction [S3, unofficial]. By unifying implicit surfaces and radiance fields, it aims to provide the best of both worlds: the high-quality novel views of volume rendering and the clear surface definition of implicit surfaces [S3, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S3] Lecture 7 – Neural Radiance Fields Prof. Dr., https://virtualhumans.mpi-inf.mpg.de/3DVision25/slides25/pdf/Lecture_07_Neural_Radiance_Fields.pdf, fetched 2026-10-27 (unofficial)
