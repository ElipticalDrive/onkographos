# SNeRG Deferred Shading Model
Also called: Deferred Radiance Field Rendering
## Overview
SNeRG is a real-time volumetric rendering method that decomposes a radiance field into a 3D field of densities, diffuse RGB colors, and feature vectors [S1]. It solves the computational bottleneck of traditional NeRFs by reducing MLP evaluations to one per ray, using deferred shading to compute view-dependent appearance from accumulated features [S1]. It differs from [Accumulation Buffer Composite](2368-accumulation-buffer-composite.md) and [Empirical Volume Shading with Indirect Light Approximation](4092-empirical-volume-shading-with-indirect-light-approximation.md) by deferring view-dependent decoding to a lightweight MLP applied after volumetric accumulation [S1].

## How it works
**Inputs:** Camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$; pre-trained block-sparse grid representation of the scene [S1].
**Outputs:** Final pixel color $C$.

**Data Structures:**
The scene is represented as a block-sparse grid [S1]. For any 3D location $\mathbf{x}$, the representation queries eight neighbors on a low-resolution 3D grid and projects $\mathbf{x}$ onto three axis-aligned planes, querying four neighbors on each high-resolution 2D grid [S1]. The resulting features are summed into a single feature vector $\mathbf{t}$ [S1]. This vector is split and nonlinearly mapped into three components: density $\sigma$, diffuse RGB color $c_d$, and a feature vector $\mathbf{f}$ encoding view dependence [S1].

**Steps:**
1. **Volumetric Accumulation:** Sample points $\mathbf{x}_i$ along the ray [G]. Query the grid to obtain density $\sigma_i$, diffuse color $c_{d,i}$, and feature vector $\mathbf{f}_i$ for each sample [S1]. Compute weights $w_i$ using standard volume rendering alpha compositing derived from density $\sigma_i$ and step size $\delta_i$ [G]. Accumulate diffuse color $C_d$ and feature vector $F$:
   $$C_d = \sum_i w_i c_{d,i}$$
   $$F = \sum_i w_i \mathbf{f}_i$$
2. **View-Dependent Decoding:** Pass the accumulated values $C_d$, $F$, and the viewing direction $\mathbf{d}$ into a small MLP $h$ to compute the view-dependent color offset [S1].
3. **Final Color:** Sum the accumulated diffuse color and the view-dependent output:
   $$C = C_d + h(C_d, F, \mathbf{d})$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def query_grid(x):
    # Queries 8 neighbors on low-res 3D grid and 3x4 neighbors on high-res 2D planes.
    # Sums features into t, splits into sigma, c_d, f.
    # Exact interpolation and MLP weights are baked into the grid [S1].
    return sigma, c_d, f

def mlp_decoder(c_d, f, d):
    # Small MLP h taking accumulated diffuse color, feature vector, and view direction.
    # Architecture not specified in sources [S1].
    return view_dependent_color

def render_ray(ray_origin, ray_direction, num_samples, step_size):
    """
    Renders a single ray using the SNeRG deferred shading model.
    Args:
        ray_origin: list of 3 floats, origin of the ray.
        ray_direction: list of 3 floats, direction of the ray.
        num_samples: int, number of samples along the ray.
        step_size: float, distance between consecutive samples.
    Returns:
        C: list of 3 floats, final pixel color.
    """
    C_d_acc = [0.0, 0.0, 0.0]
    F_acc = [0.0, 0.0, 0.0]
    T = 1.0

    # Sampling strategy and near/far plane handling not given in the sources [G].
    for i in range(num_samples):
        x = [ray_origin[j] + ray_direction[j] * (i * step_size) for j in range(3)]
        sigma, c_d, f = query_grid(x)

        alpha = 1.0 - math.exp(-sigma * step_size)
        w = T * alpha

        C_d_acc = [C_d_acc[j] + w * c_d[j] for j in range(3)]
        F_acc = [F_acc[j] + w * f[j] for j in range(3)]

        T *= (1.0 - alpha)

    view_dependent_color = mlp_decoder(C_d_acc, F_acc, ray_direction)
    C = [C_d_acc[j] + view_dependent_color[j] for j in range(3)]
    return C
```

**Parameters:**
- `num_samples`: Not given in the sources.
- `step_size`: Not given in the sources.
- `mlp_decoder`: A small MLP. The sources do not specify the exact architecture (layers, hidden size) of $h$, only that it is "small" [S1].

**Edge Cases:**
- **Precision & Boundaries:** Standard volume rendering transmittance decay applies; if $\sigma$ is zero, $T$ remains unchanged and no color is accumulated [G]. The sources specify a contraction function for unbounded scenes adapted from mip-NeRF 360: $\text{contract}(\mathbf{x}) = \begin{cases} \mathbf{x} & \text{if } \|\mathbf{x}\|_2 \le 1 \\ \left(2 - \frac{1}{\|\mathbf{x}\|_2}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|_2} & \text{otherwise} \end{cases}$ [S1]. Sampling strategies and near/far plane handling are not given in the sources [G].

## Subtopics

### [Neural Deferred Shading](20536-neural-deferred-shading.md)
Neural Deferred Shading is a decoding strategy for radiance fields that models view-dependent appearance using a lightweight shared Multi-Layer Perceptron (MLP) applied per pixel. It separates view-independent opacity from view-dependent color, allowing the network to decode final pixel color from accumulated feature vectors and ray direction without further positional encoding. The method provides an efficient decoding strategy that avoids high-order spherical harmonic bases while maintaining competitive novel-view synthesis quality.

## Operating characteristics
- **Time Complexity:** Reduces MLP evaluations to one per ray (for the decoder) plus grid queries, compared to one MLP evaluation per sample in original NeRF [S1].
- **Memory Complexity:** Uses a block-sparse grid for real-time rendering, which is memory-efficient [S1].
- **Performance:** Enables real-time view synthesis by baking a large MLP into a grid after training [S1].
- **Strengths:** Reduces the computational bottleneck of traditional NeRFs by limiting MLP evaluations to one per ray, and enables real-time rendering by baking the trained MLP into a block-sparse grid [S1].
- **Limitations:** Requires training a large MLP and baking it into a grid before rendering [S1].

## Background
SNeRG was introduced by Hedman et al. in 2021 as part of the MERF (Memory-Efficient Radiance Fields) paper [S1]. It builds on the original NeRF work which parameterized radiance fields using an MLP [S1]. It is used for real-time view synthesis [S1].

## Sources
[S1] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
