# Deformed Space Sampling

Also called: Backward Mapping Sampling, Deformed-to-Canonical Sampling

## Overview
Deformed Space Sampling is a ray sampling strategy for volumetric scenes with deformable geometry [S1]. It decouples spatial traversal from geometric evaluation by sampling along rays in the deformed (current) space and evaluating the volume in the canonical (reference) space [S1]. It differs from [Mip-NeRF 360 Sampling and Training](3393-mip-nerf-360-sampling-and-training.md) by operating in physical space rather than frequency space, and from [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) by separating traversal heuristics from density evaluation [S1].

## How it works
The method uses a backward mapping scheme: ray traversal operates in the deformed domain, while density and color evaluation occurs in the canonical domain [S1].

**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world space [G].
- Inverse deformation field $\mathcal{D}^{-1}(\mathbf{x}, t)$ mapping deformed points to canonical points [S1].
- Canonical evaluator (e.g., neural network or volume grid) for density $\sigma$ and color $\mathbf{c}$ [S1].
- Sampling parameters (number of samples or step size) [G].

**Outputs:**
- Evaluated densities and colors at canonical points along the ray [S1].

**Data Structures:**
- The deformation field is represented as a grid or neural network [S1].
- The ray is parameterized as $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].

**Steps:**
1. **Ray Initialization:** Define the ray $\mathbf{r}(t)$ in world space [G].
2. **Deformed Space Sampling:** Determine sample distances $t_i$ along the ray in the deformed space [S1].
3. **Backward Mapping:** For each sample distance $t_i$, compute the deformed point $\mathbf{p}^d_i = \mathbf{o} + t_i \mathbf{d}$ [G]. Apply the inverse deformation to map it to canonical space: $\mathbf{p}^c_i = \mathcal{D}^{-1}(\mathbf{p}^d_i, t_i)$ [S1].
4. **Canonical Evaluation:** Evaluate volume density $\sigma$ and color $\mathbf{c}$ at $\mathbf{p}^c_i$ using the canonical representation [S1].
5. **Compositing:** Composite the results using standard volume rendering integration [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deformed_space_sampling(ray_origin, ray_direction, time, inverse_deformation, evaluator, num_samples):
    """Samples a ray in deformed space and evaluates in canonical space."""
    # 1. Determine sample distances in deformed space
    # The specific adaptive heuristic is not given in the sources [S1].
    # Standard uniform sampling along the ray is used here as a baseline.
    t_min, t_max = 0.0, 10.0  # Not given in the sources [G].
    sample_distances = [t_min + i * (t_max - t_min) / num_samples for i in range(num_samples)]
    
    canonical_points = []
    densities = []
    colors = []
    
    for t in sample_distances:
        # 2. Compute point in deformed (world) space
        point_deformed = ray_origin + t * ray_direction
        
        # 3. Map to canonical space using inverse deformation
        point_canonical = inverse_deformation(point_deformed, time)
        
        # 4. Evaluate in canonical space
        density, color = evaluator(point_canonical)
        
        canonical_points.append(point_canonical)
        densities.append(density)
        colors.append(color)
        
    return canonical_points, densities, colors
```

**Parameters:**
- The specific adaptive heuristic for sample placement is not detailed in the source [S1].

**Edge Cases:**
- Not given in the sources.

## Subtopics

### [Multi-scale Interactive Ray Sampling](18926-multi-scale-interactive-ray-sampling.md)
Projects high-dimensional interaction features into a compact 4D space using ray sampling to retrieve deformable features from local 4D deformable fields by maximizing sampling probability. It builds on Deformed Space Sampling by factorizing high-dimensional interaction variables into a 4D representation compressed via K-Planes, enabling efficient iterative sampling from coarse to fine scales.

## Operating characteristics
Not given in the sources.

## Background
Deformed Space Sampling is introduced in the context of NeRFshop, a system for editing and rendering neural radiance fields [S1]. The method is part of a broader approach to handling dynamic scenes by leveraging backward mapping to separate the sampling strategy from the geometric evaluation [S1]. The work cites libigl for geometry processing and TetGen for tetrahedralization, indicating a strong connection to mesh-based deformation techniques [S1].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
