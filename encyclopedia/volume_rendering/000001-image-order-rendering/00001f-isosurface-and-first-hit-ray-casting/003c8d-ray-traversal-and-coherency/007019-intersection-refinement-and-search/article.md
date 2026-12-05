# Intersection Refinement and Search
## Overview
This family of methods renders implicit isosurfaces directly from volumetric data by detecting the first ray-surface intersection and refining its position to sub-voxel accuracy, thereby eliminating the "staircasing" artifacts inherent in fixed-step ray marching [G]. It builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) by replacing uniform voxel traversal with hierarchical culling, packet coherence, and list-based restriction to skip empty sub-volumes [G].

## Shared principles
All methods in this family follow a two-phase traversal strategy:
1. **Coarse Detection:** The ray is marched with a fixed step size $h$ (or brick-aligned steps) until a sign change in the scalar field $g(t) = f(\mathbf{o} + t\mathbf{d}) - \tau$ is detected, or the field value crosses the threshold $\tau$ [G].
2. **Refinement:** The interval $[t_a, t_b]$ bracketing the intersection is refined to reduce discretization error [G]. The hit position is computed as $\mathbf{p}_{hit} = \mathbf{o} + t_{hit}\mathbf{d}$ [G].
3. **Shading:** Surface normals are computed via gradients $\nabla f$ (analytic, finite differences, or SDF-specific) and used in local lighting models (Phong/Blinn-Phong) [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersect_refine_search(o, d, volume, tau, step_size, max_refine_iter):
    t = 0.0
    while t < volume.max_t:
        p = o + t * d
        val = volume.sample(p)
        if val >= tau:
            t_a, t_b = t - step_size, t
            for _ in range(max_refine_iter):
                t_mid = (t_a + t_b) / 2.0
                if volume.sample(o + t_mid * d) >= tau:
                    t_b = t_mid
                else:
                    t_a = t_mid
            t_hit = (t_a + t_b) / 2.0
            p_hit = o + t_hit * d
            normal = compute_gradient(volume, p_hit)
            return shade(p_hit, normal)
        t += step_size
    return None

def compute_gradient(volume, p, h=1e-5):
    return normalize(vec3(
        volume.sample(p + vec3(h, 0, 0)) - volume.sample(p - vec3(h, 0, 0)),
        volume.sample(p + vec3(0, h, 0)) - volume.sample(p - vec3(0, h, 0)),
        volume.sample(p + vec3(0, 0, h)) - volume.sample(p - vec3(0, 0, h))
    ))

def shade(p_hit, normal):
    light_dir = normalize(vec3(1.0, 1.0, -1.0))
    diffuse = max(0.0, dot(normal, light_dir))
    return vec3(1.0) * diffuse
```

## Subtopics

### [Volumetric Isosurface Rendering with Intersection Refinement](958-volumetric-isosurface-rendering-with-intersection-refinement.md)
Renders an implicit surface defined by a scalar threshold $\tau$ directly from volumetric data, avoiding explicit polygon mesh extraction. It differs from full volume integration by stopping at the first detected isosurface intersection, and from Marching Cubes by performing surface detection and shading in a single pass. It distinguishes itself from basic ray marching by applying intersection refinement (typically bisection) to the detected crossing point, reducing discretization artifacts caused by fixed step sizes. Choose this for general scalar volumes where analytic gradients are unavailable.

### [Robust Iso-surface Rendering via Bisection and Newton Refinement](1309-robust-iso-surface-rendering-via-bisection-and-newton-refine.md)
Renders volumetric similarity maps by tracing rays to find the first intersection with an isosurface defined by class similarity values, followed by Phong shading. It employs a bisection search for intersection detection after a coarse traversal, optionally refined by Newton's method to achieve sub-pixel accuracy. Unlike methods relying solely on linear interpolation, this approach guarantees robustness through interval arithmetic or Lipschitz-based inclusion functions. Choose this when high precision is required or when the scalar field is defined by a function with known derivatives.

### [GVDB Raycasting with Binary Search Surface Tracing](2189-gvdb-raycasting-with-binary-search-surface-tracing.md)
A GPU-based raycasting method that traces rays through a GVDB sparse voxel dataset to find the first intersection with an isosurface defined by a Signed Distance Field (SDF) channel. It employs a coarse grid-based ray march followed by a binary search refinement to locate the surface, then computes surface normals, shading, and screen-space flow. It is distinguished from sibling methods by its specific integration with the GVDB sparse voxel architecture, utilizing brick-based traversal and explicit SDF gradient computation for shading. Choose this for sparse datasets where brick-based traversal is necessary to maintain performance.

### [Supersegment Search with Spatial Smoothness](23794-supersegment-search-with-spatial-smoothness.md)
An algorithm for finding the first supersegment intersected by a ray in a sorted list $\mathbb{L}_i$ by leveraging the spatial coherence of volume data. It minimizes memory accesses and thread divergence by using the index $p$ of the last intersected supersegment in the previous list $\mathbb{L}_h$ as an initial guess. Unlike standard binary search which seeds at the middle, or linear search which starts at the beginning, this method prunes the search space based on the depth boundaries of the candidate supersegment and its predecessor. Choose this when rendering sorted supersegment lists to minimize memory accesses and thread divergence.

### [Curvature-Adaptive Double Cone Search](24174-curvature-adaptive-double-cone-search.md)
A method to locate a corresponding interface point in a volumetric dataset for each surface point on a CAD model by defining a search region (double cone) based on local surface curvature. It differs from standard ray casting by using the geometric properties of the source mesh (CAD) to adaptively constrain the search space, ensuring that the volumetric interface found is spatially and topologically consistent with the high-curvature features of the model. Choose this when matching CAD models to volumetric interfaces while preserving high-curvature features.

## Background
Not given in the sources.

## Sources
Not given in the sources.
