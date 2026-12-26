# Bidirectional Projective Sampling

Also called: Bidirectional projection, Projective sampling with emitter-emitted seed rays

## Overview
Bidirectional Projective Sampling is a boundary sampling method for physics-based differentiable rendering that generates seed rays from both sensors and emitters to initialize a guiding structure, addressing inefficiencies when scenes contain small-area lights at a distance [S1]. It improves upon Zhang et al.'s projective sampling by incorporating rays emitted directly from small-area emitters into the seed ray set during the projection operation, ensuring all successfully projected rays contribute to the guiding structure regardless of emitter size [S1]. Unlike previous methods that rely solely on sensor-spawned rays, which have a near-zero probability of intersecting small-area emitters, this method guarantees intersection by explicitly sampling from the emitter, thereby maximizing contribution to the boundary integral [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry (triangular meshes), emitter definitions (triangular meshes with intensity/distance properties), sensor/camera parameters, differentiating geometry (the shape being optimized or differentiated), background plane definition, and a target number of seed rays $N$ [S1].
*   **Outputs:** An initialized guiding structure containing contributions to the boundary integral, ready for importance sampling [S1].

**Data Structures:**
*   **Guiding Structure:** A data structure storing accumulated contributions from projected rays to support importance sampling of path segments [S1].
*   **Seed Rays:** Defined by origin $\mathbf{o}$, direction $\boldsymbol{\omega}$, and source type ('sensor' or 'emitter') [S1]. Origins remain fixed during projection; directions are determined by the projection result [S1].

**Formulas:**
The method estimates the local formulation of the boundary integral derivative [S1]:
$$
\frac{\partial I}{\partial \pi} = \int_{\partial \mathcal{A}} \int_{S^2} L_i(\mathbf{x}_b, \boldsymbol{\omega}) W_i(\mathbf{x}_b, \boldsymbol{\omega}) \sin \phi \left(\frac{\partial \pi \mathbf{x}_b}{\partial \pi} \cdot \mathbf{n}_b\right) d\boldsymbol{\omega} dl(\mathbf{x}_b) + \int_{\mathcal{A}} \int_{S^1} L_i(\mathbf{x}_b, \phi) W_i(\mathbf{x}_b, \phi) \kappa(\phi) \left(\frac{\partial \pi \mathbf{x}_b}{\partial \pi} \cdot \mathbf{n}_b\right) d\phi dA(\mathbf{x}_b)
$$
Where:
*   $\pi$: Geometric parameters being differentiated [S1].
*   $\mathcal{A}$: The differentiating geometry surface [S1].
*   $\partial \mathcal{A}$: The boundary of the differentiating geometry [S1].
*   $\mathbf{x}_b$: A point on the boundary [S1].
*   $\boldsymbol{\omega}$: Direction in $S^2$ [S1].
*   $L_i$: Incident radiance [S1].
*   $W_i$: Weight function [S1].
*   $\phi$: Angle [S1].
*   $\mathbf{n}_b$: Normal at $\mathbf{x}_b$ [S1].
*   $\kappa(\phi)$: Curvature-related term [S1].

**Parameters:**
*   **Ray Split Ratio:** 30% of seed rays are emitted by emitters, 70% are spawned from the sensor [S1].
*   **Inverse Rendering Remeshing Interval:** Geometry is intermittently remeshed every 20 iterations [S1].
*   **Inverse Rendering Sample Doubling Interval:** The number of samples per pixel is doubled every 200 iterations [S1].

**Numbered Steps:**

1.  **Assign Rays to Emitters:** Determine the number of rays each emitter must generate based on its intensity and distance from the differentiating shape. Closer and stronger emitters receive more rays [S1].
2.  **Sample Emitter Points:** For each emitter ray, sample a triangle on the emitter proportional to its area, then uniformly sample a point within that triangle to serve as the starting point (origin) for the seed ray [S1].
3.  **Sample Geometry Points:** Determine the endpoint of the seed ray by selecting a triangle on the shape being differentiated based on its area and uniformly sampling a point within that triangle [S1].
4.  **Generate Emitter Rays:** Create seed rays connecting the sampled emitter point to the sampled geometry point [S1].
5.  **Generate Sensor Rays:** Generate seed rays from the sensor side. These rays must directly hit the background plane without intersecting any other geometries as the first ray segment [S1].
6.  **Combine Rays:** Combine the emitter-emitted rays and sensor-spawned rays. Use the specified split ratio (30% emitter, 70% sensor) [S1].
7.  **Reflect Sensor Rays:** For sensor rays that hit the background plane, reflect them. These reflected rays affect the geometry being differentiated as the second ray segment [S1].
8.  **Project Rays:** Project the adjusted seed rays onto the geometric boundaries. Use JUMP and WALK strategies for triangular meshes to ensure tangency [S1]. Origins remain fixed; directions are determined by the projection results [S1]. Filter contributions: Only projected rays that intersect the scene emitter (small-area light) are kept to contribute to the guiding structure [S1]. For emitter-emitted rays, all successfully projected rays contribute [S1].
9.  **Initialize Guiding Structure:** Compute the locations of the projected rays within the guiding structure and evaluate their contributions using the integrand in eq. (7) to initialize the guiding structure [S1].
10. **Importance Sampling:** Perform importance sampling of path segments from the initialized guiding structure, complete the segments into full paths, and evaluate their contributions to the boundary integral [S1].

**Pitfalls and Edge Cases:**
*   **Parameterization Artifacts:** Current state-of-the-art boundary sampling methods parameterize the 3D boundary sample space with the first dimension representing mesh edges and the remaining two dimensions representing unit directions. This 1D edge parameterization breaks the continuous connectivity of silhouette edges, causing sparse and high-frequency features in the guiding structure despite the underlying sample space being intrinsically smooth [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

class Ray:
    def __init__(self, origin, direction, source):
        self.origin = origin
        self.direction = direction
        self.source = source  # 'sensor' or 'emitter'

def bidirectional_projective_sampling(scene_emitters, differentiating_geometry, camera, background_plane, num_seed_rays):
    # Step 1: Assign rays to emitters based on intensity and distance [S1]
    emitter_weights = {}
    total_weight = 0.0
    for emitter in scene_emitters:
        dist = min(math.sqrt(sum((emitter.center[i] - v[i])**2 for i in range(3)) for v in differentiating_geometry.vertices))
        weight = emitter.intensity / (dist * dist)
        emitter_weights[emitter] = weight
        total_weight += weight

    target_emitter_rays = int(num_seed_rays * 0.3)
    emitter_assignments = {}
    remaining = target_emitter_rays
    for emitter, weight in emitter_weights.items():
        count = int(target_emitter_rays * (weight / total_weight))
        emitter_assignments[emitter] = count
        remaining -= count
    for i, emitter in enumerate(emitter_weights.keys()):
        if remaining > 0:
            emitter_assignments[emitter] += 1
            remaining -= 1

    emitter_rays = []
    # Steps 2, 3, 4: Generate emitter-emitted seed rays [S1]
    for emitter, count in emitter_assignments.items():
        for _ in range(count):
            emitter_triangle = sample_triangle_by_area(emitter.triangles)
            origin = uniform_sample_triangle(emitter_triangle)

            geo_triangle = sample_triangle_by_area(differentiating_geometry.triangles)
            endpoint = uniform_sample_triangle(geo_triangle)

            direction = normalize(endpoint - origin)
            emitter_rays.append(Ray(origin, direction, 'emitter'))

    # Step 5: Generate sensor-spawned seed rays [S1]
    sensor_ray_count = int(num_seed_rays * 0.7)
    sensor_rays = []
    for _ in range(sensor_ray_count):
        ray = generate_primary_ray_from_camera(camera)
        if ray_plane_intersect(ray, background_plane) and not ray_mesh_intersect(ray, differentiating_geometry):
            sensor_rays.append(ray)

    # Step 6: Combine rays [S1]
    all_seed_rays = emitter_rays + sensor_rays

    # Step 7: Reflect sensor rays that hit background [S1]
    for i, ray in enumerate(all_seed_rays):
        if ray.source == 'sensor' and ray_plane_intersect(ray, background_plane):
            all_seed_rays[i] = reflect_ray(ray, background_plane.normal)

    # Step 8: Project rays onto geometric boundaries [S1]
    guiding_structure = {}
    for ray in all_seed_rays:
        # Project using JUMP and WALK strategies for tangency [G]
        projected_ray = project_ray_onto_boundary(ray, differentiating_geometry)

        # Filter contributions: Only projected rays that intersect the scene emitter are kept [S1]
        # For emitter-emitted rays, all successfully projected rays contribute [S1]
        if ray.source == 'emitter' or ray_mesh_intersect(projected_ray, scene_emitters):
            # Step 9: Compute location and evaluate contribution [S1]
            contribution = evaluate_boundary_integral_contribution(projected_ray, differentiating_geometry)
            guiding_structure[projected_ray.location] = contribution

    # Step 10: Importance sampling is performed later using the structure [S1]
    return guiding_structure

def sample_triangle_by_area(triangles):
    areas = [compute_triangle_area(t) for t in triangles]
    total_area = sum(areas)
    r = random.uniform(0, total_area)
    cumulative = 0.0
    for t, area in zip(triangles, areas):
        cumulative += area
        if r <= cumulative:
            return t
    return triangles[-1]

def uniform_sample_triangle(triangle):
    u, v = random.uniform(0, 1), random.uniform(0, 1)
    if u + v > 1:
        u = 1 - u
        v = 1 - v
    return triangle.v0 + u * (triangle.v1 - triangle.v0) + v * (triangle.v2 - triangle.v0)

def compute_triangle_area(triangle):
    return 0.5 * length(cross(triangle.v1 - triangle.v0, triangle.v2 - triangle.v0))

def project_ray_onto_boundary(ray, geometry):
    # JUMP and WALK strategies for triangular meshes to ensure tangency [G]
    # Standard ray-mesh intersection to find closest hit point
    closest_t = float('inf')
    hit_point = None
    for tri in geometry.triangles:
        t, hit = ray_triangle_intersect(ray.origin, ray.direction, tri)
        if t > 0 and t < closest_t:
            closest_t = t
            hit_point = hit
    if hit_point is not None:
        new_direction = normalize(hit_point - ray.origin)
        return Ray(ray.origin, new_direction, ray.source)
    return ray

def ray_triangle_intersect(origin, direction, tri):
    # Standard Möller–Trumbore algorithm [G]
    v1v0 = tri.v1 - tri.v0
    v2v0 = tri.v2 - tri.v0
    n = cross(direction, v2v0)
    det = dot(v1v0, n)
    if abs(det) < 1e-8: return None, None
    inv_det = 1.0 / det
    s = origin - tri.v0
    u = dot(s, n) * inv_det
    if u < 0 or u > 1: return None, None
    q = cross(s, v1v0)
    v = dot(direction, q) * inv_det
    if v < 0 or u + v > 1: return None, None
    t = dot(v2v0, q) * inv_det
    if t > 1e-8: return t, origin + t * direction
    return None, None

def evaluate_boundary_integral_contribution(projected_ray, geometry):
    # Evaluates contribution using the integrand from the boundary integral formula [G]
    # Source does not specify implementation details.
    return 0.0

def generate_primary_ray_from_camera(camera):
    # Standard pinhole camera ray generation [G]
    u, v = random.uniform(0, 1), random.uniform(0, 1)
    # Simplified: assumes camera at origin looking down -z
    origin = [0, 0, 0]
    direction = normalize([u * 2 - 1, v * 2 - 1, -1])
    return Ray(origin, direction, 'sensor')

def reflect_ray(ray, normal):
    # Standard reflection: r = d - 2(d . n)n [G]
    dot_prod = dot(ray.direction, normal)
    new_direction = [ray.direction[i] - 2 * dot_prod * normal[i] for i in range(3)]
    return Ray(ray.origin, normalize(new_direction), ray.source)

def ray_plane_intersect(ray, plane):
    # Check if ray intersects a plane defined by point and normal [G]
    denom = dot(ray.direction, plane.normal)
    if abs(denom) < 1e-8: return False
    t = dot(plane.point - ray.origin, plane.normal) / denom
    return t > 1e-8

def ray_mesh_intersect(ray, geometry):
    # Check if ray intersects any triangle in geometry [G]
    for tri in geometry.triangles:
        t, _ = ray_triangle_intersect(ray.origin, ray.direction, tri)
        if t is not None and t > 1e-8:
            return True
    return False

def normalize(v):
    return [x / math.sqrt(sum(x**2 for x in v)) for x in v]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def length(v):
    return math.sqrt(sum(x**2 for x in v))
```

## Subtopics

### Direct Projective Path Replay Backpropagation
An integrator designed to handle discontinuities arising when object boundaries move during optimization, using projective sampling to estimate boundary derivatives stably with reduced variance [S2, unofficial]. It reprojects samples generated during the forward pass onto nearby geometry boundaries to estimate the boundary derivative [S2, unofficial]. It rewrites the boundary term of the rendering equation into a local integral over projected samples, removing the need to integrate over the full non-local geometry [S2, unofficial]. Advantages over classical formulations include eliminating the complex non-local domain in boundary derivatives, removing the geometric term $G$ responsible for variance, and simplifying the expression for smooth closed surfaces and polygonal meshes [S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** The method achieves lower variance gradients in the forward differentiable rendering process and better geometry reconstruction quality in the inverse-rendering results compared to state-of-the-art projective-sampling-based methods [S1].
*   **Hardware:** Experiments were conducted on an NVIDIA RTX 3090 graphics card [S1].
*   **Intersection Queries:** Performed using OptiX [S1].
*   **Scaling:** The number of samples per pixel is doubled every 200 iterations during optimization [S1].
*   **Strengths:** Improves efficiency in scenes with small-area emitters (e.g., mobile phone flashlights) by ensuring rays intersect the emitter, which previous methods struggled with [S1].
*   **Limitations:** The underlying guiding structures for triangle meshes can still suffer from sparse and high-frequency features due to the 1D edge parameterization of the boundary sample space [S1].
*   **When to Use:** Use for differentiable rendering of geometry with small-area lights to improve guiding structure quality for importance sampling [S1].
*   **When Not to Use:** Not explicitly stated in the sources.

## Background
*   **Origin:** The method was proposed as an augmentation of previous projective-sampling-based boundary-sampling methods, specifically improving upon Zhang et al.'s method [S1].
*   **History:** It was developed to address the inefficiency of previous methods in scenes with small-area emitters, where the probability of sensor-spawned rays intersecting the emitter approaches zero as the emitter size approaches a point light [S1].
*   **Usage:** Implemented on the `cuda_ad_rgb` backend from Mitsuba 3 using the Dr. Jit framework for forward/reverse-mode AD and GPU kernel compilation [S1].

## Sources
[S1] Bidirectional projective sampling for physics-based differentiable rendering, https://doi.org/10.1016/j.vrih.2025.05.001, fetched 2026-10-27
[S2] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
