# Geometric Initialization

Also called: GRAM Geometric Initialization, Mesh Sampling, Splat Initialization

## Overview
Geometric Initialization initializes 3D Gaussian primitives directly from a retrieved CAD mesh surface rather than from Structure-from-Motion (SfM) sparse point clouds [S2, unofficial]. This approach provides a strong inductive bias by ensuring the initial primitives are tangent to the underlying geometry [S2, unofficial]. It sets apart from standard 3DGS initialization by enforcing strict adherence to known surface geometry, often disabling standard densification or pruning strategies to preserve this initial structure [S2, unofficial].

## How it works
**Inputs:**
- A CAD mesh $M$ (triangle soup) [S2, unofficial].
- Target number of primitives $N_{splats}$ [S2, unofficial].
- Dataset-specific sphere center $C_{sphere}$ [S1].
- Ray sampling resolution $N_{ray}$ (typically 64) [S1].

**Outputs:**
- Initial canonical positions $\mu_{can}^{(i)}$ for $i=1 \dots N_{splats}$ [S2, unofficial].
- Initial surface normals $n_i$ [S2, unofficial].
- Initial rotation quaternions $q_i$ [S2, unofficial].

**Data Structures:**
- **Mesh $M$**: List of triangles with vertices and precomputed face normals [S2, unofficial].
- **Ray**: Defined by origin $o$ and direction $d$ [G].
- **Point Sample**: Tuple $(\mu_{can}, n, q)$ [S2, unofficial].

**Steps:**
1. **Define Sphere Center**: Set the sphere center $C_{sphere}$ based on the dataset [S1]. For FFHQ and Cats, $C_{sphere} = (0, 0, -1.5)$ to center the subject in the $[-1, 1]^3$ cube [S1]. For CARLA, $C_{sphere} = (0, 0, 0)$ to result in hemispherical manifolds [S1].
2. **Generate Initial Isosurfaces (Manifold Case)**: If using a learned manifold, set parameters $\{l_i\}$ to generate initial isosurfaces evenly positioned across the whole 3D volume [S1]. For FFHQ and Cats, set the farthest surface to be a fixed plane to represent the background [S1].
3. **Sample Points from Surface**: Draw an area-weighted uniform random sample of $N_{splats}$ points from the mesh surface $M$ to obtain initial canonical positions $\mu_{can}^{(i)}$ [S2, unofficial].
4. **Recover Surface Normals**: For each sampled point $\mu_{can}^{(i)}$:
   a. Cast a ray from $\mu_{can}^{(i)}$ toward the mesh interior (direction $d_i = C_{sphere} - \mu_{can}^{(i)}$) [S2, unofficial].
   b. Calculate ray-surface intersections by uniformly sampling $N_{ray}$ points along the ray and determining intersections [S1].
   c. Identify the intersected triangle face [S2, unofficial].
   d. Read the triangle normal of the intersected face as $n_i$ [S2, unofficial].
5. **Initialize Rotation**: Initialize the rotation quaternion $q_i$ for each Gaussian to the shortest-arc rotation that aligns the local z-axis with the recovered normal $n_i$ [S2, unofficial]. This creates an oriented disk tangent to the mesh surface [S2, unofficial].
6. **Initialize Radiance and Discriminator (Manifold Case)**: If using a manifold-based approach, initialize the weights of the radiance generator $\Phi$ and the discriminator $D$ following reference [11] [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def geometric_initialization(mesh_triangles, N_splats, sphere_center, ray_samples=64):
    """
    Initialize 3D Gaussian primitives from a CAD mesh.
    
    Args:
        mesh_triangles: List of triangles, each defined as ((x1,y1,z1), (x2,y2,z2), (x3,y3,z3), normal).
        N_splats: Number of initial primitives.
        sphere_center: 3D vector for the sphere center.
        ray_samples: Number of uniform samples along the ray for intersection.
        
    Returns:
        positions: List of (x, y, z)
        normals: List of (x, y, z)
        quaternions: List of (w, x, y, z)
    """
    positions = []
    normals = []
    quaternions = []
    
    # Step 3: Area-weighted uniform random sampling from mesh
    # Implementation detail: Standard barycentric sampling proportional to triangle area [G]
    sampled_points = _area_weighted_sample(mesh_triangles, N_splats)
    
    for point in sampled_points:
        # Step 4a: Define ray direction towards interior
        direction = _normalize(_subtract(sphere_center, point))
        
        # Step 4b & 4c: Ray-surface intersection via uniform sampling [S1]
        hit_triangle = None
        for t in mesh_triangles:
            if _ray_triangle_intersect(point, direction, t, ray_samples):
                hit_triangle = t
                break
        
        # Step 4d: Read triangle normal
        normal = hit_triangle[3] if hit_triangle else _normalize(direction)
        
        # Step 5: Initialize rotation quaternion
        local_z = (0.0, 0.0, 1.0)
        quaternion = _shortest_arc_rotation(local_z, normal)
        
        positions.append(point)
        normals.append(normal)
        quaternions.append(quaternion)
        
    return positions, normals, quaternions

def _area_weighted_sample(triangles, count):
    areas = [_triangle_area(t) for t in triangles]
    total_area = sum(areas)
    points = []
    for _ in range(count):
        r = random.uniform(0, total_area)
        cumulative = 0.0
        for t in triangles:
            cumulative += areas[triangles.index(t)]
            if r <= cumulative:
                u, v = random.random(), random.random()
                if u + v > 1.0:
                    u, v = 1.0 - u, 1.0 - v
                p0, p1, p2 = t[0], t[1], t[2]
                points.append(_add(_add(p0, _multiply(u, _subtract(p1, p0))), _multiply(v, _subtract(p2, p0))))
                break
    return points

def _ray_triangle_intersect(origin, direction, triangle, num_samples):
    # Uniformly sample points along ray to find intersection [S1]
    # Standard analytical ray-triangle intersection is used here for robustness
    v0, v1, v2 = triangle[0], triangle[1], triangle[2]
    e1 = _subtract(v1, v0)
    e2 = _subtract(v2, v0)
    h = _cross(direction, e2)
    a = _dot(e1, h)
    if a > -1e-8 and a < 1e-8:
        return False
    f = 1.0 / a
    s = _subtract(origin, v0)
    u = f * _dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    q = _cross(s, e1)
    v = f * _dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return False
    t = f * _dot(e2, q)
    if t > 1e-8:
        return True
    return False

def _shortest_arc_rotation(v1, v2):
    v1 = _normalize(v1)
    v2 = _normalize(v2)
    dot_val = _dot(v1, v2)
    if dot_val > 0.9999:
        return (1.0, 0.0, 0.0, 0.0)
    elif dot_val < -0.9999:
        if abs(v1[0]) < 0.9:
            perp = _cross((1.0, 0.0, 0.0), v1)
        else:
            perp = _cross((0.0, 1.0, 0.0), v1)
        perp = _normalize(perp)
        return (0.0, perp[0], perp[1], perp[2])
    else:
        axis = _cross(v1, v2)
        axis = _normalize(axis)
        angle = math.acos(dot_val)
        half_angle = angle / 2.0
        w = math.cos(half_angle)
        xyz = _multiply(axis, math.sin(half_angle))
        return (w, xyz[0], xyz[1], xyz[2])

# Helper math functions
def _dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def _cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def _add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def _subtract(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def _multiply(v, s): return (v[0]*s, v[1]*s, v[2]*s)
def _normalize(v):
    l = math.sqrt(_dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l)
def _triangle_area(t):
    return 0.5 * math.sqrt(_dot(_cross(_subtract(t[1], t[0]), _subtract(t[2], t[0])), _cross(_subtract(t[1], t[0]), _subtract(t[2], t[0]))))
```

**Edge Cases and Pitfalls:**
- **Concave Geometry**: Empirical findings suggest that for concave objects (e.g., cats), dropping pose regularization can lead to unstable training and incorrect pose/geometry, known as the "hollow-face illusion" [S1].
- **Densification**: Standard 3DGS densification/pruning strategies (cloning/splitting) are not employed to maintain strict adherence to the CAD surface geometry [S2, unofficial].
- **Parallax Artifacts**: Fixed and limited number of surface manifolds can lead to exaggerated parallax artifacts for contents like hair fringes [S1].

## Operating characteristics
- **Strengths**: Provides a strong initial inductive bias by aligning primitives with known geometry [S2, unofficial]. Robust for digital-twin reconstruction from CAD models [S2, unofficial].
- **Limitations**: Requires a CAD mesh or a learned manifold [S1][S2, unofficial]. Concave geometries may suffer from instability if pose regularization is removed [S1]. Limited number of primitives may cause parallax artifacts [S1].
- **When to use**: When a CAD model is available and strict geometric fidelity is required [S2, unofficial]. When initializing generative radiance manifolds [S1].
- **When not to use**: When only sparse SfM points are available and no mesh is present (standard 3DGS initialization is preferred) [S2, unofficial].

## Background
Geometric Initialization was introduced in the context of CADSplat for sparse-view 3D Gaussian Splatting aided by CAD models [S2, unofficial]. It was also applied in GRAM (Generative Radiance Manifolds) for 3D-aware image generation to initialize manifold predictors [S1]. The method shifts the initialization paradigm from data-driven SfM points to geometry-driven mesh sampling [S2, unofficial].

## Sources
[S1] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27
[S2] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
