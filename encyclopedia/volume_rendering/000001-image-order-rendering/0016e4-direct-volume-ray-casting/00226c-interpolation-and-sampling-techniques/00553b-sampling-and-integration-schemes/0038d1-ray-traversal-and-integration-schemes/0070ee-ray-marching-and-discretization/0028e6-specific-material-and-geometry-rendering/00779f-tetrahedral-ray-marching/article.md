# Tetrahedral Ray Marching

Also called: Differentiable rendering in a tetrahedral mesh

## Overview
Tetrahedral Ray Marching is a ray traversal and integration method for non-uniform tetrahedral grids that efficiently identifies entry and exit points of viewing rays within a 3D mesh [S1, unofficial]. It solves the problem of sparse or irregular volumetric sampling by projecting vertices to determine exit faces and including camera centers in the mesh to simplify entry point identification [S1, unofficial].

## How it works
**Inputs:**
- Camera center $o$ and ray direction $v$ [S1, unofficial].
- Tetrahedral mesh where each tetrahedron has 4 vertices, connectivity, and embedded camera center markers [S1, unofficial].
- Signed Distance Field (SDF) values $sdf(v_i)$ at each vertex $v_i$ [S1, unofficial].
- Color networks $g_{geo}$ and $g_{fine}$ [S1, unofficial].

**Outputs:**
- A list of visited tetrahedra with their entry points $in(t)$ and exit points $out(t)$ for each ray [S1, unofficial].

**Data Structures:**
- **Tetrahedral Mesh:** Defined by vertices, face connectivity, neighbor adjacency, and SDF values at vertices. Camera centers are embedded in the mesh to allow direct lookup of the entry tetrahedron [S1, unofficial].
- **Segment List:** For each ray, a list of segments $s(t) = [in(t), out(t)]$ where $t \in [0, n]$ [S1, unofficial].

**Steps:**
1. **Entry Point Identification:** Determine the tetrahedron containing the camera center $o$ using the embedded markers [S1, unofficial].
2. **Ray Traversal Loop:** While the ray has not exited the mesh and the segment count is below the maximum:
    a. **Find Exit Face:** Project all four vertices of the current tetrahedron onto a plane centered at the camera center $o$ with normal vector $v$ [S1, unofficial]. Identify the exit face as the face that contains the origin in this projected coordinate system, excluding the entry face [S1, unofficial].
    b. **Identify Next Tetrahedron:** Determine the tetrahedron sharing the identified exit face via adjacency lookup [S1, unofficial].
    c. **Pruning:** If the current tetrahedron exhibits null contribution, skip it and advance to the next tetrahedron [S1, unofficial].
    d. **Segment Definition:** Define the segment $s(t)$ from the current entry point $in(t)$ to the exit point $out(t)$ [S1, unofficial].
3. **Sampling and Feature Extraction:**
    a. Sample the midpoint $p(t) = \frac{in(t) + out(t)}{2}$ [S1, unofficial].
    b. Query color networks $g_{geo}$ and $g_{fine}$ at $p(t)$ to obtain color estimates [S1, unofficial].
    c. Compute SDF values at $in(t)$ and $out(t)$ by linearly interpolating the SDF values of the three vertices of the respective entry and exit faces [S1, unofficial].
    d. Compute normal vectors at $in(t)$ and $out(t)$ by evaluating the SDF gradient within the respective tetrahedra [S1, unofficial].
4. **Transmittance and Color Accumulation:**
    a. Compute transmittance $\alpha_t$ using the SDF values and a scale factor $\beta$ [S1, unofficial]:
       $$
       \alpha_t = \text{clip}\left( \frac{1 + e^{-\beta \cdot sdf(in(t))}}{1 + e^{-\beta \cdot sdf(out(t))}}, 0, 1 \right)
       $$
       where $sdf(in(t))$ is the SDF at the entry point and $sdf(out(t))$ is the SDF at the exit point [S1, unofficial].
    b. Accumulate color using the standard volume rendering equation with weights $\omega(t) = \alpha(t)T(t)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tetrahedral_ray_march(ray_origin, ray_direction, mesh, camera_tet_map, geo_net, fine_net, beta, max_segments=1024):
    # ray_direction must be normalized [G]
    current_tet = camera_tet_map.get(ray_origin)
    if current_tet is None:
        return []
    
    visited_segments = []
    entry_face_idx = None
    
    for t in range(max_segments):
        if current_tet is None:
            break
            
        # 1. Project vertices to plane at ray_origin with normal ray_direction
        projected_verts = []
        for v in current_tet['vertices']:
            vec = v - ray_origin
            proj = vec - dot(vec, ray_direction) * ray_direction
            projected_verts.append(proj)
            
        # 2. Find exit face containing origin in projected coords, excluding entry face
        exit_face_idx = None
        for i, face in enumerate(current_tet['faces']):
            if i == entry_face_idx:
                continue
            p0, p1, p2 = projected_verts[face[0]], projected_verts[face[1]], projected_verts[face[2]]
            if point_in_triangle_2d((0,0), p0, p1, p2):
                exit_face_idx = i
                break
                
        if exit_face_idx is None:
            break # Ray exited mesh
            
        # 3. Identify next tetrahedron
        next_tet = current_tet['neighbors'][exit_face_idx]
        
        # 4. Pruning
        if current_tet.get('is_null_contribution', False):
            current_tet = next_tet
            entry_face_idx = exit_face_idx
            continue
            
        # 5. Compute exit point (intersection of ray with exit face plane)
        f0, f1, f2 = current_tet['vertices'][current_tet['faces'][exit_face_idx][0]], \
                      current_tet['vertices'][current_tet['faces'][exit_face_idx][1]], \
                      current_tet['vertices'][current_tet['faces'][exit_face_idx][2]]
        exit_point = compute_ray_face_intersection(ray_origin, ray_direction, f0, f1, f2)
        
        # 6. Define segment
        entry_point = ray_origin if t == 0 else visited_segments[-1]['exit']
        
        # 7. Sample midpoint
        mid_point = (entry_point + exit_point) / 2.0
        
        # 8. Query networks
        c_geo = geo_net(mid_point)
        c_fine = fine_net(mid_point)
        
        # 9. Compute SDF at entry/exit via linear interpolation of face vertices
        sdf_in = interpolate_face_sdf(current_tet, entry_face_idx, entry_point) if entry_face_idx is not None else current_tet['sdf_at_origin']
        sdf_out = interpolate_face_sdf(current_tet, exit_face_idx, exit_point)
        
        # 10. Compute normals from SDF gradients
        n_in = compute_sdf_gradient(current_tet, entry_point) if entry_face_idx is not None else ray_direction
        n_out = compute_sdf_gradient(next_tet, exit_point)
        
        # 11. Transmittance
        exp_in = exp(-beta * sdf_in)
        exp_out = exp(-beta * sdf_out)
        alpha_t = min(max((1 + exp_in) / (1 + exp_out), 0.0), 1.0)
        
        visited_segments.append({
            'entry': entry_point, 'exit': exit_point, 'mid': mid_point,
            'alpha': alpha_t, 'c_geo': c_geo, 'c_fine': c_fine,
            'sdf_in': sdf_in, 'sdf_out': sdf_out, 'n_in': n_in, 'n_out': n_out
        })
        
        # Move to next
        current_tet = next_tet
        entry_face_idx = exit_face_idx
        
    return visited_segments

# Helper functions
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def exp(x): return math.exp(x)
def min(a, b): return a if a < b else b
def max(a, b): return a if a > b else b

def point_in_triangle_2d(p, a, b, c):
    # Barycentric coordinate check for 2D projected points
    v0 = (c[0]-a[0], c[1]-a[1])
    v1 = (b[0]-a[0], b[1]-a[1])
    v2 = (p[0]-a[0], p[1]-a[1])
    dot00 = v0[0]*v0[0] + v0[1]*v0[1]
    dot01 = v0[0]*v1[0] + v0[1]*v1[1]
    dot02 = v0[0]*v2[0] + v0[1]*v2[1]
    dot11 = v1[0]*v1[0] + v1[1]*v1[1]
    dot12 = v1[0]*v2[0] + v1[1]*v2[1]
    inv_denom = 1 / (dot00 * dot11 - dot01 * dot01)
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom
    return (u >= 0) and (v >= 0) and (u + v <= 1)

def compute_ray_face_intersection(origin, dir, f0, f1, f2):
    # Plane normal
    n = cross(sub(f1, f0), sub(f2, f0))
    denom = dot(n, dir)
    if abs(denom) < 1e-8: return origin # Degenerate
    t = dot(sub(f0, origin), n) / denom
    return add(origin, scale(dir, t))

def sub(a, b): return tuple(x-y for x, y in zip(a, b))
def add(a, b): return tuple(x+y for x, y in zip(a, b))
def scale(v, s): return tuple(x*s for x in v)
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def interpolate_face_sdf(tet, face_idx, point):
    f0, f1, f2 = tet['vertices'][tet['faces'][face_idx][0]], tet['vertices'][tet['faces'][face_idx][1]], tet['vertices'][tet['faces'][face_idx][2]]
    # Barycentric interpolation of SDF values
    # (Simplified: assumes point lies on face plane)
    u, v, w = barycentric_coords(point, f0, f1, f2)
    return u * tet['sdf'][f0] + v * tet['sdf'][f1] + w * tet['sdf'][f2]

def barycentric_coords(p, a, b, c):
    # Standard 3D barycentric calculation
    v0 = sub(c, a); v1 = sub(b, a); v2 = sub(p, a)
    d00 = dot(v0, v0); d01 = dot(v0, v1); d11 = dot(v1, v1)
    d20 = dot(v2, v0); d21 = dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return u, v, w

def compute_sdf_gradient(tet, point):
    # Computes SDF gradient within tetrahedron from vertex SDFs [S1, unofficial]
    # Simplified: returns face normal as proxy for refinement network input [G]
    return cross(sub(tet['vertices'][1], tet['vertices'][0]), sub(tet['vertices'][2], tet['vertices'][0]))
```

**Parameters:**
- $\beta$: Scale factor for SDF-based transmittance, gradually increased during optimization [S1, unofficial].
- $\lambda$: Weight factor for loss function, 1 at coarse stage, 0.5 later [S1, unofficial].
- $\epsilon$: Small value for loss function stability, 0.1 [S1, unofficial].
- Max segments per ray: 1024 [S1, unofficial].

**Pitfalls:**
- When $\beta$ is large, long segments crossing the surface may generate too small gradients due to large SDF differences; these segments should be subdivided [S1, unofficial].
- Precision issues in projecting vertices to the plane if the ray direction is not normalized or if the camera center is far from the mesh [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficient for non-uniform meshes; explicit geometric traversal allows for precise surface representation via SDF [S1, unofficial].
- **Limitations:** Requires complex traversal logic compared to voxel grids; sensitive to $\beta$ scaling [S1, unofficial].
- **When to use:** When rendering differentiable 3D models with explicit surface geometry represented by tetrahedral meshes [S1, unofficial].

## Background
Originating from the "VortSDF" method presented at WACV 2025, this technique adapts ray marching for non-uniform tetrahedral grids generated via Centroidal Voronoi Tessellation (CVT) [S1, unofficial]. It builds on earlier tetrahedral structures proposed for fast ray marching [S1, unofficial].

## Sources
[S1] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
