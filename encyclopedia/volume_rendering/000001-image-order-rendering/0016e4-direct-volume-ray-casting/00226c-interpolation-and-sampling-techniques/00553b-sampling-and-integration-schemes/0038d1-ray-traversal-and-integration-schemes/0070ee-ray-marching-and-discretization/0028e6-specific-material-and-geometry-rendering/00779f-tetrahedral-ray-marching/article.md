# Tetrahedral Ray Marching

Also called: Differentiable rendering in a tetrahedral mesh

## Overview
Tetrahedral Ray Marching is a ray traversal and integration method for non-uniform tetrahedral grids, optimized for differentiable volumetric reconstruction using Signed Distance Fields (SDFs) [S1, unofficial]. It efficiently samples points along viewing lines by projecting vertices onto a plane perpendicular to the ray direction to identify exit faces, and embeds camera centers in the mesh for immediate entry point lookup [S1, unofficial]. It differs from sibling methods like [DVGO Density and Color Rendering](12839-dvgo-density-and-color-rendering.md) by operating on explicit tetrahedral primitives with SDF-based transmittance rather than implicit neural fields on regular grids [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A tetrahedral mesh with embedded camera centers; camera position $o$ and direction $v$; two color networks $g_{geo}$ (coarse) and $g_{fine}$ (refinement); scale factor $\beta$ [S1, unofficial].
*   **Outputs:** A list of visited tetrahedra with entry points $in(t)$ and exit points $out(t)$ for each segment $t$; rendered color $C(o, v)$ [S1, unofficial].

**Data Structures:**
*   **Tetrahedral Mesh:** A set of polyhedra filling the 3D space of interest, with camera centers embedded as vertices to facilitate entry lookup [S1, unofficial].
*   **Vertex Data:** Each vertex stores an SDF value. Normal vectors are stored at vertices and interpolated alongside SDF values [S1, unofficial].

**Numbered Steps:**

1.  **Entry Point Identification:** Determine the initial tetrahedron containing the camera center $o$ by leveraging the embedded camera centers in the mesh [S1, unofficial].
2.  **Ray Traversal Loop:** For the current tetrahedron, determine the exit face to advance to the next tetrahedron [S1, unofficial].
    *   Project all 4 vertices of the current tetrahedron onto a plane centered at $o$ with normal $v$ [S1, unofficial].
    *   Identify the exit face as the face containing the origin in this projected coordinate system, excluding the entry face [S1, unofficial].
    *   Calculate intersection points $in(t)$ and $out(t)$ of the ray with the entry and exit faces of the current tetrahedron [S1, unofficial].
    *   If the ray exits the mesh or the maximum number of segments is reached, terminate [S1, unofficial].
    *   Otherwise, move to the adjacent tetrahedron sharing the exit face and repeat [S1, unofficial].
3.  **Pruning:** Prune tetrahedra that exhibit null contribution to the rendered image to speed up computations [S1, unofficial].
4.  **Sampling:** For each segment $t$ defined by $[in(t), out(t)]$, sample a point $p(t)$ at the midpoint:
    $$ p(t) = \frac{in(t) + out(t)}{2} $$
5.  **Feature Extraction:** Compute SDF values for $in(t)$ and $out(t)$ by linearly interpolating the SDF values at the three vertices of the respective entry and exit faces [S1, unofficial]. Compute normal vectors for $in(t)$ and $out(t)$ by linearly interpolating the normals at the vertices of the entry and exit faces [S1, unofficial]. Form the geometric feature $f_{geo}$ using the SDF values [S1, unofficial].
6.  **Color Query:** Query the coarse color network $g_{geo}$ and fine color network $g_{fine}$ at point $p(t)$ to obtain colors $C_{geo}$ and $C_{fine}$ [S1, unofficial].
7.  **Transmittance Calculation:** Compute the alpha (opacity) $\alpha_t$ for the segment using the normalized S-density formulation:
    $$ \alpha_t = \text{clip}\left( \frac{1 + e^{-\beta \cdot \text{sdf}(in(t))}}{1 + e^{-\beta \cdot \text{sdf}(out(t))}}, 0, 1 \right) $$
    where $\text{sdf}(in(t))$ and $\text{sdf}(out(t))$ are the SDF values at the entry and exit points, and $\beta$ is a scale factor [S1, unofficial].
8.  **Accumulation:** Accumulate the color using the standard volume rendering equation:
    $$ C(o, v) = \sum_{t=0}^{n} \omega(t) c(p(t), v) $$
    where $\omega(t) = \alpha(t) T(t)$, $T(t) = \prod_{i<t} (1 - \alpha_i)$, and $c(p(t), v)$ is the color output from the networks [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tetrahedral_ray_marching(camera_center, ray_direction, mesh, g_geo, g_fine, beta):
    """
    camera_center: 3D vector o
    ray_direction: 3D vector v, normalized
    mesh: Object containing tetrahedra, vertex SDFs, vertex normals, adjacency, faces
    g_geo: Coarse color network function
    g_fine: Fine color network function
    beta: Scale factor for SDF transmittance
    """
    
    # 1. Entry Point Identification
    current_tet = mesh.find_tetrahedron_containing(camera_center)
    if current_tet is None:
        return [0.0, 0.0, 0.0], []

    accumulated_transmittance = 1.0
    total_color = [0.0, 0.0, 0.0]
    segments = []
    max_segments = 1024
    segment_count = 0
    
    in_curr = camera_center
    entry_face_indices = None

    while current_tet is not None and segment_count < max_segments:
        segment_count += 1
        
        # 2. Find exit face
        # Project vertices onto plane centered at camera_center with normal ray_direction
        projected_vertices = []
        for v_idx in current_tet.vertex_indices:
            v = current_tet.vertices[v_idx]
            vec = v - camera_center
            proj = vec - dot(vec, ray_direction) * ray_direction
            projected_vertices.append(proj)
            
        # Identify exit face: face containing origin in projected coords (excluding entry face)
        exit_face_indices = None
        for face in current_tet.faces:
            if entry_face_indices is not None and set(face) == set(entry_face_indices):
                continue
            proj_face = [projected_vertices[i] for i in face]
            if point_in_triangle([0.0, 0.0, 0.0], proj_face):
                exit_face_indices = face
                break
                
        if exit_face_indices is None:
            break # Ray did not exit through a face
            
        # Calculate exit point out_curr
        out_curr = intersect_ray_with_plane(camera_center, ray_direction, current_tet, exit_face_indices)
        
        # 3. Pruning: Check null contribution (implementation depends on network output bounds)
        # Not given in the sources.
        
        # 4. Sample midpoint
        p_t = (in_curr + out_curr) / 2.0
        
        # 5. Feature Extraction
        # SDF and normals are linearly interpolated at the three vertices of the entry and exit faces [S1, unofficial]
        sdf_in = interpolate_sdf(in_curr, current_tet, entry_face_indices)
        sdf_out = interpolate_sdf(out_curr, current_tet, exit_face_indices)
        normal_in = interpolate_normal(in_curr, current_tet, entry_face_indices)
        normal_out = interpolate_normal(out_curr, current_tet, exit_face_indices)
        
        # 6. Color Query
        C_geo = g_geo(p_t, sdf_in, sdf_out, normal_in, normal_out)
        C_fine = g_fine(p_t, sdf_in, sdf_out, normal_in, normal_out)
        
        # 7. Transmittance
        exp_in = math.exp(-beta * sdf_in)
        exp_out = math.exp(-beta * sdf_out)
        alpha_t = clamp((1.0 + exp_in) / (1.0 + exp_out), 0.0, 1.0)
        
        # 8. Accumulation
        weight = alpha_t * accumulated_transmittance
        total_color[0] += weight * C_geo[0]
        total_color[1] += weight * C_geo[1]
        total_color[2] += weight * C_geo[2]
        accumulated_transmittance *= (1.0 - alpha_t)
        
        segments.append({
            'p': p_t, 'in': in_curr, 'out': out_curr,
            'C_geo': C_geo, 'C_fine': C_fine, 'alpha': alpha_t
        })
        
        # Move to next tetrahedron
        current_tet = mesh.get_adjacent_tetrahedron(current_tet, exit_face_indices)
        entry_face_indices = exit_face_indices
        in_curr = out_curr
        
        # Subdivision check: If beta is large and SDF diff is large, subdivide
        # The sources do not give the subdivision threshold implementation.

    return total_color, segments

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def intersect_ray_with_plane(origin, direction, tet, face_indices):
    v0, v1, v2 = tet.vertices[face_indices[0]], tet.vertices[face_indices[1]], tet.vertices[face_indices[2]]
    normal = cross(v1 - v0, v2 - v0)
    denom = dot(normal, direction)
    if abs(denom) < 1e-8:
        return origin
    t = dot(normal, v0 - origin) / denom
    return origin + t * direction

def interpolate_sdf(point, tet, face_indices):
    if face_indices is None:
        # Fallback for first segment if camera is inside tet [G]
        indices = tet.vertex_indices[:3]
    else:
        indices = face_indices
    v0, v1, v2 = tet.vertices[indices[0]], tet.vertices[indices[1]], tet.vertices[indices[2]]
    v0v1 = v1 - v0
    v0v2 = v2 - v0
    v0p = point - v0
    d00 = dot(v0v1, v0v1)
    d01 = dot(v0v1, v0v2)
    d11 = dot(v0v2, v0v2)
    d20 = dot(v0p, v0v1)
    d21 = dot(v0p, v0v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-8:
        return tet.vertex_sdf[indices[0]]
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    b3 = 1.0 - b1 - b2
    return b3 * tet.vertex_sdf[indices[0]] + b1 * tet.vertex_sdf[indices[1]] + b2 * tet.vertex_sdf[indices[2]]

def interpolate_normal(point, tet, face_indices):
    if face_indices is None:
        indices = tet.vertex_indices[:3]
    else:
        indices = face_indices
    v0, v1, v2 = tet.vertices[indices[0]], tet.vertices[indices[1]], tet.vertices[indices[2]]
    v0v1 = v1 - v0
    v0v2 = v2 - v0
    v0p = point - v0
    d00 = dot(v0v1, v0v1)
    d01 = dot(v0v1, v0v2)
    d11 = dot(v0v2, v0v2)
    d20 = dot(v0p, v0v1)
    d21 = dot(v0p, v0v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-8:
        return tet.vertex_normals[indices[0]]
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    b3 = 1.0 - b1 - b2
    return b3 * tet.vertex_normals[indices[0]] + b1 * tet.vertex_normals[indices[1]] + b2 * tet.vertex_normals[indices[2]]

def point_in_triangle(pt, tri):
    v0, v1, v2 = tri
    v0v1 = v1 - v0
    v0v2 = v2 - v0
    v0p = pt - v0
    d00 = dot(v0v1, v0v1)
    d01 = dot(v0v1, v0v2)
    d11 = dot(v0v2, v0v2)
    d20 = dot(v0p, v0v1)
    d21 = dot(v0p, v0v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-8:
        return False
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    b3 = 1.0 - b1 - b2
    return b1 >= -1e-8 and b2 >= -1e-8 and b3 >= -1e-8
```

**Parameters:**
*   $\beta$: Scale factor for SDF transmittance, gradually increased during optimization [S1, unofficial].
*   $\lambda$: Weight factor for coarse vs fine color loss, 1 at coarse stage, 0.5 later [S1, unofficial].
*   $\epsilon$: Small value for loss stability, 0.1 [S1, unofficial].
*   Max segments per ray: 1024 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Large $\beta$:** When $\beta$ is large, long segments crossing the surface may generate too small gradients due to large SDF differences between entry and exit points. These segments must be subdivided [S1, unofficial].
*   **Null Contribution:** Tetrahedra with null contribution should be pruned to speed up computation [S1, unofficial].
*   **SDF Interpolation:** SDF values are linearly interpolated within a tetrahedron. Normal vectors are also interpolated [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of tetrahedra intersected by the ray, bounded by the max segments (1024) [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Efficient for non-uniform grids; leverages SDF for smooth transmittance; differentiable end-to-end [S1, unofficial].
*   **Limitations:** Requires a valid tetrahedral mesh; performance degrades if segments are not subdivided when $\beta$ is large; complex traversal logic compared to regular grids [S1, unofficial].
*   **When to use:** Differentiable 3D modeling and reconstruction where non-uniform resolution is beneficial and SDF-based representation is desired [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from research on 3D modeling with Centroidal Voronoi Tessellation (CVT) on Signed Distance Fields [S1, unofficial]. It builds on the concept of using CVT for regular and optimized discretization of 3D space [S1, unofficial]. The ray marching algorithm adapts a 32-bit tetrahedral structure for fast traversal [S1, unofficial]. It is used in differentiable rendering pipelines for volumetric reconstruction [S1, unofficial].

## Sources
[S1] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
