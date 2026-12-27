# Explicit Surface to TSDF Conversion

Also called: Explicit Geometry to TSDF, Mesh to TSDF

## Overview
Explicit Surface to TSDF Conversion is a method for converting explicit geometry, such as triangle meshes or oriented point clouds, into a Truncated Signed Distance Field (TSDF) voxel grid [S1]. It solves the problem of representing arbitrary 3D surfaces as a volumetric implicit function suitable for compression and rendering [S1]. It differs from [Projective TSDF Fusion](2658-projective-tsdf-fusion.md) by computing distances directly from geometry rather than fusing depth images [S1].

## How it works
**Inputs:** A set of triangles $\mathcal{T}$ (mesh) or a set of points with normals (oriented point cloud); a global voxel grid definition (origin, resolution, truncation band $\epsilon$) [S1].
**Outputs:** A TSDF voxel grid where each voxel stores a truncated signed distance value and a validity flag [S1].

**Data Structures:**
*   **Triangle:** Defined by vertices $a, b, c \in \mathbb{R}^3$ [S1].
*   **Voxel Center:** $\mathbf{p} \in \mathbb{R}^3$ [S1].
*   **Closest Point Projection:** $\Pi_\tau(\mathbf{p})$ returns the point on triangle $\tau$ closest to $\mathbf{p}$ [S1].

**Steps:**

1.  **Compute Closest-Surface Distance:** For each voxel center $\mathbf{p}$, calculate the Euclidean distance to the closest point on the surface: $d(\mathbf{p}) = \min_{\tau \in \mathcal{T}} \|\mathbf{p} - \Pi_\tau(\mathbf{p})\|_2$ [S1]. To find $\Pi_\tau(\mathbf{p})$, evaluate the barycentric projection $q(v, w) = a + v(b-a) + w(c-a)$ subject to $v \geq 0, w \geq 0, v + w \leq 1$ [S1]. If the orthogonal projection of $\mathbf{p}$ onto the triangle's plane lies within these bounds, it is the closest point; otherwise, project $\mathbf{p}$ onto the three edge segments and select the nearest point [S1].
2.  **Determine Sign:** For watertight meshes with consistent orientation, identify the closest triangle $\tau_\star$ and compute $s(\mathbf{p}) = \text{sign}((\mathbf{p} - \Pi_{\tau\star}(\mathbf{p}))^\top \mathbf{n}_{\tau\star}) d(\mathbf{p})$, where $\mathbf{n}_{\tau\star}$ is the unit normal of $\tau_\star$ [S1]. For oriented point clouds, compute the distance to the closest point and use its normal for the sign [S1]. For non-watertight surfaces, thin sheets, or unreliable normals, use the unsigned-distance offset fallback $s(\mathbf{p}) = d(\mathbf{p}) - \delta$, where $\delta \approx 1\text{--}2$ voxel sizes [S1]. This creates a stable zero level set around the geometry [S1].
3.  **Truncate and Mark Valid:** Truncate the signed distance $s(\mathbf{p})$ to the fixed band $[-\epsilon, \epsilon]$ and mark voxels inside the band as valid [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(u, v):
    return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]

def cross(u, v):
    return (u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0])

def norm(u):
    return math.sqrt(dot(u, u))

def dist_point_to_segment(p, a, b):
    ap = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
    ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
    ab_len_sq = dot(ab, ab)
    if ab_len_sq == 0:
        return norm(ap)
    t = max(0.0, min(1.0, dot(ap, ab) / ab_len_sq))
    proj = (a[0]+t*ab[0], a[1]+t*ab[1], a[2]+t*ab[2])
    return norm((p[0]-proj[0], p[1]-proj[1], p[2]-proj[2]))

def project_point_to_segment(p, a, b):
    ap = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
    ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
    ab_len_sq = dot(ab, ab)
    if ab_len_sq == 0:
        return a
    t = max(0.0, min(1.0, dot(ap, ab) / ab_len_sq))
    return (a[0]+t*ab[0], a[1]+t*ab[1], a[2]+t*ab[2])

def compute_tsdf_from_mesh(voxel_centers, triangles, epsilon, use_offset_fallback=False):
    tsdf_values = []
    valid_mask = []
    for p in voxel_centers:
        min_dist = float('inf')
        closest_proj = None
        closest_normal = None
        for tri in triangles:
            a, b, c = tri
            n = cross((b[0]-a[0], b[1]-a[1], b[2]-a[2]), (c[0]-a[0], c[1]-a[1], c[2]-a[2]))
            n_len = norm(n)
            if n_len == 0:
                continue
            n = (n[0]/n_len, n[1]/n_len, n[2]/n_len)
            ap = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
            dist_to_plane = dot(ap, n)
            p_proj_plane = (p[0]-dist_to_plane*n[0], p[1]-dist_to_plane*n[1], p[2]-dist_to_plane*n[2])
            u = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
            v_vec = (c[0]-a[0], c[1]-a[1], c[2]-a[2])
            uu = dot(u, u)
            uv = dot(u, v_vec)
            vv = dot(v_vec, v_vec)
            up = dot(u, (p_proj_plane[0]-a[0], p_proj_plane[1]-a[1], p_proj_plane[2]-a[2]))
            vp = dot(v_vec, (p_proj_plane[0]-a[0], p_proj_plane[1]-a[1], p_proj_plane[2]-a[2]))
            denom = uu * vv - uv * uv
            if abs(denom) < 1e-9:
                continue
            w = (vv * up - uv * vp) / denom
            v = (uu * vp - uv * up) / denom
            if v >= 0 and w >= 0 and v + w <= 1:
                closest_pt = p_proj_plane
                tri_normal = n
            else:
                d_ab = dist_point_to_segment(p, a, b)
                d_bc = dist_point_to_segment(p, b, c)
                d_ca = dist_point_to_segment(p, c, a)
                min_edge_dist = min(d_ab, d_bc, d_ca)
                if min_edge_dist == d_ab:
                    closest_pt = project_point_to_segment(p, a, b)
                elif min_edge_dist == d_bc:
                    closest_pt = project_point_to_segment(p, b, c)
                else:
                    closest_pt = project_point_to_segment(p, c, a)
                tri_normal = n
            dist = norm((p[0]-closest_pt[0], p[1]-closest_pt[1], p[2]-closest_pt[2]))
            if dist < min_dist:
                min_dist = dist
                closest_proj = closest_pt
                closest_normal = tri_normal
        d_p = min_dist
        if use_offset_fallback:
            delta = 1.5
            s_p = d_p - delta
        else:
            vec = (p[0]-closest_proj[0], p[1]-closest_proj[1], p[2]-closest_proj[2])
            dot_prod = dot(vec, closest_normal)
            sign_val = 1.0 if dot_prod >= 0 else -1.0
            s_p = sign_val * d_p
        if abs(s_p) <= epsilon:
            tsdf_values.append(s_p)
            valid_mask.append(True)
        else:
            tsdf_values.append(0.0)
            valid_mask.append(False)
    return tsdf_values, valid_mask
```

## Subtopics

### [Projective TSDF Fusion](2658-projective-tsdf-fusion.md)
Incrementally fuses depth images into a TSDF grid using camera projections. Choose when integrating sensor data rather than static geometry.

### [Mesh-to-TSDF Sequence Encoding Pipeline](3649-mesh-to-tsdf-sequence-encoding-pipeline.md)
Processes temporal sequences of meshes with shared alignment and codec compression. Choose for animated mesh compression.

### [Truncated Signed Distance Fields](7045-truncated-signed-distance-fields.md)
Defines the static TSDF representation and truncation logic. Choose for understanding the underlying data structure.

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Strengths:** Directly handles explicit geometry; robust to non-watertight surfaces via offset fallback [S1].
**Limitations:** Computationally expensive for high-resolution grids and complex meshes without acceleration [G]. Non-watertight fallback produces a "thin offset shell" rather than a precise signed distance [S1].

## Background
Originating from work on implicit surface compression using discrete cosine transforms, this method was described in "Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation" [S1]. It addresses the need to convert scanned or modeled geometry into a format suitable for efficient intra-frame coding [S1].

## Sources
[S1] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
