# Mesh BVH

Also called: GPU BVH for Triangle Mesh, MeshBVH, TriangleMeshSDF BVH

## Overview
Mesh BVH is a GPU-accelerated bounding volume hierarchy designed for triangle meshes to support efficient distance queries, signed distance field (SDF) computation, and ray-triangle intersections [S1, unofficial][S4]. It serves as the primary acceleration structure for methods requiring fast nearest-point lookups on high-resolution geometry, such as the `isoext.sdf.TriangleMeshSDF` implementation [S1, unofficial]. Unlike general-purpose BVHs that may prioritize ray intersection throughput, this variant is optimized for batched point-to-mesh distance calculations and sign determination, often leveraging hardware ray tracing (e.g., OptiX) for the signing phase [S4]. It distinguishes itself from [IRIS Ray-Geometry Intersection](3250-iris-ray-geometry-intersection.md) by focusing on distance metrics rather than pure intersection, and from [Multi-Hit BVH Traversal](12728-multi-hit-bvh-traversal.md) by typically returning the single closest primitive for distance queries [S1, unofficial][S4].

## How it works
The method constructs a hierarchical tree over a triangle mesh to accelerate queries for the closest point, distance, and topological sign (inside/outside) for arbitrary 3D points [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Vertices $V$: A CUDA tensor of shape $(N_v, 3)$ with `float32` data type, representing mesh vertex positions [S1, unofficial].
    *   Faces $F$: A CUDA tensor of shape $(N_f, 3)$ with `int32` data type, representing vertex indices for each triangle [S1, unofficial].
*   **Outputs:**
    *   `closest`: For input points $P$ of shape $(N, 3)$, returns a tuple:
        *   Distances $D$: Tensor of shape $(N,)$ `float32` [S1, unofficial].
        *   Closest Points $C$: Tensor of shape $(N, 3)$ `float32` [S1, unofficial].
        *   Face IDs $I$: Tensor of shape $(N,)$ identifying the closest triangle [S1, unofficial].
    *   `sign`: For input points $P$, returns a tensor of shape $(N,)$ `float32` with values $+1$ (outside) or $-1$ (inside) [S1, unofficial].
    *   `winding_number`: For input points $P$, returns a tensor of shape $(N,)$ `float32` with value $1$ (inside closed mesh) or $0$ (outside) [S1, unofficial].

### Data Structures
The hierarchy is a binary tree stored in GPU memory (CUDA tensors) [S1, unofficial]. Internal node bounding volumes and leaf triangle references are not given in the sources.

### Algorithm Steps

#### 1. Construction
The constructor takes the vertex tensor $V$ and face tensor $F$ [S1, unofficial]. The exact construction algorithm is not given in the sources.

#### 2. Unsigned Distance Query (`closest`)
Given a batch of query points $P_{query}$:
1.  Traverse the BVH for each point $p \in P_{query}$ to find the closest triangle [S1, unofficial].
2.  For the candidate triangle with vertices $a, b, c$, compute the closest point on the triangle to $p$ using Voronoi region tests [S1, unofficial]:
    *   Let $ab = b - a$, $ac = c - a$, $ap = p - a$ [S1, unofficial].
    *   Compute dot products: $d_1 = ab \cdot ap$, $d_2 = ac \cdot ap$ [S1, unofficial].
    *   If $d_1 \le 0$ and $d_2 \le 0$, the closest point is $a$ [S1, unofficial].
    *   Let $bp = p - b$. Compute $d_3 = ab \cdot bp$, $d_4 = ac \cdot bp$ [S1, unofficial].
    *   If $d_3 \ge 0$ and $d_4 \le d_3$, the closest point is $b$ [S1, unofficial].
    *   Compute $vc = d_1 d_4 - d_3 d_2$. If $vc \le 0$ and $d_1 \ge 0$ and $d_3 \le 0$, the closest point lies on edge $ab$ at $a + ab \frac{d_1}{d_1 - d_3}$ [S1, unofficial].
    *   Let $cp = p - c$. Compute $d_5 = ab \cdot cp$, $d_6 = ac \cdot cp$ [S1, unofficial].
    *   If $d_6 \ge 0$ and $d_5 \le d_6$, the closest point is $c$ [S1, unofficial].
    *   Compute $vb = d_5 d_2 - d_1 d_6$. If $vb \le 0$ and $d_2 \ge 0$ and $d_6 \le 0$, the closest point lies on edge $ac$ at $a + ac \frac{d_2}{d_2 - d_6}$ [S1, unofficial].
    *   Otherwise, the closest point lies in the triangle interior at $a + ab \frac{d_1 d_4 - d_3 d_2}{vb} + ac \frac{d_5 d_2 - d_1 d_6}{vb}$ (barycentric interpolation) [S1, unofficial].
3.  Return the distance $\|p - closest\_point\|$, the closest point coordinates, and the face ID [S1, unofficial].

#### 3. Sign Determination (`sign`)
To determine if a point is inside or outside:
1.  **Watertight Check:** If the mesh is known to be watertight, the sign can be determined by the dot product of the view direction and the normal of the closest triangle found in step 2. However, this is disabled by default due to incompatibility with non-watertight meshes [S4].
2.  **Stab Ray Method (General):**
    *   Trace 32 "stab rays" distributed uniformly over the sphere using a Fibonacci lattice [S4].
    *   Each ray is pseudorandomly and independently offset for every training position [S4].
    *   Use NVIDIA ray tracing hardware (OptiX 7) for ray-triangle intersections [S4].
    *   If any ray reaches infinity (no intersection), the point is marked **outside** ($+1$) [S4].
    *   If all rays intersect the mesh, the point is marked **inside** ($-1$) [S4].

#### 4. Winding Number (`winding_number`)
Returns $1$ if the point is inside a closed mesh, $0$ otherwise [S1, unofficial]. This is typically computed via the same ray casting logic as `sign`, counting intersections or using the stab ray method [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def ray_triangle_intersect(origin, direction, a, b, c):
    """Standard Möller-Trumbore intersection test. Returns (hit, t)."""
    edge1 = b - a
    edge2 = c - a
    h = torch.cross(direction, edge2)
    a_inv = 1.0 / torch.dot(edge1, h)
    s = origin - a
    u = torch.dot(s, h) * a_inv
    if u < 0.0 or u > 1.0:
        return False, 0.0
    q = torch.cross(s, edge1)
    v = torch.dot(direction, q) * a_inv
    if v < 0.0 or u + v > 1.0:
        return False, 0.0
    t = torch.dot(edge2, q) * a_inv
    if t > 1e-6:
        return True, t
    return False, 0.0

def closest_point_triangle(p, a, b, c):
    """Computes closest point on triangle abc to point p [S1, unofficial]."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = torch.dot(ab, ap)
    d2 = torch.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3 = torch.dot(ab, bp)
    d4 = torch.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5 = torch.dot(ab, cp)
    d6 = torch.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + ac * (d2 / (d2 - d6))
    # Interior
    return a + ab * ((d1 * d4 - d3 * d2) / vb) + ac * ((d5 * d2 - d1 * d6) / vb)

class MeshBVH:
    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor):
        """
        vertices: (N_v, 3) float32 CUDA tensor
        faces: (N_f, 3) int32 CUDA tensor
        """
        self.vertices = vertices
        self.faces = faces
        # [G] Construct BVH structure on GPU. Implementation details depend on the specific builder.

    def _traverse_bvh(self, points):
        """Walks the BVH to find the closest face index for each query point."""
        # [G] Standard BVH traversal logic. Returns face_ids tensor of shape (N,)
        pass

    def closest(self, points: torch.Tensor) -> tuple:
        """
        points: (N, 3) float32 CUDA tensor
        Returns: distances (N,), closest_points (N, 3), face_ids (N,)
        """
        face_ids = self._traverse_bvh(points)
        tri_verts = self.vertices[self.faces[face_ids]] # (N, 3, 3)
        a, b, c = tri_verts[:, 0], tri_verts[:, 1], tri_verts[:, 2]
        
        closest_pts = torch.stack([
            closest_point_triangle(points[i], a[i], b[i], c[i]) for i in range(len(points))
        ])
        
        distances = torch.norm(points - closest_pts, dim=1)
        return distances, closest_pts, face_ids

    def sign(self, points: torch.Tensor) -> torch.Tensor:
        """
        points: (N, 3) float32 CUDA tensor
        Returns: (N,) float32 tensor: +1 outside, -1 inside
        """
        num_rays = 32
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        all_hits = torch.ones(len(points), dtype=torch.bool)
        
        for i in range(num_rays):
            y = math.sqrt(1.0 - (2.0 * i + 1.0) / num_rays)
            x = math.cos(2.0 * math.pi * i * phi)
            z = math.sin(2.0 * math.pi * i * phi)
            direction = torch.tensor([x * y, y, z * y])
            direction = direction / torch.norm(direction)
            
            # Pseudorandom offset per point [S4]
            origins = points + torch.randn_like(points) * 1e-4
            
            # Ray-triangle intersection via OptiX 7 or software fallback [S4]
            ray_hits = torch.zeros(len(points), dtype=torch.bool)
            for j in range(len(points)):
                # Check intersection with all triangles (optimized via BVH in practice)
                # Simplified: assume a batched intersection kernel exists
                hit, _ = ray_triangle_intersect(origins[j], direction, 
                                                self.vertices[self.faces[0]], 
                                                self.vertices[self.faces[1]], 
                                                self.vertices[self.faces[2]])
                if hit:
                    ray_hits[j] = True
            
            # If any ray misses, point is outside
            all_hits = all_hits & ray_hits
            
        return torch.where(all_hits, -1.0, 1.0)
```

### Parameters
*   **Number of stab rays:** 32 [S4].
*   **Ray distribution:** Fibonacci lattice with pseudorandom independent offset per point [S4].

### Edge Cases and Pitfalls
*   **Non-watertight meshes:** The normal-based signing method is disabled by default because it is incompatible with typical non-watertight meshes found in the wild [S4]. The stab ray method is used for these cases [S4].
*   **Degenerate Triangles:** The barycentric calculation involves division by `vb` or `vc`. If the triangle is degenerate (area zero), these denominators are zero. A guard must handle this, typically by falling back to vertex distances or treating it as a line/point [S1, G, unofficial].
*   **Precision:** Floating-point precision in distance calculations can affect SDF accuracy. Using `float32` is standard, but `float64` may be needed for high-precision applications [S1, G, unofficial].

## Subtopics

### [Position-Normal Tree](4222-position-normal-tree.md)
A binary tree hierarchy over a triangle mesh where leaves are triangles and internal nodes contain a 3D axis-aligned bounding box (AABB) over positions and a bounding cone over shading normals for all descendants. It stores position and normal information for boundary triangles to enable hierarchical pruning of refractive path searches. It is distinguished from interval-based refinement by prioritizing speed over guaranteed convergence, typically running 2 to 5 times faster while producing visually equivalent results. Choose this when refractive path tracing requires fast normal-based pruning.

### [Voxel Mesh Ray Intersection via BVH](6900-voxel-mesh-ray-intersection-via-bvh.md)
A raycasting method for voxel meshes that traverses a grid of oriented sub-cubes to find intersections with voxel geometry using BVH triangle intersection tests. It differs from its parent [Mesh BVH](1062-mesh-bvh.md) by adding a spatial grid traversal layer that maps ray positions to specific voxel meshes before delegating to the mesh's internal BVH. It differs from siblings like [Position-Normal Tree](4222-position-normal-tree.md) by relying on explicit triangle intersection tests within leaf nodes rather than implicit distance fields. Choose this for voxel-based scenes with explicit triangle geometry.

### [GPU BVH Construction via Cluster Merging](16461-gpu-bvh-construction-via-cluster-merging.md)
This method constructs a Binary Volume Hierarchy (BVH) on the GPU by iteratively merging clusters of triangles. It solves the problem of building hierarchical acceleration structures for ray tracing without CPU-GPU synchronization bottlenecks by using a fully parallel, double-buffered approach involving neighbor finding, prefix scans, and reallocation. It differs from CPU-based top-down or bottom-up builders by keeping all data on the GPU and using a "merge-compact" loop that reduces the number of active clusters by half (approximately) each iteration until a single root remains. Choose this when BVH construction must be fully GPU-accelerated.

### BVH-based Geometric Attribute Correction
Uses a BVH to compute the unsigned distance and barycentric coordinates from interpolated UV-space positions back to the original high-resolution mesh, correcting geometric errors from simplification/remeshing [S2, unofficial]. Query the BVH for the closest face and UVW coordinates, fetch the original triangle vertices, and reconstruct the corrected position via barycentric interpolation [S2, unofficial]. Choose this when high-fidelity geometric attributes are needed from a simplified mesh [S2, unofficial].

### BVH for Blending
A bounding volume hierarchy adapted for the management of the blending operation, used for efficient evaluation of field functions on large skeletons [S3]. Choose this for skeletal animation blending where field evaluation is the bottleneck [S3].

### Efficient Signed Distance to Triangle Mesh
A method to compute the signed distance from a 3D point to a triangle mesh efficiently using a BVH for unsigned distance and ray casting for sign determination [S4]. Construct a BVH for $O(\log N)$ unsigned distance queries, then trace 32 stab rays using a Fibonacci lattice to determine sign [S4]. Use OptiX 7 for ray-triangle intersections for maximum efficiency [S4]. Choose this for high-performance SDF computation on GPUs [S4].

## Operating characteristics
*   **Time Complexity:** Unsigned distance queries are $O(\log N_{triangles})$ on average [S4]. Sign determination traces 32 stab rays per point [S4].
*   **Memory Complexity:** $O(N_{triangles})$ for storing the BVH nodes and triangle references [S1, unofficial].
*   **Performance:** Using OptiX 7 for ray-triangle intersections is over an order of magnitude faster than software triangle BVH for ray-shape intersections on an RTX 3090 GPU [S4].
*   **Strengths:** High performance on GPU, supports batched queries, handles large meshes efficiently [S1, unofficial][S4].
*   **Limitations:** Requires GPU memory for the BVH [S1, unofficial]. Sign determination via stab rays is computationally expensive compared to normal-based signing for watertight meshes [S4].
*   **When to use:** When fast distance queries and SDF computation are needed for triangle meshes on GPU [S1, unofficial][S4].
*   **When not to use:** For CPU-only environments or when the mesh is small enough that linear search is faster [S4, G].

## Background
Mesh BVH was developed as part of the `isoext` library for GPU-based signed distance field computation [S1, unofficial]. It leverages NVIDIA's OptiX 7 framework for hardware-accelerated ray tracing, which was shown to significantly outperform software BVH implementations in the context of Instant Neural Graphics Primitives [S4]. The method is used in applications requiring efficient geometric queries for neural rendering and SDF-based modeling [S1, unofficial][S4].

## Sources
[S1] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S2] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S3] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
[S4] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
