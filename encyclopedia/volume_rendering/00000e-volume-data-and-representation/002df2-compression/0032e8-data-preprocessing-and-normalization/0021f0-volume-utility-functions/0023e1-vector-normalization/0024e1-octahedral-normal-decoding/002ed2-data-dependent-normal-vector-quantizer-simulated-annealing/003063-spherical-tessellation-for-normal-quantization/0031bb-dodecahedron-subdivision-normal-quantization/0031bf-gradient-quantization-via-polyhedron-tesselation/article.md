# Gradient Quantization via Polyhedron Tesselation

Also called: Dual polyhedron gradient quantization, Gradient Quantization via Icosahedron-Dodecahedron Tesselation, Icosahedron-Dodecahedron Gradient Quantization, Icosahedron-dodecahedron tesselation, Sphere Tesselation for Gradient Quantization

## Overview
Gradient Quantization via Polyhedron Tesselation quantizes the continuous gradient direction space into a finite set of unit vectors by tessellating a unit sphere using the combined vertices of an icosahedron and its dual, the dodecahedron [S1, unofficial][S2][S3, unofficial]. It solves the problem of uneven directional distribution in gradient-based volume rendering, where naive quantization or octahedron-based methods produce clustering artifacts [S1, unofficial][S2][S3, unofficial]. It sets itself apart from [Octahedral Direction Encoding for Gradient Storage](10730-octahedral-direction-encoding-for-gradient-storage.md) by using a dual-polyhedron starting mesh that undergoes less distortion during recursive subdivision, resulting in a more uniform distribution of gradient directions on the sphere [S1, unofficial][S2][S3, unofficial].

## How it works
**Inputs:**
- $k$: Number of recursive subdivision levels (integer $\ge 0$).
- Initial vertex sets: The 12 vertices of a regular icosahedron and the 20 vertices of a regular dodecahedron, both centered at the origin and scaled to the unit sphere [S1, unofficial][S2][S3, unofficial].

**Outputs:**
- A set $G$ of $g$ unit vectors representing quantized gradient directions [S3, unofficial].
- The size of the set is given by $g = 30 \cdot 4^k + 2$ [S1, unofficial][S2][S3, unofficial].

**Data Structures:**
- `Vertices`: A list of 3D coordinates $(x, y, z)$ normalized to unit length.
- `Triangles`: A list of triplets of indices into `Vertices`, defining the faces of the tessellation.

**Steps:**

1. **Initialization**:
   - Construct the vertices of a regular icosahedron inscribed in the unit sphere [G]. Let this set be $V_{ico}$ with $|V_{ico}| = 12$ [G].
   - Construct the vertices of a regular dodecahedron inscribed in the unit sphere [G]. Let this set be $V_{dod}$ with $|V_{dod}| = 20$ [G].
   - Combine the vertices: $V_{start} = V_{ico} \cup V_{dod}$ [G]. The total number of initial vertices is 32 [S1, unofficial][S2][S3, unofficial].
   - Form the initial set of triangles $T_{start}$ using the faces of the combined polyhedra [S2]. The combination yields 60 congruent, but not quite equilateral, triangles [S1, unofficial][S2][S3, unofficial].

2. **Recursive Subdivision**:
   - For $i$ from 1 to $k$:
     - Initialize an empty list $T_{new}$.
     - For each triangle $(v_1, v_2, v_3)$ in $T_{current}$:
       - Calculate the midpoints of the three edges:
         $$ m_{12} = \frac{v_1 + v_2}{\|v_1 + v_2\|} $$
         $$ m_{23} = \frac{v_2 + v_3}{\|v_2 + v_3\|} $$
         $$ m_{31} = \frac{v_3 + v_1}{\|v_3 + v_1\|} $$
         Note: The midpoints are projected back onto the unit sphere to maintain the spherical geometry [S1, unofficial][S2][S3, unofficial].
       - Add the four new triangles formed by the midpoints and original vertices to $T_{new}$:
         $$ (v_1, m_{12}, m_{31}) $$
         $$ (v_2, m_{23}, m_{12}) $$
         $$ (v_3, m_{31}, m_{23}) $$
         $$ (m_{12}, m_{23}, m_{31}) $$
     - Update $T_{current} = T_{new}$.
     - Update $V_{current}$ to include all unique vertices from $T_{current}$ (the original vertices plus all new midpoints) [S1, unofficial][S2][S3, unofficial].

3. **Result Extraction**:
   - The final set of quantized gradient directions $G$ is the set of unique vertices in $V_{current}$ after $k$ levels of refinement [S1, unofficial][S2][S3, unofficial].

**Parameters:**
- $k$: Number of refinement levels. A typical value is $k=4$, which yields $g = 30 \cdot 4^4 + 2 = 7682$ vertices [S1, unofficial][S2][S3, unofficial].

**Edge Cases and Pitfalls:**
- **Precision**: The normalization of midpoint vectors must be performed with sufficient floating-point precision to avoid accumulation of errors, especially for large $k$ [G].
- **Boundary Conditions**: The method assumes the volume center is the origin for texture coordinate mapping, but the gradient quantization itself is independent of the volume bounds [S1, unofficial][S2][S3, unofficial].
- **Degenerate Input**: The method requires the initial icosahedron and dodecahedron to be regular and centered at the origin [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    """Normalize a 3D vector to unit length."""
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0:
        return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def midpoint_on_sphere(v1, v2):
    """Calculate the midpoint of two unit vectors projected onto the unit sphere."""
    sum_v = (v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2])
    return normalize(sum_v)

def generate_gradient_quantization(k):
    """
    Generate quantized gradient directions using icosahedron-dodecahedron tesselation.
    
    Args:
        k (int): Number of refinement levels.
        
    Returns:
        list: A list of unique unit vectors (tuples) representing the quantized gradients.
    """
    # Standard icosahedron vertices (12) [G]
    phi = (1 + math.sqrt(5)) / 2
    inv_phi = 1 / phi
    ico_vertices = [
        (0, inv_phi, phi), (0, -inv_phi, phi), (0, inv_phi, -phi), (0, -inv_phi, -phi),
        (inv_phi, phi, 0), (-inv_phi, phi, 0), (inv_phi, -phi, 0), (-inv_phi, -phi, 0),
        (phi, 0, inv_phi), (-phi, 0, inv_phi), (phi, 0, -inv_phi), (-phi, 0, -inv_phi)
    ]
    ico_vertices = [normalize(v) for v in ico_vertices]
    
    # Standard dodecahedron vertices (20) [G]
    dod_vertices = [
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
        (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
        (0, inv_phi, phi), (0, -inv_phi, phi), (0, inv_phi, -phi), (0, -inv_phi, -phi),
        (inv_phi, phi, 0), (-inv_phi, phi, 0), (inv_phi, -phi, 0), (-inv_phi, -phi, 0),
        (phi, 0, inv_phi), (-phi, 0, inv_phi), (phi, 0, -inv_phi), (-phi, 0, -inv_phi)
    ]
    dod_vertices = [normalize(v) for v in dod_vertices]
    
    # Combine vertices and build index map
    all_vertices = ico_vertices + dod_vertices
    unique_vertices = []
    vertex_to_index = {}
    for v in all_vertices:
        if v not in vertex_to_index:
            vertex_to_index[v] = len(unique_vertices)
            unique_vertices.append(v)
            
    # Initial triangles: The sources state 60 triangles are formed from the combined icosahedron and dodecahedron vertices.
    # The exact face indices are not provided in the sources; standard polyhedron face lists are used [G].
    # We assume `initial_triangles` is a precomputed list of 60 tuples of vertex indices.
    current_triangles = initial_triangles
    
    for _ in range(k):
        new_triangles = []
        for t in current_triangles:
            v1 = unique_vertices[t[0]]
            v2 = unique_vertices[t[1]]
            v3 = unique_vertices[t[2]]
            
            m12 = midpoint_on_sphere(v1, v2)
            m23 = midpoint_on_sphere(v2, v3)
            m31 = midpoint_on_sphere(v3, v1)
            
            for m in [m12, m23, m31]:
                if m not in vertex_to_index:
                    vertex_to_index[m] = len(unique_vertices)
                    unique_vertices.append(m)
            
            idx_m12 = vertex_to_index[m12]
            idx_m23 = vertex_to_index[m23]
            idx_m31 = vertex_to_index[m31]
            
            new_triangles.append((t[0], idx_m12, idx_m31))
            new_triangles.append((t[1], idx_m23, idx_m12))
            new_triangles.append((t[2], idx_m31, idx_m23))
            new_triangles.append((idx_m12, idx_m23, idx_m31))
        
        current_triangles = new_triangles
        
    return unique_vertices
```

## Subtopics

### [Octahedral Direction Encoding for Gradient Storage](10730-octahedral-direction-encoding-for-gradient-storage.md)
Uses uniform fractal subdivision of an octahedron. Chosen when memory is extremely constrained and slight non-uniformity is acceptable.

### [Gradient Quantization for Shading](14556-gradient-quantization-for-shading.md)
Maps gradients to a discrete set for table lookup. Chosen for performance-critical shading where per-voxel lighting is too slow.

## Operating characteristics
- **Time Complexity**: The number of vertices grows as $O(4^k)$ [S1, unofficial][S2][S3, unofficial]. The subdivision step is linear in the number of triangles, which also grows as $O(4^k)$ [S2].
- **Memory Complexity**: The storage for the gradient directions is proportional to the number of vertices, $g = 30 \cdot 4^k + 2$ [S1, unofficial][S2][S3, unofficial]. For $k=4$, this is 7682 vectors.
- **Measured Performance**: For $k=4$, the method yields 7682 vertices, which was used in the source images [S1, unofficial][S2][S3, unofficial].
- **Strengths**: More evenly distributed gradients than octahedron-based methods due to less distortion during subdivision [S1, unofficial][S2][S3, unofficial].
- **Limitations**: Requires precomputation of the tessellation. The number of directions is fixed for a given $k$ [G].
- **When to use**: When high-quality directional lighting is needed in volume rendering and a uniform distribution of gradient directions is critical [G].
- **When not to use**: When memory is extremely limited and a coarser, less uniform quantization (like octahedral) is acceptable [G].

## Background
The method was developed by Van Gelder et al. in 1996/1997 for direct volume rendering with shading via three-dimensional textures [S1, unofficial][S2][S3, unofficial]. It was introduced to address the limitations of previous methods that did not allow for directional lighting effects [S1, unofficial][S2][S3, unofficial]. The method builds on the idea of sphere tessellation, improving upon octahedron and icosahedron-based methods by using the dual polyhedra combination [S1, unofficial][S2][S3, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19970021689: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970021689, fetched 2026-10-26 (unofficial)
[S2] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S3] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
