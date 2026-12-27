# Midpoint Subdivision

Also called: Planar Subdivision

## Overview
Midpoint Subdivision is a mesh refinement technique that increases mesh density by inserting new vertices at the midpoints of existing edges [S1, unofficial]. It serves as the geometric foundation for [Surface Subdivision](22545-surface-subdivision.md), which connects these midpoints to form four smaller triangles per original triangle [G]. Unlike adaptive schemes, it preserves the planarity of the original surface geometry by strictly averaging endpoint coordinates [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A triangular mesh defined by a list of vertex positions and a list of edge/triangle connectivity indices.
- Output: A refined mesh with doubled vertex count (per edge) and quadrupled triangle count.

**Data Structures:**
- `Vertex`: A 3D vector $(x, y, z)$ representing position.
- `Edge`: A pair of vertex indices $(v_1, v_2)$.
- `Triangle`: A triplet of vertex indices $(t_1, t_2, t_3)$.

**Steps:**
1. Identify all unique edges in the input mesh [G].
2. For each edge, compute the new vertex position $p$ as the arithmetic mean of its endpoints $v_1$ and $v_2$:
   $$ p = 0.5 \times (v_1 + v_2) $$ [S1, unofficial].
3. Insert $p$ into the vertex list.
4. Replace each original triangle $(a, b, c)$ with four new triangles using the original vertices and the three new midpoints $m_{ab}$, $m_{bc}$, $m_{ca}$: $(a, m_{ab}, m_{ca})$, $(m_{ab}, b, m_{bc})$, $(m_{ca}, m_{bc}, c)$, and $(m_{ab}, m_{bc}, m_{ca})$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def midpoint_subdivision(vertices, edges, triangles):
    new_vertices = []
    edge_to_midpoint_idx = {}
    
    for v1_idx, v2_idx in edges:
        v1 = vertices[v1_idx]
        v2 = vertices[v2_idx]
        midpoint = [(v1[i] + v2[i]) * 0.5 for i in range(3)]
        edge_key = (min(v1_idx, v2_idx), max(v1_idx, v2_idx))
        mid_idx = len(new_vertices)
        new_vertices.append(midpoint)
        edge_to_midpoint_idx[edge_key] = mid_idx
        
    all_vertices = vertices + new_vertices
    offset = len(vertices)
    new_triangles = []
    
    for t1, t2, t3 in triangles:
        e1 = (min(t1, t2), max(t1, t2))
        e2 = (min(t2, t3), max(t2, t3))
        e3 = (min(t3, t1), max(t3, t1))
        
        m12 = offset + edge_to_midpoint_idx[e1]
        m23 = offset + edge_to_midpoint_idx[e2]
        m31 = offset + edge_to_midpoint_idx[e3]
        
        new_triangles.append((t1, m12, m31))
        new_triangles.append((m12, t2, m23))
        new_triangles.append((m31, m23, t3))
        new_triangles.append((m12, m23, m31))
        
    return all_vertices, new_triangles
```

**Parameters:**
- None. The method is deterministic.

**Edge Cases:**
- Non-manifold edges: If an edge is shared by more than two triangles, the midpoint is still computed once, but connectivity must be handled carefully to avoid duplicate vertices or gaps [G].
- Precision: Floating-point errors may accumulate if subdivision is repeated many times [G].

## Subtopics

### [Interpolatory Subdivision Scheme for Smoothing](24376-interpolatory-subdivision-scheme-for-smoothing.md)
This method generates smooth approximations of isosurfaces by applying an interpolatory subdivision scheme to a derived scalar field. It sets itself apart from direct surface smoothing by operating on the underlying scalar field, which avoids self-intersections that can occur when smoothing surfaces with continuous curvature changes directly. It builds on Midpoint Subdivision by generalizing the concept of adding detail to a 3D interpolatory framework. Choose this variant when field-based smoothing is required rather than direct geometric refinement.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Simple implementation; preserves planarity; deterministic [S1, unofficial].
- **Limitations:** Does not smooth geometry; increases mesh size rapidly; not suitable for adaptive refinement without additional logic [G].
- **When to use:** Ideal for uniform mesh densification where planarity and exact midpoint placement are required.
- **When not to use:** Unsuitable for adaptive LOD or smoothing-critical surfaces without post-processing [G].

## Background
Midpoint Subdivision is a fundamental technique in computer graphics for mesh refinement [G]. It is described in the context of high-resolution sparse voxel DAGs and advanced computer graphics implementations [S1, unofficial]. It serves as the base case for more complex subdivision surfaces [G].

## Sources
[S1] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
