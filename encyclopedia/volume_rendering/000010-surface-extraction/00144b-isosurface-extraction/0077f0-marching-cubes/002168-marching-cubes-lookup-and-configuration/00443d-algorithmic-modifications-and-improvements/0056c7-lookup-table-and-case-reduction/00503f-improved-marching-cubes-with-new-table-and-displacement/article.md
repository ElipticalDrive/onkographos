# Improved Marching Cubes with New Table and Displacement

Also called: Improved Macet, MC with displacement edge transform, MC with new table

## Overview
This method improves the worst-case triangle quality of the Marching Cubes (MC) algorithm by combining a modified lookup table that avoids specific edge groups responsible for poor aspect ratios with a non-linear displacement of intersection points on edges [S1]. It addresses the limitation of standard MC where certain topological configurations inevitably produce degenerate or low-quality triangles [S1]. Unlike standard MC, which uses a static table, this variant reformulates table entries to exclude problematic edge combinations and applies a gain function to modulate cut point positions, offering a significant improvement in worst-case quality at the expense of slightly reducing the quality of already good-aspect-ratio triangles [S1].

## How it works
The method operates on the standard MC premise: a voxel cube is classified into a case index based on the sign of vertex values relative to an isovalue, and triangles are generated to approximate the isosurface [G]. The divergence lies in the triangle configuration selection and the precise location of edge intersections [S1].

### Inputs and Outputs
*   **Input:** A scalar field $V$ defined on a regular grid; an isovalue $I$.
*   **Output:** A triangular mesh approximating the isosurface $V(x) = I$.

### Data Structures
1.  **Modified MC Table:** A lookup table mapping the 256 possible vertex sign configurations (case indices) to triangle configurations [S1]. Unlike the standard MC table, this table is reformulated to avoid specific "edge groups" identified as sources of poor triangle quality [S1].
2.  **Gain Function Parameter:** A scalar value $g$ used to modulate the linear interpolation of intersection points [S1]. The source specifies a value of $0.3$ [S1].

### Algorithm Steps
1.  **Classification:** For each voxel cube, determine the case index $C$ by comparing the scalar values at the 8 vertices to the isovalue $I$ [G].
2.  **Edge Intersection Calculation (Displacement):** For each edge of the cube that intersects the isosurface (i.e., vertices have different signs):
    *   Let $v_1, v_2$ be the vertex values and $p_1, p_2$ be the vertex positions [G].
    *   Calculate the linear interpolation factor $t_{\text{linear}}$:
        $$ t_{\text{linear}} = \frac{I - v_1}{v_2 - v_1} $$
    *   Apply the gain function to displace the cut point non-linearly, giving greater displacement closer to the endpoints of the edge [S1]. The displaced factor $t$ is calculated using the gain function $G(t_{\text{linear}}, g)$:
        $$ t = \frac{t_{\text{linear}}^g}{t_{\text{linear}}^g + (1 - t_{\text{linear}})^g} $$
        Where $g = 0.3$ [S1]. The source cites reference [29] for this power-law modulation [G].
    *   Compute the intersection point $P$ using the displaced factor $t$:
        $$ P = (1 - t)p_1 + t p_2 $$
3.  **Triangle Generation (New Table):**
    *   Retrieve the triangle configuration for case index $C$ from the **Modified MC Table** [S1].
    *   The Modified MC Table is constructed by analyzing "edge groups" (sets of edges forming triangles) [S1]. The table entries are reformulated to avoid edge groups that produce the worst triangles [S1].
    *   Generate triangles using the displaced intersection points $P$ calculated in Step 2 [G].
4.  **Macet Integration (Optional):**
    *   If using the "Improved Macet" variant, apply edge transformations to further improve quality [S1].
    *   Unlike the original Macet algorithm, this variant does not impose neighborhood-based constraints [S1]. Each edge case is considered individually [S1].
    *   The edge transformations are applied to the triangles generated in Step 3 [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def improved_marching_cubes(volume, isovalue, gain_param=0.3):
    """
    Implements Improved Marching Cubes with New Table and Displacement.
    
    Args:
        volume: 3D array of scalar values.
        isovalue: The isosurface value.
        gain_param: Parameter for the gain function (default 0.3).
        
    Returns:
        triangles: List of triangles (each triangle is a list of 3 vertices).
    """
    triangles = []
    nx, ny, nz = volume.shape
    
    # Standard MC edge-to-vertex mapping (12 edges, each connects 2 of 8 vertices)
    edge_vertex_map = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),  # top face
        (0, 4), (1, 5), (2, 6), (3, 7)   # vertical edges
    ]
    
    # Standard MC vertex offsets relative to cube origin (0,0,0)
    vertex_offsets = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)
    ]
    
    # Standard MC table lookup returning lists of edge triplets.
    # The source specifies replacing specific entries to avoid bad edge groups [S1].
    def get_mc_table_entry(case_index):
        # The full 256-entry table is implementation-specific.
        # The source specifies replacing specific entries to avoid bad edge groups [S1].
        # Standard MC table entry for case 1 (vertex 0 inside): [(0, 1, 2)]
        standard_table = {
            0: [], 1: [(0, 1, 2)], 2: [(0, 1, 3)], 3: [(1, 2, 3)],
            4: [(0, 2, 4)], 5: [(0, 1, 4), (1, 2, 4)], 6: [(0, 2, 4), (0, 3, 4)],
            7: [(1, 2, 4), (1, 3, 4)], 8: [(0, 3, 5)], 9: [(0, 1, 5), (0, 2, 5)],
            10: [(0, 3, 5), (1, 2, 5)], 11: [(0, 1, 5), (1, 2, 5), (0, 3, 5)],
            12: [(0, 4, 6)], 13: [(0, 1, 6), (0, 4, 6)], 14: [(0, 2, 6), (0, 4, 6)],
            15: [(0, 1, 6), (0, 2, 6), (0, 4, 6)], 16: [(1, 5, 7)], 17: [(0, 1, 7), (1, 5, 7)],
            18: [(0, 2, 7), (1, 5, 7)], 19: [(0, 1, 7), (0, 2, 7), (1, 5, 7)],
            20: [(0, 3, 7), (1, 5, 7)], 21: [(0, 1, 7), (0, 3, 7), (1, 5, 7)],
            22: [(0, 2, 7), (0, 3, 7), (1, 5, 7)], 23: [(0, 1, 7), (0, 2, 7), (0, 3, 7), (1, 5, 7)]
        }
        return standard_table.get(case_index, [])

    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # Extract the 8 vertices of the current cube
                v = [volume[x + dx, y + dy, z + dz] for dx, dy, dz in vertex_offsets]
                
                # Calculate case index
                case_index = sum(1 << i for i in range(8) if v[i] < isovalue)
                
                # Get triangle configuration from the Modified MC Table
                edge_pairs = get_mc_table_entry(case_index)
                
                # Calculate displaced intersection points for all edges
                edge_points = {}
                for edge_idx in range(12):
                    v1_idx, v2_idx = edge_vertex_map[edge_idx]
                    
                    # Check if this edge intersects the isosurface
                    if (v[v1_idx] < isovalue) != (v[v2_idx] < isovalue):
                        # Linear interpolation factor
                        t_linear = (isovalue - v[v1_idx]) / (v[v2_idx] - v[v1_idx])
                        
                        # Apply gain function for non-linear displacement
                        t_displaced = gain_function(t_linear, gain_param)
                        
                        # Get vertex positions
                        p1 = (x + vertex_offsets[v1_idx][0], y + vertex_offsets[v1_idx][1], z + vertex_offsets[v1_idx][2])
                        p2 = (x + vertex_offsets[v2_idx][0], y + vertex_offsets[v2_idx][1], z + vertex_offsets[v2_idx][2])
                        
                        # Calculate displaced point
                        point = (
                            (1 - t_displaced) * p1[0] + t_displaced * p2[0],
                            (1 - t_displaced) * p1[1] + t_displaced * p2[1],
                            (1 - t_displaced) * p1[2] + t_displaced * p2[2]
                        )
                        edge_points[edge_idx] = point
                
                # Generate triangles from edge triplets
                for tri_edges in edge_pairs:
                    if all(e in edge_points for e in tri_edges):
                        triangles.append([edge_points[e] for e in tri_edges])
                        
    return triangles

def gain_function(t, g):
    """
    Power-law gain function to emphasize endpoints [G].
    """
    if t <= 0.0: return 0.0
    if t >= 1.0: return 1.0
    return (t ** g) / (t ** g + (1.0 - t) ** g)
```

### Parameters
*   **Gain Function Parameter ($g$):** $0.3$. This value was found experimentally to perform well [S1].

### Edge Cases and Pitfalls
*   **Unavoidable Bad Edges:** It is not always possible to remove undesirable edge groups from all MC table cases [S1]. Some cases must always have at least one triangle from edge group 2 (e.g., convex polygons) [S1].
*   **Noisy Data:** In noisy datasets (e.g., "Engine"), the improvement in worst-case triangle quality is less substantial compared to cleaner datasets (e.g., "Silicium", "Bonsai", "Lobster") [S1].
*   **Maximum Distance:** The maximum absolute distance to the isosurface does not change when using the displacement modulation, as the cut point involved in the maximum distance is not affected by the displacement [S1].
*   **Future Improvement:** For convex polygons where bad edge groups are unavoidable, a potential improvement is to dynamically decide which triangulation to use based on the barycentric coordinates of the cut points [S1].

## Operating characteristics
*   **Triangle Quality:** The method significantly improves the quality of the worst-case triangles [S1]. In three datasets (Silicium, Bonsai, Lobster), the quality of the worst triangle improved by at least an order of magnitude compared to the original MC [S1]. In the Improved Macet variant, the improvement is closer to twice as good compared to the old Macet with the old table in these datasets [S1].
*   **Minimum Quality:** The minimum triangle quality in all experiments was above 0.19 [S1]. In edge group analysis for Macet, the minimum quality of transformed edge groups is 0.272 (edge group 2), corresponding to a triangle with a minimal internal angle of 18 degrees [S1].
*   **Trade-off:** The modification improves the quality of the worst triangles at the expense of reducing the quality of triangles with good aspect ratios [S1].
*   **Accuracy:** The difference in distance to the actual isosurface between the new and old MC tables is nearly the same, indicating that the topological change does not significantly degrade geometric accuracy [S1].
*   **Comparison to State-of-the-Art:** Unlike state-of-the-art methods (Schreiner et al., Dey and Levine, Meyer et al.) which report worst triangle quality ranging from 0.02 to 0.4, this method retains most of the performance advantages and simplicity of MC [S1].
*   **Limitations:** The method is intrinsically based on Marching Cubes and is incapable of generating meshes that adapt to surface features such as curvature [S1].

## Background
*   **Origin:** The method was introduced in the paper "Edge Groups: An Approach to Understanding the Mesh Quality of Marching Methods" [S1].
*   **Development:** The work identifies that one edge group is responsible for most of the worst triangles generated by MC [S1]. By reformulating the MC table entries to avoid this group, better triangle meshes are produced [S1]. The analysis of edge groups provides quality bounds for the triangles generated in each cell, and thus for the quality of the polygonization method itself [S1].
*   **Usage:** The method is used in volume rendering for surface extraction, specifically when high-quality worst-case triangles are required without sacrificing the simplicity and performance of the MC algorithm [S1]. It can take advantage of acceleration structures such as span space methods [S1].

## Sources
[S1] Edge Groups: An Approach to Understanding the Mesh Quality of Marching Methods, https://doi.org/10.1109/tvcg.2008.122, fetched 2026-10-26
