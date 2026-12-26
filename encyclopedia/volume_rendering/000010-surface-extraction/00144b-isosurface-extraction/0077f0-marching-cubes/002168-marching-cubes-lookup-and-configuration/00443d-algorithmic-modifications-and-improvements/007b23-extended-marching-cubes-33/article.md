# Extended Marching Cubes 33

Also called: Extended triangulation to Marching Cubes 33

## Overview
Extended Marching Cubes 33 is an isosurface extraction method that extends the topologically correct Marching Cubes 33 algorithm by introducing a three-state vertex classification ("+", "−", "=") to eliminate degenerate triangles while preserving topological correctness [S1]. It addresses the trade-off where standard topological correctness often degrades mesh quality by creating skinny or degenerate triangles when scalar field values equal the isovalue [S1]. Unlike Raman and Wenger's method which covers only 23 of 33 complex cases, this method extends the triangulation logic to all complex cases present in Chernyaev's lookup table [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A rectilinear grid $H$ representing a volumetric data domain $D \subset \mathbb{R}^3$, a scalar field function $f: D \rightarrow \mathbb{R}$, and a target isovalue $\alpha$ [S1].
- **Output:** A triangular mesh approximating the isosurface $S_\alpha = \{ \mathbf{x} \in \mathbb{R}^3 \mid g(\mathbf{x}) = \alpha \}$, where $g$ is the trilinear interpolant [S1].

**Data Structures:**
- **Grid Vertex Labels:** Each vertex $v_i$ of a cube is assigned a label from the set $\{+, -, =\}$ [S1].
    - Label $+$: $f(v_i) \ge \alpha$ [S1].
    - Label $-$: $f(v_i) < \alpha$ [S1].
    - Label $=$: $f(v_i) = \alpha$ [S1].
- **Cube Configuration:** A cube is defined by its 8 vertices $v_0, \dots, v_7$ [S1]. The configuration is determined by the combination of these labels [S1].

**Trilinear Interpolant:**
The scalar field within a unit cube is approximated by the trilinear interpolant $g(x,y,z)$ [S1]:
$$
g(x,y,z) = (1-x)(1-y)(1-z)f(v_0) + (1-x)(1-y)z f(v_4) + (1-x)y(1-z)f(v_3) + (1-x)yz f(v_7) + x(1-y)(1-z)f(v_1) + x(1-y)z f(v_5) + xy(1-z)f(v_2) + xyz f(v_6)
$$
where $(x,y,z) \in [0,1]^3$ [S1].

**Algorithm Steps:**
1. **Classification:** For every vertex $v_i$ in the grid, determine its label based on the relationship between $f(v_i)$ and $\alpha$: if $f(v_i) \ge \alpha$, label is $+$; if $f(v_i) < \alpha$, label is $-$; if $f(v_i) = \alpha$, label is $=$ [S1].
2. **Cube Processing:** Iterate through each cube in the grid and identify the labels of its 8 vertices [S1].
3. **Case Identification:** Determine the specific case index based on the vertex labels, utilizing the 33 topologically correct cases defined by Chernyaev as the base [S1].
4. **Extended Triangulation:** For each case, construct the triangular mesh by handling the "=" labels [S1]. In standard Marching Cubes 33, a vertex with $f(v_i) = \alpha$ is treated as $+$, causing three incident edges to be marked as intersected at the same point, resulting in a degenerate triangle (three vertices at the same location) [S1]. Extended Marching Cubes 33 uses the "=" label to define regions within the cube and generates triangulations that respect these regions, thereby avoiding the creation of degenerate triangles [S1].
5. **Mesh Assembly:** Collect all generated triangles from all cubes to form the final mesh [S1].

**Pitfalls and Edge Cases:**
- **Degenerate Triangles:** Occur in standard algorithms when a vertex value equals the isovalue [S1]. The vertex is classified as positive, causing its three incident edges to be intersected at the vertex location, creating a triangle with three coincident vertices [S1]. Extended Marching Cubes 33 explicitly avoids this by using the "=" label [S1].
- **Skinny Triangles:** Generated when two vertices are close to a grid vertex and the third is far away [S1]. The method aims to improve triangle quality while preserving topology [S1].
- **Complex Cases:** The method must correctly handle the 33 complex cases from Chernyaev's table, extending the triangulation logic for each to accommodate the "=" labels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extended_marching_cubes_33(grid, scalar_field, isovalue):
    """
    Extracts isosurface using Extended Marching Cubes 33.
    
    Args:
        grid: Rectilinear grid structure containing cubes.
        scalar_field: Function f(v) returning scalar value at vertex v.
        isovalue: Target scalar value alpha.
        
    Returns:
        List of triangles (each triangle is a tuple of 3 vertex indices).
    """
    triangles = []
    
    # Iterate over each cube in the grid
    for cube in grid.cubes:
        # Step 1: Classify vertices
        vertex_labels = []
        for v in cube.vertices:
            val = scalar_field(v)
            if val == isovalue:
                vertex_labels.append("=")
            elif val >= isovalue:
                vertex_labels.append("+")
            else:
                vertex_labels.append("-")
        
        # Step 2: Determine case and generate triangles
        # The specific triangulation logic for the 33 cases with "=" labels
        # is derived from the extended triangulation method described in [S1].
        # This involves identifying regions defined by the trilinear interpolant
        # and generating triangles that respect these regions to avoid degeneracy.
        
        case_triangles = generate_extended_triangulation(cube, vertex_labels)
        triangles.extend(case_triangles)
        
    return triangles

def generate_extended_triangulation(cube, labels):
    """
    Generates triangles for a cube given vertex labels (+, -, =).
    Uses the extended logic for the 33 topologically correct cases.
    """
    # Implementation details for the 33 cases with "=" labels are specific
    # to the Custodio et al. method [S1].
    # The core idea is to avoid the standard "positive" classification
    # for "=" vertices which causes degenerate triangles.
    
    # Example logic structure (simplified representation of the complex cases):
    # If all labels are "-", return empty.
    # If all labels are "+", return empty.
    # If labels contain "=", use specific triangulation rules that
    # treat "=" vertices as distinct from "+" vertices to prevent
    # coincident triangle vertices.
    
    # Note: The exact mapping of label combinations to triangle sets
    # for all 33 cases is defined in the source [S1].
    # This function would contain the lookup or logic for these extended cases.
    
    # The sources do not provide the full case-to-triangle mapping for the 33 cases with "=" labels.
    # A complete implementation requires the detailed case definitions provided in the source paper.
    return []
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Avoids degenerate triangles caused by scalar values equal to the isovalue; preserves topological correctness by extending Chernyaev's 33 cases; improves mesh quality by reducing skinny triangles [S1].
- **Limitations:** Not given in the sources.
- **When to use:** When topological correctness is required and mesh quality (specifically avoiding degenerate triangles) is critical [S1].
- **When not to use:** Not given in the sources.

## Background
Extended Marching Cubes 33 was introduced by Custodio et al. in 2019 in the Journal of the Brazilian Computer Society [S1]. It builds upon the Marching Cubes 33 algorithm, which guarantees topological correctness by addressing ambiguities in the trilinear interpolant [S1]. The method was developed to address the lingering problems of triangle quality and topology correctness, where previous solutions often sacrificed one for the other [S1]. It extends the work of Raman and Wenger, who introduced the "+" and "-" labels, by incorporating the "=" label and applying it to the complex cases of Chernyaev's table [S1].

## Sources
[S1] An extended triangulation to the Marching Cubes 33 algorithm, https://scispace.com/pdf/an-extended-triangulation-to-the-marching-cubes-33-algorithm-2lni9glcct.pdf, fetched 2026-11-05
