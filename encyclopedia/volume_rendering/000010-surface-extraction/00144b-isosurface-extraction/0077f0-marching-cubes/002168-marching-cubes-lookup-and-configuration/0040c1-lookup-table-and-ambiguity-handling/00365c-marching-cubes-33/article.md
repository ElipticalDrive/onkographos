# Marching Cubes 33

Also called: 33-case Marching Cubes, Advanced Marching Cubes, Chernyaev 1995, Construction of Topologically Correct Isosurfaces, MC23

## Overview
Marching Cubes 33 (MC33) is an isosurface extraction algorithm that resolves the topological ambiguities of the original 15-case Marching Cubes method by expanding the lookup table to 33 cases [S1][S2, unofficial][S3, S4]. It ensures that the generated triangle mesh topology coincides exactly with the topology of the underlying trilinear interpolant, preventing cracks and holes caused by inconsistent ambiguity resolution in adjacent voxels [S2, unofficial]. Unlike the standard method which uses a fixed triangulation for ambiguous cases, MC33 dynamically selects the correct triangulation based on the specific scalar field values within each voxel [S2, unofficial].

## How it works
The algorithm processes each voxel independently, determining the topology of the isosurface intersection with the voxel's trilinear interpolant [S4]. It extends the standard Marching Cubes framework by resolving two types of ambiguities: face ambiguity and internal ambiguity [S2, unofficial].

### Inputs and Outputs
*   **Input**: A scalar field $F$ defined on a cubic grid; an isovalue $I$; the voxel geometry (unit cube with vertices $v_0 \dots v_7$) [S2, unofficial].
*   **Output**: A set of triangles representing the isosurface intersection with the voxel [S2, unofficial].

### Data Structures
The method relies on the **Advanced Lookup Table** containing 33 entries (configurations) [S2, unofficial].
*   **Standard Cases**: Configurations 0, 1, 2, 5, 8, 9, 11, and 14 have no ambiguous faces and no internal ambiguity [S2, unofficial]. All positive nodes are joined, and all negative nodes are joined [S2, unofficial]. These use the standard 15-case triangulation patterns [S2, unofficial].
*   **Ambiguous Cases**: The remaining configurations (3, 4, 6, 7, 10, 12, 13) require disambiguation [S2, unofficial]. The lookup table is expanded to include sub-cases (e.g., 3.1, 3.2, 4.1.1, 4.1.2, etc.) [S1][S2, unofficial].
*   **Edge Intersections**: As in the parent method, linear interpolation is used to find intersection points on the 12 edges [S2, unofficial].

### Trilinear Interpolation
The scalar function $F$ inside the cube is modeled by trilinear interpolation using local coordinates $q, s, t \in [0, 1]$ [S2, unofficial]:
$$
F(q,s,t) = F_{000}(1-q)(1-s)(1-t) + F_{100}q(1-s)(1-t) + F_{010}(1-q)s(1-t) + F_{110}qs(1-t) + F_{001}(1-q)(1-s)t + F_{101}q(1-s)t + F_{011}(1-q)st + F_{111}qst
$$
where $F_{ijk}$ are the field values at the vertices [S2, unofficial].

### Ambiguity Definitions
*   **Separated Nodes**: Two nodes of the same sign are "separated" if no path exists between them along which $F$ does not change sign. They are "non-separated" (joined) if such a path exists [S2, unofficial].
*   **Face Ambiguity**: Occurs on a face with two positive and two negative diagonally opposed nodes. The node signs alone are insufficient to determine connectivity [S2, unofficial].
*   **Internal Ambiguity**: Occurs when nodes are separated on the faces but may be joined inside the cube (e.g., Configuration 4) [S2, unofficial].

### Disambiguation Steps

#### 1. Resolve Face Ambiguity (Asymptotic Decider)
For an ambiguous face with corner values $A, B, C, D$ (where $A, C$ are positive and $B, D$ are negative, or vice versa), compare the products of the diagonal pairs [S2, unofficial]:
*   If $AC > BD$, the positive nodes are joined and the negative nodes are separated [S2, unofficial].
*   If $AC < BD$, the positive nodes are separated and the negative nodes are joined [S2, unofficial].
*   If $AC = BD$, the asymptotes intersect on the face; this is a degenerate case handled by standard perturbation or specific tie-breaking [S2, G, unofficial].

This test compares the isovalue (0) with the function value at the intersection of the hyperbola's asymptotes, which simplifies to comparing the products $AC$ and $BD$ [S2, unofficial].

#### 2. Resolve Internal Ambiguity
If face ambiguity is resolved such that nodes are separated on faces, internal connectivity must be checked [S2, unofficial]. The preferred method uses a quadratic inequality derived from bilinear interpolation on parallel faces [S2, unofficial].

Consider two parallel faces (e.g., bottom $t=0$ and top $t=1$) with corner values $A_0, B_0, C_0, D_0$ and $A_1, B_1, C_1, D_1$ [S2, unofficial]. The condition for nodes being joined inside the cube is determined by checking if the maximum of the parabola formed by the bilinear variation along a line parallel to an edge is positive and within the interval $[0, 1]$ [S2, unofficial].

Specifically, define the quadratic coefficients for the variation along the edge direction [S2, unofficial]. The condition for joining is:
$$
at^2 + bt + c > 0
$$
where the maximum of the parabola occurs at $t_{max} = -b/2a$ [S2, unofficial]. The nodes are joined if:
1.  $a < 0$ (parabola opens downward).
2.  $0 < t_{max} < 1$.
3.  The value at the maximum is positive (which implies the function crosses zero inside the cube, connecting the areas) [S2, unofficial].

Alternatively, a simpler test for Configuration 4 compares hyperbolas on opposite faces [S2, unofficial]. If $(A_1-A_0)(C_1-C_0) - (B_1-B_0)(D_1-D_0) > 0$, the areas are joined [S2, unofficial]. However, the quadratic method is more general for other configurations [S2, unofficial].

#### 3. Select Triangulation Case
Based on the resolution of face and internal ambiguities, select the specific sub-case from the 33-case table [S2, unofficial]:

*   **Configuration 3**: One ambiguous face [S2, unofficial].
    *   Case 3.1: Positive nodes separated [S2, unofficial].
    *   Case 3.2: Positive nodes joined [S2, unofficial].
*   **Configuration 4**: No ambiguous faces, but internal ambiguity [S2, unofficial].
    *   Case 4.1.1: Positive diagonal nodes completely separated [S2, unofficial].
    *   Case 4.1.2: Positive diagonal nodes joined inside the cube [S2, unofficial].
*   **Configuration 6**: One ambiguous face [S2, unofficial].
    *   Case 6.1.1: Positive nodes of ambiguous face completely separated [S2, unofficial].
    *   Case 6.1.2: Positive nodes of ambiguous face joined inside cube [S2, unofficial].
    *   Case 6.2: Positive nodes on ambiguous face not separated [S2, unofficial].
*   **Configuration 7**: Three adjacent ambiguous faces with a common negative node [S2, unofficial].
    *   Case 7.1: Positive nodes joined on one ambiguous face, separated on two [S2, unofficial].
    *   Case 7.2: Positive nodes joined on two ambiguous faces, separated on one [S2, unofficial].
    *   Case 7.3: Positive nodes joined on two ambiguous faces, separated on the third [S2, unofficial]. **Requires an additional vertex** inside the cube [S2, unofficial].
    *   Case 7.4.1: Positive nodes joined on all ambiguous faces; common negative node completely separated [S2, unofficial].
    *   Case 7.4.2: Positive nodes joined on all ambiguous faces; common negative node joined inside the cube [S2, unofficial].
*   **Configuration 10**: Equal positive/negative nodes. By reversing signs, ensure top face positive nodes are separated [S2, unofficial].
    *   Case 10.1.1: Positive nodes on top/bottom separated; large diagonal positive nodes separated [S2, unofficial].
    *   Case 10.1.2: Positive nodes on top/bottom separated; large diagonal positive nodes joined inside cube [S2, unofficial].
    *   Case 10.2: Positive nodes on top separated, bottom not separated [S2, unofficial]. **Requires an additional vertex** [S2, unofficial].
*   **Configuration 12**: Two ambiguous faces [S2, unofficial].
    *   Case 12.1.1: Positive nodes separated on both; common positive node completely separated [S2, unofficial].
    *   Case 12.1.2: Positive nodes separated on both; common positive node joined inside cube [S2, unofficial].
    *   Case 12.2/12.3: Mirror cases (separated on one, not on the other) [S2, unofficial]. **Requires an additional vertex** [S2, unofficial].
*   **Configuration 13**: All six faces ambiguous [S2, unofficial].
    *   Case 13.1: Positive nodes separated on all faces [S2, unofficial].
    *   Case 13.2: Positive nodes separated on five, joined on one [S2, unofficial].
    *   Case 13.3: Positive nodes separated on four, joined on two adjacent faces [S2, unofficial]. **Requires an additional vertex** [S2, unofficial].
    *   Case 13.4: Three faces with separated positive nodes have a common negative node [S2, unofficial]. **Requires an additional vertex** [S2, unofficial].
    *   Case 13.5.1: Common node is positive and completely separated; opposite negative node completely separated [S2, unofficial].
    *   Case 13.5.2: Common node is positive and joined inside cube; opposite negative node completely separated [S2, unofficial].

#### 4. Vertex Generation
*   **Edge Vertices**: Intersect the isosurface with the 12 edges using linear interpolation [S2, unofficial].
*   **Additional Vertices**: In cases requiring an additional vertex (7.3, 10.2, 12.2, 12.3, 13.3, 13.4), place the vertex inside the cube [S2, unofficial]. A simple choice is the average of all other generated vertices [S2, unofficial]. This vertex serves as a common node for all triangles in the model [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_case_index(values, isovalue):
    """Compute the 8-bit case index C based on vertex values."""
    case_index = 0
    for i in range(8):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def compute_edge_intersections(values, isovalue, vertex_coords):
    """Compute intersection points on the 12 cube edges via linear interpolation."""
    edge_points = [None] * 12
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    for k, (v0, v1) in enumerate(edges):
        if (values[v0] < isovalue) != (values[v1] < isovalue):
            t = (isovalue - values[v0]) / (values[v1] - values[v0])
            edge_points[k] = vertex_coords[v0] + t * (vertex_coords[v1] - vertex_coords[v0])
    return edge_points

def resolve_face_ambiguity(A, B, C, D):
    """Resolve ambiguity on a single face with 4 corners. Returns 'joined' or 'separated'."""
    if A * C > B * D:
        return 'joined'
    return 'separated'

def resolve_internal_ambiguity(A0, B0, C0, D0, A1, B1, C1, D1):
    """Resolve internal ambiguity using hyperbola intersection test per source [S2, unofficial]."""
    return (A1 - A0) * (C1 - C0) - (B1 - B0) * (D1 - D0) > 0

def extract_triangles_mc33(values, isovalue, vertex_coords, lookup_table_33):
    """Extract triangles for a single voxel using MC33."""
    case_idx = compute_case_index(values, isovalue)
    edge_pts = compute_edge_intersections(values, isovalue, vertex_coords)
    
    # Standard cases use direct lookup
    if case_idx in [0, 1, 2, 5, 8, 9, 11, 14]:
        return lookup_table_33[case_idx]
        
    # Resolve ambiguities for other cases
    sub_case = None
    if case_idx == 4:
        sub_case = '4.1.2' if resolve_internal_ambiguity(*values) else '4.1.1'
    elif case_idx == 6:
        if resolve_face_ambiguity(values[0], values[1], values[2], values[3]) == 'separated':
            sub_case = '6.1.2' if resolve_internal_ambiguity(*values) else '6.1.1'
        else:
            sub_case = '6.2'
    elif case_idx == 7:
        # Exact resolution logic for Config 7 depends on specific face inequalities [S2, unofficial].
        sub_case = '7.3'
    elif case_idx == 10:
        # Exact resolution logic for Config 10 depends on specific face inequalities [S2, unofficial].
        sub_case = '10.1.1'
    elif case_idx == 12:
        # Exact resolution logic for Config 12 depends on specific face inequalities [S2, unofficial].
        sub_case = '12.1.1'
    elif case_idx == 13:
        # Exact resolution logic for Config 13 depends on specific face inequalities [S2, unofficial].
        sub_case = '13.1'
        
    edge_vertices = compute_edge_intersections(values, isovalue, vertex_coords)
    
    additional_vertex = None
    if sub_case in ['7.3', '10.2', '12.2', '12.3', '13.3', '13.4']:
        additional_vertex = sum(edge_vertices) / len(edge_vertices)
        
    return lookup_table_33[(case_idx, sub_case)]
```

## Subtopics

### Corrected Marching Cubes 33
An algorithm addressing topological issues in the original MC33 [S6]. It fixes disambiguation in Cases 10, 12, and 13.5, resolves non-manifold surface issues, and corrects failures to compute cut plane heights [S6].

## Operating characteristics
*   **Complexity**: Not given in the sources.
*   **Performance**: On the frog dataset, MC23 (a variant/implementation) took 0.47 seconds [S5].
*   **Strengths**: Guarantees topological correctness of the trilinear interpolant; prevents cracks and holes [S2, unofficial].
*   **Limitations**: More complex implementation; requires a larger lookup table (33 cases vs 15); some cases require an additional internal vertex, which can complicate mesh connectivity if not handled carefully [S2, unofficial].
*   **Pitfalls**: The original interior test fails for Case 13 [S3]. Incorrect resolution of face ambiguity can still lead to inconsistencies if not applied consistently across shared faces [S2, unofficial].

## Background
Proposed by Chernyaev in 1995 [S1, S3, S4]. It was implemented in the PAW/HIGZ project at CERN [S2, unofficial]. Nielson proved in 2003 that the 33-case lookup table is complete and represents all possible behaviors of the trilinear interpolant [S3, S4]. Lewiner et al. proposed an implementation in 2003 [S4]. Custodio et al. identified and corrected algorithmic inaccuracies in 2013 [S4, S6].

## Sources
[S1] Computing and Displaying Isosurfaces in R, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S2] Marching cubes 33 : construction of topologically correct isosurfaces, https://repository.cern/records/7zfxg-q0t96/files/cn-95-017.pdf, fetched 2026-10-26 (unofficial)
[S3] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S4] Marching Cubes algorithm, https://en.wikipedia.org/wiki/Marching_cubes, fetched 2026-10-26
[S5] New metric for evaluating the accuracy of marching isosurfacing algorithms, https://doi.org/10.1145/2638404.2638484, fetched 2026-11-05
[S6] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
