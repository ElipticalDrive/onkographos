# Marching Cubes / Marching Tetrahedra


## Overview
Marching Cubes (MC) and Marching Tetrahedra (MT) are isosurface extraction algorithms that convert a discrete scalar field into a polygonal mesh by determining where the field intersects the edges of a voxel grid [S1]. MT specifically resolves topological ambiguities in MC by decomposing each voxel into tetrahedra, guaranteeing an unambiguous, manifold, and self-intersection-free mesh [S1]. Unlike methods that allow grid vertex deformation, standard MT vertices are restricted to a sparse lattice of grid edges, which prevents fitting sharp features and creates poor-quality sliver triangles when the isosurface passes near a vertex [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $V$ defined on a 3D grid of vertices, and a scalar isovalue $I$.
*   **Output:** A set of triangles (vertices and indices) representing the isosurface $V(x) = I$.

**Data Structures:**
The method relies on precomputed lookup tables mapping tetrahedral configurations to triangle strips [S1]. Each cube is decomposed into six tetrahedra, and each tetrahedron has 16 possible vertex sign configurations relative to the isovalue [S1]. The edge set for a cube consists of 19 edges: the original 12 cube edges, 6 face diagonals, and 1 main diagonal [S1]. Adjacent cubes share all edges in the connecting face, including the same diagonal, to prevent cracks [S1].

**Vertex Ordering and Case Index:**
The 8 vertices of a cube are indexed $0$ to $7$. The standard ordering places the bottom face ($z=0$) as $v_0, v_1, v_2, v_3$ and the top face ($z=1$) as $v_4, v_5, v_6, v_7$ [G]. The case index $C$ is an integer where bit $i$ is set if $V(v_i) < I$ (or $> I$, depending on convention) [G]. For tetrahedra, the case index uses 4 bits corresponding to the tetrahedron's four vertices [S1].

**Edge Intersections:**
For each edge $e_k = (v_a, v_b)$ where the sign of $(V(v_a) - I)$ differs from $(V(v_b) - I)$, the intersection point $u_e$ is computed via linear interpolation [S1]. The standard formula is:
$$u_e = \frac{x_a \cdot s(x_b) - x_b \cdot s(x_a)}{s(x_b) - s(x_a)} \quad (1)$$
where $x_a, x_b$ are the 3D coordinates of the vertices, and $s(x)$ is the scalar field value at that vertex [S1]. Liao et al. [2018] and Remelli et al. [2020] observe that this expression contains a singularity when $s(x_a) = s(x_b)$, which might obstruct differential optimization, although Shen et al. [2021] note that Equation 1 is never evaluated under the singular condition during extraction [S2].

**Algorithm Steps:**
1. Iterate over every voxel in the grid.
2. Decompose the voxel into six tetrahedra by cutting the cube in half three times along the three pairs of opposing face diagonals, ensuring all tetrahedra share one main diagonal [S1].
3. For each tetrahedron, compute the 4-bit case index by comparing its four vertex scalar values to the isovalue [S1].
4. Identify intersected edges and compute intersection points using Equation 1 [S1].
5. Map the case index to a precomputed vertex index list defining the appropriate triangle strip [S1].
6. Generate triangles by connecting the precomputed intersection points [S1].
7. Reuse up to five computed intersection points (including surface normals and other graphics attributes) when processing the neighbor cube to maintain continuity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tetra_case_index(vertex_scalars, isovalue):
    """Compute 4-bit case index for a tetrahedron."""
    case_index = 0
    for i in range(4):
        if vertex_scalars[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def interpolate_edge_intersection(va, vb, sa, sb):
    """Compute intersection point using Equation 1."""
    denom = sb - sa
    # Singularity (denom == 0) is excluded by sign-check logic
    return (
        (va[0] * sb - vb[0] * sa) / denom,
        (va[1] * sb - vb[1] * sa) / denom,
        (va[2] * sb - vb[2] * sa) / denom
    )

def extract_triangles_from_tetra(case_index, tetra_vertices, edge_intersections, config_to_tris):
    """Map tetrahedral configuration to triangle strip."""
    triangles = []
    tri_indices = config_to_tris[case_index]
    i = 0
    while i < len(tri_indices):
        if tri_indices[i] == -1:
            break
        e1, e2, e3 = tri_indices[i], tri_indices[i+1], tri_indices[i+2]
        p1 = edge_intersections[e1]
        p2 = edge_intersections[e2]
        p3 = edge_intersections[e3]
        triangles.append((p1, p2, p3))
        i += 3
    return triangles

def marching_tetrahedra_step(cube_vertices, cube_scalars, isovalue, config_to_tris):
    """Process a single voxel using the Marching Tetrahedra algorithm."""
    triangles = []
    # Define the 6 tetrahedra sharing the main diagonal (0-7)
    # Each tetrahedron is defined by 4 vertex indices
    tetrahedra = [
        (0, 1, 2, 7), (0, 1, 7, 3), (0, 3, 7, 4),
        (0, 4, 7, 5), (0, 5, 7, 6), (0, 6, 7, 2)
    ]
    # Edge definitions for the cube (19 edges: 12 cube + 6 face diag + 1 main diag)
    # Format: (vertex_idx_a, vertex_idx_b)
    edges = [
        (0,1), (1,2), (2,3), (3,0), # Bottom face
        (4,5), (5,6), (6,7), (7,4), # Top face
        (0,4), (1,5), (2,6), (3,7), # Vertical
        (0,2), (1,3), (4,6), (5,7), # Face diagonals
        (0,7)                         # Main diagonal
    ]
    
    # Cache intersection points to share with adjacent cubes
    edge_intersections = {}
    
    for tet in tetrahedra:
        tet_scalars = [cube_scalars[v] for v in tet]
        case_index = compute_tetra_case_index(tet_scalars, isovalue)
        
        # Compute intersections for this tetrahedron's edges
        tet_edge_intersections = {}
        for e_idx, (va_idx, vb_idx) in enumerate(edges):
            # Check if this edge belongs to the current tetrahedron
            if va_idx in tet and vb_idx in tet:
                sa = cube_scalars[va_idx]
                sb = cube_scalars[vb_idx]
                if (sa < isovalue) != (sb < isovalue):
                    pt = interpolate_edge_intersection(
                        cube_vertices[va_idx], cube_vertices[vb_idx], sa, sb
                    )
                    tet_edge_intersections[e_idx] = pt
                    edge_intersections[e_idx] = pt # Cache for reuse
        
        # Map configuration to triangles
        # Note: config_to_tris is a precomputed lookup table mapping 4-bit case indices to edge triplets
        triangles.extend(extract_triangles_from_tetra(case_index, tet, tet_edge_intersections, config_to_tris))
        
    return triangles
```

## Subtopics

### [Cage-Building Algorithm](23033-cage-building-algorithm.md)
The Cage-Building Algorithm is an automated pipeline that generates a simple, tight, and artifact-free deformation cage enclosing a 3D Gaussian Splatting (3DGS) scene. It solves the problem of creating a suitable proxy mesh for cage-based deformation by converting the scene into depth maps, reconstructing a solid voxel grid via Truncated Signed Distance Field (TSDF) integration, and simplifying it with a two-stage decimation process that enforces non-negative Mean Value Coordinates (MVCs). Unlike methods that treat the 3DGS scene directly as an opacity field, this approach extracts underlying geometry through a standardized render-reconstruct-simplify pipeline, making it robust against low-opacity floaters and applicable to both standard and non-volumetric 3DGS variants.

### TSDF-based Surface Extraction
This variant aggregates extracted depth maps into a Truncated Signed Distance Function (TSDF) volume before applying the Marching Cubes meshing algorithm [S3]. The TSDF implementation is typically based on Open3D, as used in 2DGS and GOF for fair comparison [S3]. This pipeline enhances geometric consistency and smooths noise from individual depth profiles [S3].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed independently with constant-time lookup and interpolation [G].
*   **Memory Complexity:** $O(N)$ for the output mesh, plus constant space for lookup tables [G].
*   **Strengths:** Produces a manifold, self-intersection-free mesh; unambiguous configuration handling eliminates the need for extra ambiguity resolution; originally offered a patent-free alternative to Marching Cubes [S1].
*   **Limitations:** The tessellation choice requires selecting tetrahedron orientations, which may produce artificial "bumps" due to interpolation along face diagonals [S1]. Sharing edges across all cube faces complicates the algorithm and increases memory requirements, as only the main diagonal intersection cannot be shared with an adjacent cube [S1]. Vertices are constrained to grid edges, preventing sharp feature fitting and creating sliver triangles [S2].
*   **When to use:** When a quick, robust, manifold mesh is needed from a scalar field and high-fidelity feature preservation is not critical [G].
*   **When not to use:** When the scalar field contains sharp features that do not align with the grid edges, or when differentiable optimization of mesh geometry is required due to interpolation gradient singularities [S2].

## Background
Marching Cubes was introduced by Lorensen and Cline in 1987 [G]. Marching Tetrahedra was originally proposed in 1991 by Akio Doi and Akio Koide in the paper "An Efficient Method of Triangulating Equi-Valued Surfaces by Using Tetrahedral Cells" published in IEICE Transactions of Information and Systems, Vol.E74-D No. 1 [S1]. The methods are foundational in medical imaging and scientific visualization for surface reconstruction [G].

## Sources
[S1] Marching tetrahedra, https://en.wikipedia.org/wiki/Marching_tetrahedra, fetched 2026-10-26
[S2] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
[S3] GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views, https://doi.org/10.1007/978-3-031-73024-5_13, fetched 2026-10-29
