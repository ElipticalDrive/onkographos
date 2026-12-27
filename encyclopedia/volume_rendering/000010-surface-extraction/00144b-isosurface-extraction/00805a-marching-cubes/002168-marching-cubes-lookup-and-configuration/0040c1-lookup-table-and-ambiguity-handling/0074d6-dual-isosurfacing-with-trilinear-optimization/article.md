# Dual Isosurfacing with Trilinear Optimization

Also called: Optimized Marching Cubes with Trilinear Analysis, Trilinear Isosurface Extraction

## Overview
Dual Isosurfacing with Trilinear Optimization determines the topology of an analytical isosurface within a voxel cell using trilinear interpolation, optimizing ray intersection by selecting specific diagonals to find exactly one point per disjoint isosurface component [S1]. It sets itself apart from standard Marching Cubes by resolving the topological ambiguity of the 256 cases through analytical trilinear analysis rather than fixed lookup tables, ensuring manifold correctness without cracks [S1].

## How it works
**Inputs and Outputs**:
*   **Input**: Scalar field values $V_i$ at the 8 vertices of a voxel cell, and an isovalue $I$.
*   **Output**: A set of intersection points on the cell diagonals that define the isosurface topology within the cell.

**Data Structures**:
The method relies on the standard Marching Cubes edge and triangle tables from the parent article [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md), but replaces the standard edge-intersection logic with a diagonal-selection logic [G].
*   **Case Index ($C$)**: An 8-bit integer derived from the vertex signs relative to the isovalue, as defined in the parent article [G].
*   **Configuration Index**: A string format "x.y.z" where 'x' is the sign configuration (0-13), 'y' is the topological configuration, and 'z' is the subconfiguration [S1].
*   **Ambiguous Face Sign**: Determined by the Asymptotic Decider [S1]. A face separated with respect to positive sign is denoted "(+) ambiguous-face"; with respect to negative sign, "(-) ambiguous-face" [S1].

**Step 1: Compute Case Index**
Calculate the standard 8-bit case index $C$ using the vertex values $V_i$ and isovalue $I$ [G]. If $V_i < I$, bit $i$ is set to 1; otherwise 0 [G].

**Step 2: Identify Ambiguous Faces**
For each of the 6 faces of the cube, determine if it is ambiguous [S1]. A face is ambiguous if the scalar field values at its four vertices allow for a saddle point (hyperbolic contour) [S1]. The sign of the ambiguous face is determined using the Asymptotic Decider equations (not provided in sources) [S1].

**Step 3: Categorize Sign Configuration** [S1].
Map the case index $C$ to one of the 14 sign configurations (0-13) and categorize them into five groups based on the number of ambiguous faces: 0, 1, 2, 3, and 6 [S1].

**Step 4: Select Diagonals for Intersection** [S1].
Based on the sign configuration and topological subconfiguration, select specific cell diagonals to intersect with the isosurface [S1]. The following rules define the diagonal selection for each configuration [S1]. Diagonals are classified by the signs of their endpoints: $(+/+)$, $(-/-)$, or $(+/-)$ [S1].

**Category 0 Ambiguous Faces (Sign Configurations 0, 1, 2, 4, 5, 8, 9, 11)**:
*   **Case 0**: Ignored; no intersection [S1].
*   **Cases 1, 2, 5, 8, 9, 11**: Single topological configuration. Use $(+/-)$ diagonals for intersection [S1].
*   **Case 4**: Two subconfigurations distinguished by DeVella’s necklace test [S1]:
    *   **4.1 (Disjoint surfaces)**: Use one $(-/-)$ diagonal [S1].
    *   **4.2 (Tunnel)**: Use two of the three $(+/+)$ diagonals [S1].

**Category 1 Ambiguous Face (Sign Configurations 3, 6)**:
*   **Cases 3.1, 6.1.1 (Two disjoint pieces, no tunnel)**: Use one $(-/-)$ diagonal to obtain two intersection points. If no $(-/-)$ diagonal exists (specifically Case 3.1), use two $(+/+)$ diagonals [S1].
*   **Case 6.1.2 (Tunnel)**: Use both $(+/+)$ diagonals to obtain four intersection points on the tunnel [S1].
*   **Cases 3.2, 6.2 (Single component)**: Use one $(+/-)$ diagonal [S1].

**Category 2 Ambiguous Faces (Sign Configurations 10, 12)**:
*   **Cases 10.2, 12.2 (Different signs, single component)**: Use one $(+/-)$ diagonal [S1].
*   **Cases 10.1.1, 12.1.1 (Same sign, disjoint surfaces)**: Use a same-sign ended diagonal ($(+/+)$ for two $(+)$ faces, $(-/-)$ for two $(-)$ faces) to obtain two intersection points [S1].
*   **Case 10.1.2 (Two $(+)$ faces, tunnel)**: Use two $(-/-)$ diagonals [S1].
*   **Case 12.1.2 (Two $(-)$ faces, tunnel)**: Use one $(-/-)$ diagonal and two $(+/-)$ diagonals [S1].

**Category 3 Ambiguous Faces (Sign Configuration 7)**:
*   **Case 7.1 (Three $(+)$ faces)**: Use three $(+/-)$ diagonals to form three disjoint surfaces [S1].
*   **Case 7.2 (Two $(+)$, one $(-)$ face)**: Use two $(+/-)$ diagonals through the $(+)$ vertices in one of the $(+)$ ambiguous faces [S1].
*   **Case 7.3 (One $(+)$, two $(-)$ faces)**: Use any one $(+/-)$ diagonal [S1].
*   **Case 7.4.1 (Three $(-)$ faces, disjoint surfaces)**: Use one $(+/+)$ diagonal to obtain two intersection points [S1].
*   **Case 7.4.2 (Three $(-)$ faces, tunnel)**: Use all three $(+/-)$ diagonals to obtain three points on the tunnel [S1].

**Category 6 Ambiguous Faces (Sign Configuration 13)**:
*   **Case 13.1 (Six $(+)$ faces)**: Use all four $(+/-)$ diagonals to form four disjoint surfaces [S1].
*   **Case 13.2 (Five $(+)$, one $(-)$ face)**: Use three $(+/-)$ diagonals, excluding the diagonal through one of the two $(+)$ vertices in the $(-)$ ambiguous face [S1].
*   For subcases 13.3–13.5.2, the sources list them in Table 3 but do not provide explicit diagonal selection rules in the text [S1].

**Step 5: Compute Intersection Points**
For each selected diagonal, solve for the intersection with the isosurface using trilinear interpolation [S1]. The trilinear function $T(u,v,w)$ is defined as:
$$ T(u,v,w) = \sum_{i=0}^{1}\sum_{j=0}^{1}\sum_{k=0}^{1} V_{ijk} (1-u)^{1-i}u^i (1-v)^{1-j}v^j (1-w)^{1-k}w^k $$
where $V_{ijk}$ are the vertex values and $(u,v,w)$ are the coordinates along the diagonal [G]. The intersection point is found where $T(u,v,w) = I$ [S1].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_case_index(values, isovalue):
    """Compute the 8-bit case index from vertex values."""
    case_index = 0
    for i in range(8):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def is_face_ambiguous(v0, v1, v2, v3, isovalue):
    """Determine if a face is ambiguous using the Asymptotic Decider [S1]."""
    # Standard saddle-point check for bilinear interpolation on a face [G]
    return (v0 - isovalue) * (v2 - isovalue) < 0 and (v1 - isovalue) * (v3 - isovalue) < 0

def get_diagonal_signs(v0, v1, isovalue):
    """Return the sign pattern of a diagonal's endpoints."""
    s0 = 1 if v0 >= isovalue else -1
    s1 = 1 if v1 >= isovalue else -1
    if s0 == 1 and s1 == 1: return '(+/+)'
    if s0 == -1 and s1 == -1: return '(-/-)'
    return '(+/-)'

def select_diagonals(case_index, vertex_signs, isovalue):
    """Select diagonals based on the configuration rules from [S1]."""
    selected = []
    if case_index == 0:
        return []
    if case_index in [1, 2, 5, 8, 9, 11]:
        selected.append('(+/-)')
    elif case_index == 4:
        # DeVella's necklace test distinguishes 4.1 and 4.2 [S1]
        # Equations for the test are in Appendix A of [S1]
        has_tunnel = False  # Placeholder for necklace test implementation [S1]
        if not has_tunnel:
            selected.append('(-/-)')
        else:
            selected.extend(['(+/+)', '(+/+)'])
    elif case_index == 3:
        # Check for disjoint vs tunnel using vertex signs [S1]
        if vertex_signs[0] == -1 and vertex_signs[1] == -1:
            selected.append('(-/-)')
        else:
            selected.extend(['(+/+)', '(+/+)'])
    elif case_index == 6:
        if vertex_signs[0] == -1 and vertex_signs[1] == -1:
            selected.extend(['(+/+)', '(+/+)'])
        else:
            selected.append('(+/-)')
    elif case_index == 10:
        if vertex_signs[0] == -1 and vertex_signs[1] == -1:
            selected.extend(['(-/-)', '(-/-)'])
        elif vertex_signs[0] == 1 and vertex_signs[1] == 1:
            selected.append('(+/+)')
        else:
            selected.append('(+/-)')
    elif case_index == 12:
        if vertex_signs[0] == -1 and vertex_signs[1] == -1:
            selected.extend(['(-/-)', '(+/-)', '(+/-)'])
        elif vertex_signs[0] == 1 and vertex_signs[1] == 1:
            selected.append('(-/-)')
        else:
            selected.append('(+/-)')
    elif case_index == 7:
        if vertex_signs[0] == 1 and vertex_signs[1] == 1 and vertex_signs[2] == 1:
            selected.extend(['(+/-)', '(+/-)', '(+/-)'])
        elif vertex_signs[0] == 1 and vertex_signs[1] == 1 and vertex_signs[2] == -1:
            selected.extend(['(+/-)', '(+/-)'])
        elif vertex_signs[0] == 1 and vertex_signs[1] == -1 and vertex_signs[2] == -1:
            selected.append('(+/-)')
        elif vertex_signs[0] == -1 and vertex_signs[1] == -1 and vertex_signs[2] == -1:
            # Check for tunnel subcase 7.4.2 [S1]
            has_tunnel = False  # Placeholder for necklace test [S1]
            if has_tunnel:
                selected.extend(['(+/-)', '(+/-)', '(+/-)'])
            else:
                selected.append('(+/+)')
    elif case_index == 13:
        if vertex_signs[0] == 1 and vertex_signs[1] == 1 and vertex_signs[2] == 1 and vertex_signs[3] == 1:
            selected.extend(['(+/-)', '(+/-)', '(+/-)', '(+/-)'])
        elif vertex_signs[0] == 1 and vertex_signs[1] == 1 and vertex_signs[2] == 1 and vertex_signs[3] == -1:
            selected.extend(['(+/-)', '(+/-)', '(+/-)'])
    return selected

def solve_trilinear_intersection(diagonal_vertices, isovalue):
    """Solve T(t) = isovalue along the diagonal parameterized by t in [0, 1] [G]."""
    # Trilinear interpolation along a diagonal simplifies to a cubic polynomial P(t)
    # Coefficients are computed from the 8 vertex values [G]
    v0, v1, v2, v3, v4, v5, v6, v7 = diagonal_vertices
    a = v0 - v1 - v2 - v3 + v4 + v5 + v6 - v7
    b = v1 + v2 + v3 - 2*v4 - 2*v5 - 2*v6 + 3*v7
    c = v4 + v5 + v6 - 3*v7
    d = v7 - isovalue
    
    # Find root in [0, 1] using bisection [G]
    t_low, t_high = 0.0, 1.0
    for _ in range(50):
        t_mid = (t_low + t_high) / 2.0
        p_mid = ((a * t_mid + b) * t_mid + c) * t_mid + d
        p_low = ((a * t_low + b) * t_low + c) * t_low + d
        if p_low * p_mid <= 0:
            t_high = t_mid
        else:
            t_low = t_mid
    return t_mid

def extract_surface_points(values, isovalue):
    """Main extraction routine following the method steps [S1]."""
    case_index = compute_case_index(values, isovalue)
    vertex_signs = [1 if v >= isovalue else -1 for v in values]
    diagonal_types = select_diagonals(case_index, vertex_signs, isovalue)
    
    # Define the 4 main diagonals of the cube [G]
    diagonals = [
        (values[0], values[6]), (values[1], values[7]),
        (values[2], values[4]), (values[3], values[5])
    ]
    
    points = []
    for diag_type in diagonal_types:
        # Select a diagonal matching the required sign pattern
        for v0, v1 in diagonals:
            if get_diagonal_signs(v0, v1, isovalue) == diag_type:
                t = solve_trilinear_intersection([v0, v1], isovalue)
                points.append(t)
                break
    return points
```

## Operating characteristics
*   **Time Complexity**: The method requires analyzing the topology of each cell, which involves determining ambiguous faces and applying the case-specific rules [S1]. It reduces the number of intersection points computed per cell by selecting only necessary diagonals, optimizing the final point generation step [S1].
*   **Memory Complexity**: Requires storage for the case index and the logic for the 31 topological configurations [S1]. No large lookup tables for edge intersections are needed, but the logic for diagonal selection is complex [S1].
*   **Strengths**: Correctly handles topological ambiguities (tunnels, disjoint surfaces) that standard Marching Cubes fails to resolve, preventing cracks and holes [S1].
*   **Limitations**: Complex implementation due to the need for analytical tests (Asymptotic Decider, DeVella’s necklace test) [S1]. The "one-point-per-disjoint-component" rule must be relaxed for tunnels, which can lead to incomplete manifold representation if not handled carefully [S1].

## Background
Dual Isosurfacing with Trilinear Optimization was introduced by Nielson and Hamann in 1991 for the asymptotic decider and DeVella’s necklace test [S1]. The method references the MC case-table from Chernyaev (1995), Nielson (2003), and Lopes and Brodlie (2003) [S1]. It is used in volume rendering and surface extraction where topological correctness is critical [S1].

## Sources
[S1] Using Ray Intersection for Dual Isosurfacing, https://graphics.cs.ucdavis.edu/~hamann/SreevalsanNairLinsenHamann2006FinalFinal.pdf, fetched 2026-10-29
