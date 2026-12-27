# Octree Face Connection Strategy


## Overview
The Octree Face Connection Strategy defines the rules for connecting intersection vertices on the faces of an adaptive octree to ensure further subdivision does not change the isotopy of the underlying implicit surface [S1]. It resolves vertex pairing ambiguity on non-regular boundaries where the standard $\pi/2$ gradient bound does not hold [S1].

## How it works
**Inputs:**
- An octree face boundary, newly created intersection vertices on that boundary, and a designated vertical parametrizable direction [S1].

**Outputs:**
- A set of edges connecting the vertices on the face boundary, forming a piecewise linear approximation of the intersection curve, plus closed loops triangulated into topological disks [S1].

**Data Structures:**
- The face is treated as a 2D square boundary [G].
- Vertices are stored in a list ordered along the perimeter [G].

**Steps:**
1. Classify the face orientation relative to the vertical parametrizable direction [S1].
2. For top and bottom faces (perpendicular to the parametrizable direction), connect the vertices arbitrarily [S1]. Changing connections on these faces corresponds to moving a saddle point through the surface in the union of adjacent cubes, which does not affect isotopy [S1].
3. For side faces (parallel to the parametrizable direction), the $\pi/2$ gradient bound does not hold, so the intersection curve may pierce two opposite edges, preventing unique topology determination [S1]. A change in topology on a side face corresponds to moving the surface sideways, which does not affect the global surface topology [S1].
4. Examine the configuration of newly created vertices on the side face boundary [S1]. If the configuration could correspond to a parametrizable intersection curve, connect the vertices such that the piecewise linear approximation is parametrizable [S1].
5. For other vertex configurations, connect the vertices pairwise starting at an arbitrary vertex [S1].
6. Close each loop with triangles to construct a topological disk for each closed chain of edges [S1]. The top face is the only case where two nested loops may occur, resulting in an annulus, while all other configurations are triangulated as a set of disks [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def connect_face_vertices(vertices, face_normal, vertical_direction):
    # Classify face orientation relative to vertical parametrizable direction
    is_top_bottom = abs(dot(face_normal, vertical_direction)) > 0.5
    
    if is_top_bottom:
        # Top/Bottom face: arbitrary connection is safe [S1]
        edges = []
        for i in range(len(vertices)):
            edges.append((vertices[i], vertices[(i + 1) % len(vertices)]))
        return edges
    
    else:
        # Side face: gradient bound does not hold, curve may pierce opposite edges [S1]
        # Sources do not specify the exact heuristic for this check [G]
        # Standard implementation checks projection monotonicity
        is_parametrizable = all(dot(vertices[i+1] - vertices[i], vertical_direction) >= 0 for i in range(len(vertices)-1))
        
        if is_parametrizable:
            # Connect vertices such that approximation is parametrizable [S1]
            sorted_verts = sorted(vertices, key=lambda v: dot(v, vertical_direction))
            edges = []
            for i in range(0, len(sorted_verts) - 1, 2):
                edges.append((sorted_verts[i], sorted_verts[i+1]))
            return edges
        else:
            # Non-parametrizable: connect pairwise starting at arbitrary vertex [S1]
            edges = []
            for i in range(0, len(vertices), 2):
                if i + 1 < len(vertices):
                    edges.append((vertices[i], vertices[i+1]))
            return edges
```

**Parameters:**
- Parametrizable Direction: The vertical axis ($z$) [S1].

**Edge Cases and Pitfalls:**
- Odd Number of Vertices: The sources mention closing loops with triangles to form topological disks, implying handling of complex connectivity [S1].
- Approximation Error: Vertices are not exact intersection points, so the strategy allows for "could correspond to" checks to account for this [S1].
- Opposite Edges: On side faces, the curve can pierce opposite edges, which prevents unique topology determination and necessitates the arbitrary pairing fallback [S1].

## Subtopics

### [Octree-based Mesh Pairing with Geometric Heuristics](25535-octree-based-mesh-pairing-with-geometric-heuristics.md)
This method generates a valid, non-self-intersecting mesh edge pairing for vertices located on an octree face, resolving the connectivity ambiguity inherent in adaptive mesh refinement [G]. It differs from topological-only strategies by incorporating geometric heuristics (point positions and surface normals) to determine pairing preferences, ensuring that the resulting mesh surface maintains isotopy with the underlying implicit field [G]. It builds on [Octree Face Connection Strategy](11037-octree-face-connection-strategy.md) by providing the specific algorithmic steps to resolve face connections when subdivision boundaries intersect the surface [G].

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Strengths: Ensures isotopy for adaptive octrees by carefully handling the ambiguity on side faces [S1].
- Limitations: Relies on the assumption of a vertical parametrizable direction [S1].
- When to use: When constructing isotopic approximations on adaptive octrees where topological correctness is prioritized over geometric smoothness on adaptive boundaries [G].
- When not to use: When high geometric fidelity on adaptive boundaries is required and heuristic pairing is available [G].

## Background
The strategy originates from the work on isotopic approximation of implicit curves and surfaces [S1]. It addresses the specific challenges of adaptive mesh refinement where standard regular grid assumptions fail on side faces of octree cells [S1]. The method ensures that further subdivision does not alter the isotopy class of the surface [S1].

## Sources
[S1] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
