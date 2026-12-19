# Topology Change Handling
## Overview
Topology Change Handling manages the blending and splitting of implicit surfaces by detecting topological changes on a high-resolution geometric mesh and applying corresponding modifications to a coarse mechanical mesh [S1, unofficial]. The mechanical mesh is then used to regenerate the geometric representation [S1, unofficial].

## How it works
**Inputs:** Mechanical mesh triangulation $T$, geometric mesh state [S1, unofficial].
**Outputs:** Updated mechanical mesh triangulation $T'$, regenerated geometric mesh [S1, unofficial].
**Data Structures:** Triangulation $T$ (set of triangles), Border Edge List (linked list of edges belonging to exactly one triangle, representing a hole) [S1, unofficial].
**Algorithm Steps:**
1. Detect topology changes on the geometric mesh [S1, unofficial].
2. Apply modifications to the mechanical mesh to account for the new topology [S1, unofficial]. This uses the `ERASE(τ)` procedure to remove triangle $\tau$ from the triangulation [S1, unofficial].
3. Identify boundaries created by the removals [S1, unofficial]. Use the `FINDBORDERS` procedure to search the triangulation for border edges (edges belonging to only one triangle) and group neighboring border edges into linked lists, where each list represents one hole [S1, unofficial]. The search is restricted to the edges of triangles that have been recently modified, rather than the whole triangulation [S1, unofficial]. Typically, two holes are created per operation [S1, unofficial].
4. Regenerate the geometry since the mechanical mesh has changed [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_topology_change(mechanical_mesh, geometric_mesh):
    # Step 1: Detect topology changes on the geometric mesh
    # Not given in the sources.

    # Step 2: Apply modifications to the mechanical mesh
    # Not given in the sources: identify triangles to remove.
    # for triangle in triangles_to_remove:
    #     erase_triangle(mechanical_mesh, triangle)

    # Step 3: Identify boundaries
    holes = find_borders(mechanical_mesh)
    # Typically two holes are created per operation [S1, unofficial]

    # Step 4: Regenerate geometry
    # Not given in the sources.
    # geometric_mesh = regenerate_geometry(mechanical_mesh)

    return mechanical_mesh

def erase_triangle(mesh, triangle):
    """Removes triangle from the triangulation."""
    mesh.triangles.remove(triangle)
    # [G] Update adjacency data structures for neighboring triangles

def find_borders(mesh):
    """Searches for border edges and groups them into linked lists."""
    border_edges = []
    # Optimization: only iterate over edges of recently modified triangles [S1, unofficial]
    for triangle in mesh.triangles:
        for edge in triangle.edges:
            if edge.is_border():
                border_edges.append(edge)
    # Group neighboring border edges into linked lists
    # Not given in the sources.
    holes = []
    return holes
```
**Parameters:** $\alpha \cdot r = 20^\circ$ is used for refinement on an extremely coarse mechanical mesh (e.g., four triangles for a metaball) to produce a well-detailed mesh [S1, unofficial].
**Edge Cases and Pitfalls:** The `FINDBORDERS` search optimization only applies to recently modified triangles; applying it globally is unnecessary [S1, unofficial].

## Subtopics

### [Topology Change Handling (Blending and Splitting)](23523-topology-change-handling-blending-and-splitting.md)
Handles topological changes by detecting them on a high-resolution geometric mesh and applying modifications to a coarse mechanical mesh. Decouples simulation from rendering.

### [Isosurface Refinement Primitives](24370-isosurface-refinement-primitives.md)
Uses eight local update operations to modify isosurface meshes during tetrahedral mesh refinement. Explicitly handles topology changes (splitting, merging) based on local scalar configurations.

## Operating characteristics
- **Time Complexity:** `FINDBORDERS` can be optimized by searching only among the edges of recently modified triangles, rather than the whole triangulation [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Allows for high-detail rendering of merging/separating surfaces while maintaining a coarse mechanical representation [S1, unofficial].
- **Limitations:** Requires regeneration of the geometric mesh after every topology change [S1, unofficial].
- **When to use:** Dynamic implicit surface rendering where surfaces frequently merge or split [S1, unofficial].

## Background
The method originates from research on dynamic triangulation of implicit surfaces, specifically addressing the handling of topology changes (blending and splitting) [S1, unofficial].

## Sources
[S1] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
