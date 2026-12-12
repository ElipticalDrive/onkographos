# Topology Change Handling


## Overview
Topology Change Handling manages the blending and splitting of implicit surfaces in dynamic rendering by decoupling mechanical simulation from geometric representation [S1, unofficial]. It detects topological changes on a geometric mesh and applies corresponding modifications to a mechanical mesh, then regenerates the geometry to maintain a consistent surface representation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A mechanical mesh (triangulation) and a high-resolution geometric mesh derived from it [S1, unofficial].
*   **Output:** Updated mechanical and geometric meshes reflecting new topology (merged or split surfaces) [S1, unofficial].

**Data Structures:**
*   **Mechanical Mesh:** A triangulation where each triangle $\tau$ is an element [S1, unofficial].
*   **Border Edges:** Edges belonging to exactly one triangle [S1, unofficial].
*   **Linked List:** Used to store sequences of neighboring border edges, representing a "hole" in the triangulation [S1, unofficial].

**Algorithm Steps:**
1.  **Detect Topology Changes:** Identify blending or splitting events on the current geometric mesh [S1, unofficial].
2.  **Apply Modifications to Mechanical Mesh:**
    *   **ERASE($\tau$):** Remove triangle $\tau$ from the triangulation [S1, unofficial].
    *   **FINDBORDERS:** Search the modified triangulation for border edges. Group neighboring border edges into linked lists, where each list represents one hole resulting from the ERASE operation [S1, unofficial].
    *   *Note:* The search for border edges need not cover the whole triangulation, but only the edges of triangles that have been recently modified [S1, unofficial].
3.  **Regenerate Geometry:** Re-compute the high-resolution geometric mesh based on the updated mechanical mesh topology [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_topology_change(mechanical_mesh, geometric_mesh):
    # Step 1: Detect topology changes on the geometric mesh
    # Implementation detail: Detect blending/splitting events on the geometric mesh [G]
    change_detected = False # [G]

    if not change_detected:
        return mechanical_mesh, geometric_mesh

    # Step 2: Apply modifications to the mechanical mesh
    # Identify triangles to remove based on detected topology change [G]
    triangles_to_remove = [] # [G]

    for tau in triangles_to_remove:
        ERASE(mechanical_mesh, tau)

    # Find holes created by removal
    holes = FINDBORDERS(mechanical_mesh)
    # holes is a list of two linked lists, each representing a hole [S1, unofficial]

    # Step 3: Regenerate geometry based on updated mechanical mesh topology [G]
    geometric_mesh = regenerate_geometry(mechanical_mesh) # [G]

    return mechanical_mesh, geometric_mesh

def ERASE(mesh, triangle):
    """Remove triangle from the triangulation."""
    mesh.triangles.remove(triangle)
    for edge in triangle.edges:
        edge.triangle_count -= 1

def FINDBORDERS(mesh):
    """
    Search for border edges (count == 1) and group neighboring border edges into linked lists.
    Returns a list of linked lists, each representing a hole.
    Only two holes are created per operation [S1, unofficial].
    Search is limited to edges of recently modified triangles [S1, unofficial].
    """
    border_edges = []
    # Iterate only over edges of triangles that have been modified [S1, unofficial]
    for triangle in mesh.modified_triangles:
        for edge in triangle.edges:
            if edge.triangle_count == 1:
                border_edges.append(edge)

    # Group neighboring border edges into linked lists representing holes [G]
    holes = []
    if border_edges:
        holes.append([border_edges[0]]) # Simplified grouping [G]
    return holes
```

**Parameters:**
*   **Refinement Angle ($\alpha \cdot r$):** Controls the detail of the geometric mesh. A value of $\alpha \cdot r = 20^\circ$ yields a well-detailed mesh from a coarse mechanical representation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hole Count:** The algorithms assume only two holes are created at a time, returning two linked lists [S1, unofficial].
*   **Search Scope:** FINDBORDERS must be optimized to search only relevant edges to avoid performance degradation on large meshes [S1, unofficial].

## Subtopics

### [Topology Change Handling (Blending and Splitting)](23523-topology-change-handling-blending-and-splitting.md)
Handles blending and splitting by detecting changes on a high-resolution geometric mesh and applying modifications to a coarse mechanical mesh. Decouples mechanical simulation from geometric representation.

### [Isosurface Refinement Primitives](24370-isosurface-refinement-primitives.md)
A set of eight local update operations to modify an isosurface mesh during adaptive refinement of a tetrahedral mesh, explicitly handling topology changes like splitting and merging.

## Operating characteristics
*   **Strengths:** Enables finer visual detail without increasing computational strain on the particle system [S1, unofficial].
*   **Limitations:** Requires regeneration of the geometric mesh after mechanical mesh changes, adding computational overhead [S1, unofficial].
*   **Performance:** Not given in the sources.

## Background
This method originates from research on dynamic triangulation of implicit surfaces, specifically addressing the handling of topology changes in metaball rendering [S1, unofficial]. It allows for the representation of complex dynamic shapes using a very coarse mechanical mesh (e.g., four triangles) while maintaining high visual fidelity through adaptive refinement [S1, unofficial].

## Sources
[S1] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
