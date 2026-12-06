# Topology Change Handling


## Overview
Topology Change Handling manages the blending and splitting of surfaces in dynamic implicit surface rendering by detecting topological events on a geometric mesh and updating the underlying mechanical mesh accordingly [S1, unofficial]. It sets itself apart from sibling methods by explicitly regenerating the geometric mesh after mechanical mesh modifications, decoupling the mechanical simulation from the geometric representation [S1, unofficial].

## How it works
The method operates on two mesh representations: a geometric mesh (used for rendering and detection) and a mechanical mesh (the data structure used for refinement and topology management) [S1, unofficial]. The process ensures that when the implicit surface topology changes, the mechanical mesh is updated to reflect the new connectivity before the geometric mesh is regenerated [S1, unofficial].

### Inputs and Outputs
- **Input**: Current geometric mesh, current mechanical mesh, implicit field parameters.
- **Output**: Updated mechanical mesh, regenerated geometric mesh.

### Data Structures
- **Triangulation**: A set of triangles $\tau$.
- **Border Edge List**: A linked list structure where each list represents a "hole" (a boundary created by removing triangles) in the triangulation [S1, unofficial].

### Steps
1. **Detect Topology Changes**: Monitor the geometric mesh for topological changes (blending or splitting) [S1, unofficial].
2. **Apply Modifications to Mechanical Mesh**: Identify triangles $\tau$ that need removal, call `ERASE(τ)` to remove them from the mechanical mesh triangulation, then call `FINDBORDERS` to identify the resulting holes [S1, unofficial].
3. **Regenerate Geometry**: Re-compute the geometric mesh based on the updated mechanical mesh [S1, unofficial].

### Procedures

**ERASE(τ)**
Removes triangle $\tau$ from the triangulation [S1, unofficial].

**FINDBORDERS**
Searches the triangulation for border edges (edges belonging to only one triangle) and groups neighboring border edges into linked lists [S1, unofficial]. The search is optimized to run only on edges of triangles that have been modified, not the whole triangulation [S1, unofficial]. The algorithm assumes that each topology change creates exactly two holes (two linked lists) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_topology_change(geometric_mesh, mechanical_mesh):
    # Step 1: Detect topology changes on the geometric mesh
    # [G] Compare current geometric mesh connectivity/state with previous state to identify merging/splitting events.
    topology_changed = True  # Placeholder for detection logic

    if not topology_changed:
        return

    # Step 2: Apply modifications to the mechanical mesh
    # [G] Identify triangles τ that need removal due to the topology change.
    triangles_to_remove = []  # Placeholder for identification logic
    
    for tau in triangles_to_remove:
        # ERASE(τ): Remove triangle τ from the triangulation
        mechanical_mesh.triangulation.remove(tau)
        
    # FINDBORDERS: Search for border edges and group them into linked lists
    holes = find_borders(mechanical_mesh, triangles_to_remove)
    
    # Step 3: Regenerate the geometry since the mechanical mesh has changed
    # [G] Re-compute the geometric mesh based on the updated mechanical mesh.
    geometric_mesh = None  # Placeholder for regeneration logic

def find_borders(mechanical_mesh, modified_triangles):
    border_edges = set()
    for tau in modified_triangles:
        for edge in tau.edges:
            if mechanical_mesh.triangulation.edge_count(edge) == 1:
                border_edges.add(edge)
                
    holes = []
    visited_edges = set()
    
    for edge in border_edges:
        if edge not in visited_edges:
            current_list = []
            current_edge = edge
            while current_edge not in visited_edges:
                visited_edges.add(current_edge)
                current_list.append(current_edge)
                
                next_edge = None
                for candidate in border_edges - visited_edges:
                    # Edges are tuples of vertex indices; check for shared vertex
                    if set(current_edge).intersection(set(candidate)):
                        next_edge = candidate
                        break
                current_edge = next_edge
                if current_edge is None:
                    break
            holes.append(current_list)
            
    return holes
```

### Parameters and Edge Cases
- **Optimization**: `FINDBORDERS` searches only edges of modified triangles, not the entire triangulation [S1, unofficial].
- **Assumption**: Each topology change creates exactly two holes (two linked lists) [S1, unofficial].
- **Pitfall**: Violating the two-hole assumption may cause incorrect boundary generation [S1, unofficial].
- **Parameter**: Refinement uses $\alpha \cdot r = 20^\circ$ for detail on coarse meshes [S1, unofficial].

## Subtopics

### [Topology Change Handling (Blending and Splitting)](23523-topology-change-handling-blending-and-splitting.md)
Handles merging and separating in dynamic implicit surface rendering by detecting changes on a high-resolution geometric mesh and applying modifications to a coarse mechanical mesh. Decouples mechanical simulation from geometric representation, enabling larger time steps and finer visual detail compared to mass-spring systems.

## Operating characteristics
- **Complexity**: `FINDBORDERS` complexity is proportional to the number of edges in the modified triangles, not the entire mesh [S1, unofficial].
- **Performance**: Allows refinement on extremely coarse meshes (e.g., 4 triangles for a metaball) while maintaining detail [S1, unofficial].
- **Limitations**: Relies on explicit detection of topology changes on the geometric mesh [S1, unofficial].

## Background
The method originates from "Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes" [S1, unofficial]. It is used for maintaining consistent triangulation when implicit surfaces merge or split [S1, unofficial]. The approach separates detection (geometric mesh) from data structure management (mechanical mesh) [S1, unofficial].

## Sources
[S1] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
