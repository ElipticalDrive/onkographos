# Dual Nodes Generation with Connectivity Inversion

Also called: DMC with Ambiguous Face Handling, Tunnel Recovery

## Overview
This method resolves non-manifold edges and self-intersecting triangles in Dual Marching Cubes (DMC) surface extraction by modifying dual node placement on ambiguous faces. It differs from standard DMC, which relies solely on inside (blue) connected components, by incorporating outside (white) connected components to ensure that shared ambiguous faces generate distinct, properly connected dual nodes [S1]. This approach recovers topological features like tunnels that standard DMC collapses [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on an octree grid; an isovalue $\lambda$; a list of octree cells identified as having DMC configuration indices 2B or 3B (ambiguous faces) [S1].
*   **Output:** A manifold triangular mesh representing the isosurface $\partial V$ [S1].

**Data Structures:**
*   **Cell Graph:** Each octree cell is treated as a graph $G=(V, E)$ with 8 vertices and 12 edges [S1].
*   **Vertex Classification:**
    *   **Blue ($B$):** Vertices with scalar value $< \lambda$ (inside $\partial V$) [S1].
    *   **White ($W$):** Vertices with scalar value $> \lambda$ (outside $\partial V$) [S1].
*   **Connected Components:** Sets of vertices connected by edges where both endpoints share the same color (Blue or White) [S1].

**Algorithm Steps:**
1.  **Graph Construction:** For each cell $c$, construct the graph of its 8 vertices and 12 edges [S1].
2.  **Component Identification:**
    *   Identify all **Blue Connected Components** ($BC_i$): sets of blue vertices connected by blue-blue edges [S1].
    *   Identify all **White Connected Components** ($WC_j$): sets of white vertices connected by white-white edges [S1].
3.  **Ambiguity Detection:** Identify cells $c$ that have a single Blue Connected Component ($|BC| = 1$) and one or more ambiguous faces (faces shared with adjacent cells that also have $|BC|=1$) [S1].
4.  **Connectivity Inversion:**
    *   For a cell $c$ with a single blue component but multiple white components (implied by the existence of an ambiguous face), do not generate a single dual node based on the blue component [S1].
    *   Instead, generate dual nodes based on the **White Connected Components** [S1].
    *   Specifically, if an ambiguous face exists, it implies at least two white connected components in the adjacent cells [S1].
    *   Generate distinct dual nodes for each relevant white component within cell $c$ and its adjacent cells $A_c$ sharing the ambiguous face [S1].
5.  **Mesh Generation:** Create surface patches using the Dual Marching Cubes Look-Up Table (LUT) logic, but constrained by the white component connectivity derived in Step 4 [S1]. This ensures two vertices are created where standard DMC would create one, preventing non-manifold edges [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_dual_nodes(cell, isovalue):
    """
    Generates dual nodes for a single cell, handling ambiguous faces
    via connectivity inversion.
    """
    # 1. Classify vertices
    blue_vertices = [v for v in cell.vertices if v.value < isovalue]
    white_vertices = [v for v in cell.vertices if v.value > isovalue]
    
    # 2. Build adjacency graph for the cell
    # Edges exist between vertices if they are connected in the grid
    graph = build_cell_graph(cell.vertices, cell.edges)
    
    # 3. Find connected components
    blue_components = find_connected_components(graph, blue_vertices)
    white_components = find_connected_components(graph, white_vertices)
    
    # 4. Check for ambiguous face condition
    # Ambiguous face: shared boundary with adjacent cell having single blue component
    is_ambiguous = check_ambiguous_faces(cell, blue_components)
    
    if is_ambiguous and len(blue_components) == 1:
        # Connectivity Inversion: Use white components to generate nodes
        # This prevents non-manifold edges by ensuring distinct nodes
        # for the tunnel/surface separation
        dual_nodes = []
        for wc in white_components:
            if len(wc) > 0:
                # Generate dual node position for this white component
                # Position is typically the centroid or a specific interpolation
                # of the white vertices in the component
                node_pos = compute_dual_node_position(wc, cell)
                dual_nodes.append(node_pos)
        return dual_nodes
    else:
        # Standard DMC behavior for non-ambiguous or multi-blue cases
        # Use blue components as per standard DMC LUT
        dual_nodes = []
        for bc in blue_components:
            if len(bc) > 0:
                node_pos = compute_dual_node_position(bc, cell)
                dual_nodes.append(node_pos)
        return dual_nodes

def compute_dual_node_position(component, cell):
    """
    Computes the position of a dual node for a connected component.
    [G] Standard DMC places the dual node at the centroid of the 
    component's vertices or uses linear interpolation along edges.
    Here we assume a centroid calculation for simplicity as exact 
    formula is not specified in [S1] beyond "using connected components".
    """
    if not component:
        return None
    
    # Sum of coordinates
    sum_x = sum(v.x for v in component)
    sum_y = sum(v.y for v in component)
    sum_z = sum(v.z for v in component)
    
    # Centroid
    n = len(component)
    return Vector3(sum_x / n, sum_y / n, sum_z / n)
```

**Parameters:**
*   **Isovalue ($\lambda$):** The threshold for surface extraction. Typical values depend on the dataset [S1].
*   **Curvature Parameter ($\lambda$):** In the tested dataset, a value of 0.9 was used [S1].

**Edge Cases and Pitfalls:**
*   **Non-manifold Edges:** Standard DMC creates non-manifold edges when two portions of the surface share a common edge due to ambiguous face configurations [S1]. This method prevents this by generating two vertices instead of one [S1].
*   **Tunnel Recovery:** Standard DMC may fail to recover tunnels in the surface $\partial V$ [S1]. This method explicitly recovers them by distinguishing white components [S1].
*   **Multiple Ambiguous Faces:** Cells with three ambiguous faces and more than one blue component are handled by the standard DMC logic or specific extensions, as the single-blue-component inversion does not apply [S1].

## Operating characteristics
*   **Complexity:** The method adds a graph traversal step (connected components) per cell. This is $O(V+E)$ per cell, which is constant for a cube (8 vertices, 12 edges).
*   **Performance:** On the 'Block' dataset (512x512x128 voxels, $\lambda=0.9$, max depth 7), the algorithm produced 46,888 triangles compared to DMC2's 54,888 triangles [S1].
*   **Quality:** DMC2 produced more degenerated triangles and had problems capturing sharp edges [S1]. The proposed method yields a more refined mesh with fewer triangles and better edge preservation [S1].
*   **Strengths:** Guarantees manifoldness on ambiguous faces; recovers tunnels; reduces degenerate triangles.
*   **Limitations:** Requires checking connectivity of adjacent cells for ambiguous faces; slightly more complex logic than standard DMC.

## Background
*   **Origin:** The method is described in "Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees" [S1].
*   **Development:** It addresses limitations in Dual Marching Cubes (DMC) and DMC2, specifically the generation of non-manifold edges and failure to capture sharp features or tunnels [S1].
*   **Usage:** Used in adaptive surface extraction from anisotropic volumetric data using generalized octrees [S1].

## Sources
[S1] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29
