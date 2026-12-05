# Precomputed Geometric Quantities for Contour Trees

Also called: B-spline contour quantification, Topology Change Graph coloring

## Overview
This method precomputes the geometric properties (area and volume) of all possible contours for a 3D scalar field, enabling real-time evaluation for any selected isovalue without expensive surface extraction [S1]. It differs from post-extraction methods by using a contour tree to hierarchically aggregate B-spline functions, allowing rapid quantification of contour properties [S1].

## How it works
**Inputs:** A 3D scalar field $f$ defined on a simplicial mesh; a contour tree $CT$ of the field [S1].
**Outputs:** Precomputed B-spline functions for area and volume for every edge in the contour tree; a Topology Change Graph (TCG) with nodes colored by geometric quantities [S1].

**Data Structures:**
1.  **Simplicial Mesh:** The domain of $f$ [S1].
2.  **Contour Tree ($CT$):** A graph where nodes are critical points and edges represent continuous families of contours [S1].
3.  **B-spline Functions:** For each simplex $s$, univariate functions $A_s(w)$ (area) and $V_s(w)$ (volume) are precomputed [S1].
4.  **Edge Data:** For each edge $e$ in $CT$, store:
    *   $S_e = \{s(e,1), \dots, s(e,n)\}$: The set of simplices covering the region of the contour class [S1].
    *   $A(e, w)$: The merged area B-spline function [S1].
    *   $V(e, w)$: The merged volume B-spline function [S1].
    *   $V_{e'}$: Precomputed volume constants for upper/lower edges [S1].

**Steps:**
1.  **Compute Simplex Functions:** For each simplex $s$ in the mesh, compute the univariate B-spline functions $A_s(w)$ and $V_s(w)$ representing the area and volume of the isosurface within that simplex as a function of isovalue $w$ [S1].
2.  **Construct Contour Tree:** Build the contour tree $CT$ for the scalar field $f$ [S1].
3.  **Identify Covering Simplices:** For each edge $e = (v_1, v_2)$ in $CT$ (where $f(v_1) \le f(v_2)$), identify the set of simplices $S_e$ that cover the region represented by the contour class of $e$ [S1]. This is done by picking a seed cell in $e$ and propagating to adjacent simplices [S1].
4.  **Compute Edge Area Functions:** For each edge $e$, compute the merged area function $A(e, w)$ by summing the simplex functions:
    $$ A(e, w) = \sum_{k=1}^{n} A_{s(e,k)}(w) $$
    where $n = |S_e|$ [S1].
5.  **Identify Upper/Lower Edges:** For each edge $e$, identify the set of upper edges $E_{upper}(e)$ and lower edges $E_{lower}(e)$ in the contour tree [S1]. These sets define the "inside" or "outside" regions relative to the contour class of $e$ [S1].
6.  **Compute Edge Volumes Incrementally:**
    *   For each edge $e'$ in the contour tree, compute the volume $V_{e'}$ of the region covered by its contour class [S1].
    *   Compute $V_{e'}$ incrementally through the hierarchical structure of the contour tree [S1].
    *   For each edge $e$, compute the merged volume function $V(e, w)$:
        $$ V(e, w) = \sum_{k=1}^{n} V_{s(e,k)}(w) + \sum_{e' \in E(e)} V_{e'} $$
        where $E(e)$ is either $E_{upper}(e)$ or $E_{lower}(e)$, depending on the user's choice of which side (inside/outside) to quantify [S1].
7.  **Runtime Evaluation:** Given an isovalue $w_0$ and an edge $e$, evaluate $A(e, w_0)$ and $V(e, w_0)$ to get the area and volume of the contour [S1].
8.  **TCG Coloring:** Construct a Topology Change Graph (TCG) where nodes represent contour segments [S1]. Color each node based on the geometric quantity (e.g., surface area) of the contour it represents, computed via the precomputed functions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute_geometric_quantities(scalar_field, mesh):
    # Step 1: Compute simplex-level B-splines [S1]
    simplex_area_splines = {}
    simplex_volume_splines = {}
    for simplex in mesh.simplices:
        # Fit univariate B-spline to area/volume vs isovalue for this simplex [G]
        simplex_area_splines[simplex] = lambda w: 0.0  # Standard B-spline evaluation [G]
        simplex_volume_splines[simplex] = lambda w: 0.0

    # Step 2: Build Contour Tree [G]
    contour_tree = build_contour_tree(scalar_field, mesh)

    # Step 3: Identify Covering Simplices [S1]
    edge_covering_simplices = {}
    for edge in contour_tree.edges:
        v1, v2 = edge.vertices
        if scalar_field[v1] > scalar_field[v2]:
            v1, v2 = v2, v1
        # Pick seed cell in edge and propagate to adjacent simplices [S1]
        edge_covering_simplices[edge] = propagate_covering_simplices(edge)

    # Step 4: Compute Edge Area Functions [S1]
    edge_area_functions = {}
    for edge in contour_tree.edges:
        simplices = edge_covering_simplices[edge]
        edge_area_functions[edge] = lambda w, s_list=simplices: sum(simplex_area_splines[s](w) for s in s_list)

    # Step 5: Identify Upper/Lower Edges [S1]
    edge_upper_edges = {e: get_upper_edges(e, contour_tree) for e in contour_tree.edges}
    edge_lower_edges = {e: get_lower_edges(e, contour_tree) for e in contour_tree.edges}

    # Step 6: Compute Edge Volumes Incrementally [S1]
    edge_region_volumes = {}
    for edge in contour_tree.edges:
        # Compute volume of region covered by contour class incrementally [S1]
        edge_region_volumes[edge] = compute_region_volume(edge)

    edge_volume_functions = {}
    for edge in contour_tree.edges:
        simplices = edge_covering_simplices[edge]
        simplex_vol_part = lambda w, s_list=simplices: sum(simplex_volume_splines[s](w) for s in s_list)
        upper_vol_part = sum(edge_region_volumes[e_prime] for e_prime in edge_upper_edges[edge])
        lower_vol_part = sum(edge_region_volumes[e_prime] for e_prime in edge_lower_edges[edge])
        edge_volume_functions[edge] = {
            'simplex_part': simplex_vol_part,
            'upper_region_part': upper_vol_part,
            'lower_region_part': lower_vol_part
        }

    # Step 8: Color TCG nodes [S1]
    tcg = build_topology_change_graph(contour_tree)
    for node in tcg.nodes:
        edge = node.contour_edge
        node.color = edge_area_functions[edge](node.representative_isovalue)

    return edge_area_functions, edge_volume_functions, tcg

def evaluate_contour_properties(edge_area_func, edge_volume_func, isovalue, side='upper'):
    area = edge_area_func(isovalue)
    region_vol = edge_volume_func['upper_region_part'] if side == 'upper' else edge_volume_func['lower_region_part']
    simplex_vol = edge_volume_func['simplex_part'](isovalue)
    return area, simplex_vol + region_vol
```

**Parameters:**
*   **B-spline Degree:** Not given in the sources [S1].
*   **Isosample Resolution:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** B-spline evaluation must be accurate to avoid artifacts in real-time quantification [S1].
*   **Boundary Conditions:** The definition of "inside" vs "outside" depends on the choice of upper or lower edges, which must be consistent with the user's intent [S1].
*   **Degenerate Input:** The method assumes a valid simplicial mesh and a well-defined contour tree [S1].

## Subtopics

### Volumetric Divergence Metric
Computes divergence of vector fields to identify flow features. Use when analyzing fluid dynamics rather than scalar topology. [Volumetric Divergence Metric](12575-volumetric-divergence-metric.md)

### Curvature-Based Anisotropy Estimation
Estimates anisotropy using curvature tensors. Use when directional properties of surfaces are more important than topological quantification. [Curvature-Based Anisotropy Estimation](16471-curvature-based-anisotropy-estimation.md)

## Operating characteristics
*   **Time Complexity:** Precomputation requires evaluating B-splines for all simplices and building the contour tree [S1]. Runtime evaluation is fast and supports real-time interactive exploration [S1].
*   **Memory Complexity:** Requires storing B-spline coefficients for all simplices and edges [S1]. Not given in the sources [S1].
*   **Strengths:** Enables real-time interactive exploration of topological features without repeated surface extraction [S1].
*   **Limitations:** Requires precomputation for each timestep in time-varying data [S1]. Not given in the sources [S1].
*   **When to use:** Interactive visualization of time-varying scalar fields where users need to quickly assess geometric properties of contours [S1].
*   **When not to use:** When only a single isosurface extraction is needed, as the overhead of precomputation may not be justified [S1].

## Background
The method is described in [S1]. It addresses the limitation of traditional approaches that extract features first and then compute geometric properties, which is too slow for interactive applications [S1]. It is used in the visualization of turbulent vortex structures and other time-varying scalar fields [S1].

## Sources
[S1] Time-varying contour topology, https://doi.org/10.1109/tvcg.2006.16, fetched 2026-11-08
