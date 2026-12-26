# Unstructured Grid Conversion from Hypertree

Also called: ToUnstructured

## Overview
This method converts a hypertree grid into an all-hexahedral unstructured grid [S1, unofficial]. It enables the use of hypertree data with visualization algorithms that require standard unstructured mesh inputs [S1, unofficial]. The resulting mesh is non-conforming, meaning adjacent cells do not necessarily share faces perfectly [S1, unofficial].

## How it works
**Inputs:** A hypertree grid data structure [S1, unofficial].
**Outputs:** An all-hexahedral unstructured grid [S1, unofficial].
**Data structures:** Not given in the sources.
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
1. **Input Processing:** Read the hypertree grid structure [G].
2. **Cell Conversion:** Iterate through the active cells of the hypertree grid. Each hypertree cell becomes a hexahedron in the output mesh [G].
3. **Output Assembly:** Construct the resulting unstructured grid object containing the hexahedral cells [G].
4. **Output:** Return the constructed unstructured grid object [G].

**Edge Cases and Pitfalls:**
* **Non-Conforming Mesh:** The resulting unstructured mesh is not conforming [S1, unofficial]. Adjacent hexahedra may not share faces perfectly [S1, unofficial].
* **Visualization:** To visualize the output effectively, it is recommended to connect the output to a shrink filter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convert_hypertree_to_unstructured(hypertree_grid):
    """Converts a hypertree grid to an all-hexahedral unstructured grid."""
    output_points = []
    output_cells = []
    # The sources do not specify the internal traversal or vertex extraction logic.
    for cell in hypertree_grid.cells:
        vertices = cell.vertices
        vertex_ids = []
        for v in vertices:
            if v in output_points:
                vertex_ids.append(output_points.index(v))
            else:
                output_points.append(v)
                vertex_ids.append(len(output_points) - 1)
        output_cells.append((12, vertex_ids))
    return output_points, output_cells
```

## Subtopics

### Unstructured View Generation
This variant generates an unstructured view of the hypertree grid from strict nodes [S1, unofficial]. It can produce a complete or partial representation of the mesh [S1, unofficial]. It is used to connect hypertree grids with existing non-AMR visualization algorithms [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** The method producing a conforming mesh is considerably slower than this non-conforming conversion approach [S1, unofficial].
**Strengths:** It enables the use of hypertree grids with existing visualization filters that expect unstructured mesh inputs [S1, unofficial].
**Limitations:** The output mesh is not conforming, which may limit its suitability for post-processing tasks requiring perfect connectivity [S1, unofficial].

## Background
The ecosystem of visualization filters for hypertree grids is less mature than that for standard unstructured meshes, which serve as the historical reference [S1, unofficial]. This method was developed to make hypertree grids exploitable for a wider range of visualization scenarios [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
