# Scalar Range Calculation

Also called: Global Scalar Range Computation, Union of Point and Cell Ranges

## Overview
Scalar Range Calculation determines the global minimum and maximum values for scalar fields in a volume dataset to establish the normalization range for visualization [S1, unofficial]. It aggregates extremal values from both point and cell data structures, distinguishing itself from [Local Density Bounds via Sliding Window](12750-local-density-bounds-via-sliding-window.md) by computing a static global range rather than local adaptive bounds, and from [Data Bounds Determination](3997-data-bounds-determination.md) by focusing on scalar extents rather than spatial coordinates [G].

## How it works
**Inputs:** A mesh object containing `pointScalars` (point-based scalar values), `cellScalars` (cell-based scalar values), and optionally a legacy `scalars` vector [S1, unofficial]. An optional `scalarName` parameter restricts calculation to a specific field [S1, unofficial].

**Outputs:** A global scalar range defined by `scalarMin` and `scalarMax` [S1, unofficial].

**Data Structures:** Two range maps storing `(min, max)` tuples keyed by field name, one for point data and one for cell data [S1, unofficial].

**Steps:**
1. Initialize the point and cell range maps as empty.
2. Iterate over `mesh.attributes->pointScalars` and `mesh.attributes->cellScalars`. For each vector, compute its minimum and maximum values and store the pair in the respective range map [S1, unofficial].
3. If `scalarName` is specified, retrieve its point range $R_p$ and cell range $R_c$ from the maps. If both exist, set `scalarMin` to $\min(R_p^{\min}, R_c^{\min})$ and `scalarMax` to $\max(R_p^{\max}, R_c^{\max})$. If only one exists, use that range directly [S1, unofficial].
4. If `scalarName` is not specified, compute the union across all fields in both maps by taking the minimum of all stored minimums and the maximum of all stored maximums [G].
5. If `pointScalars` is absent, compute the range from the legacy `mesh.scalars` vector instead [S1, unofficial].

**Formulas:**
- Union of point and cell ranges for a field: $R_{\text{union}} = [\min(R_p^{\min}, R_c^{\min}), \max(R_p^{\max}, R_c^{\max})]$ where $R_p$ and $R_c$ are the point and cell ranges [S1, unofficial].
- Global range across all fields: $R_{\text{global}} = [\min_{f \in \text{fields}} R_f^{\min}, \max_{f \in \text{fields}} R_f^{\max}]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_scalar_range(mesh, scalar_name=None):
    point_ranges = {}
    cell_ranges = {}

    # Step 2: Iterate over point and cell scalars
    if hasattr(mesh, 'attributes') and hasattr(mesh.attributes, 'pointScalars'):
        for name, values in mesh.attributes.pointScalars.items():
            point_ranges[name] = (min(values), max(values))

    if hasattr(mesh, 'attributes') and hasattr(mesh.attributes, 'cellScalars'):
        for name, values in mesh.attributes.cellScalars.items():
            cell_ranges[name] = (min(values), max(values))

    # Step 5: Legacy fallback if no point scalars
    if not point_ranges:
        if hasattr(mesh, 'scalars') and mesh.scalars is not None:
            return (min(mesh.scalars), max(mesh.scalars))
        else:
            raise ValueError("No scalar data available")

    # Step 3 & 4: Handle scalarName or global union
    if scalar_name is not None:
        p_range = point_ranges.get(scalar_name)
        c_range = cell_ranges.get(scalar_name)
        if p_range is not None and c_range is not None:
            return (min(p_range[0], c_range[0]), max(p_range[1], c_range[1]))
        elif p_range is not None:
            return p_range
        elif c_range is not None:
            return c_range
        else:
            raise ValueError(f"Scalar '{scalar_name}' not found in point or cell data")
    else:
        all_mins = [r[0] for r in point_ranges.values()] + [r[0] for r in cell_ranges.values()]
        all_maxs = [r[1] for r in point_ranges.values()] + [r[1] for r in cell_ranges.values()]
        return (min(all_mins), max(all_maxs))
```

**Parameters:**
- `scalar_name`: Optional string. If provided, restricts calculation to this field [S1, unofficial]. If omitted, calculates the union of all fields [G].

**Edge Cases:**
- **Legacy Fallback:** If `pointScalars` is empty but `mesh.scalars` exists, the legacy vector is used [S1, unofficial].
- **Missing Field:** If `scalar_name` is specified but not found in either point or cell data, an error is raised [G].

## Subtopics

### [MinMaxVoxel](13073-minmaxvoxel.md)
Computes the scalar value range for active voxels in sparse volume trees by iterating over active leaf nodes to find extremal values. It is chosen when working with hierarchical AMR data structures where a global range is needed for transfer function mapping and normalization. It differs from spatial bounding box calculations by focusing on scalar values rather than coordinates [G].

## Operating characteristics
- **Time Complexity:** Linear with respect to the total number of point and cell scalar values, $O(N_p + N_c)$, where $N_p$ is the number of point scalars and $N_c$ is the number of cell scalars [G].
- **Memory Complexity:** $O(F)$ auxiliary space where $F$ is the number of scalar fields to store intermediate ranges, or $O(1)$ if computed in a single streaming pass [G].
- **Strengths:** Simple, deterministic, and provides a consistent global range for all visualization components [G].
- **Limitations:** Does not account for local variations or density; may be dominated by outliers if present [G].
- **When to Use:** When a global normalization is required for consistent color mapping across the entire volume [G].
- **When Not to Use:** When local features are more important than global extremes, or when dealing with very large datasets where a sliding window approach is more memory-efficient [G].

## Background
This method originates from implementations in scientific visualization libraries such as SciRender, which handle CFD mesh data [S1, unofficial]. The approach of unifying point and cell ranges ensures that both vertex-based and element-based scalar fields are considered in the visualization pipeline [S1, unofficial].

## Sources
[S1] thermeng/SciRender, https://github.com/thermeng/SciRender, fetched 2026-10-26 (unofficial)
