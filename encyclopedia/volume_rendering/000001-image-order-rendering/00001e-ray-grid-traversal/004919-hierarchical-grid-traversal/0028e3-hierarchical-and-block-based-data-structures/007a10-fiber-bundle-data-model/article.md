# Fiber Bundle Data Model

Also called: Vish Visualization Shell data model, seven-level hierarchy

## Overview
The Fiber Bundle Data Model is a hierarchical data organization framework that structures scientific visualization data into a seven-level hierarchy based on fiber bundle theory [S1, book]. It solves the problem of ad-hoc data handling by providing a systematic, generic, and reusable approach to modeling diverse datasets, unifying particle sets and uniform grids under a common data management interface [S1, book]. It differs from sibling methods like [Residency Octree](4950-residency-octree.md) or [Multiresolution with Octree Bricking](6106-multiresolution-with-octree-bricking.md) by exposing a strict semantic hierarchy (Slice, Grid, Skeleton, Representation, Field, Fragment, Component) rather than a purely spatial subdivision tree, allowing algorithms to rely on common data management functions regardless of the underlying geometric topology [S1, book].

## How it works
The model organizes data into a strict seven-level hierarchy [S1, book]. Only the **Grid** and **Field** levels are exposed to the end-user; the remaining levels serve internal mathematical description and HPC domain decomposition [S1, book]. Actual numerical array data resides exclusively at the final level (**Component**) [S1, book]. Each array is accessed via a hierarchical path traversing these levels, functioning like a filesystem directory structure [S1, book].

### Data Structures and Layout
The hierarchy consists of the following levels, ordered from root to leaf [S1, book]:

1.  **Slice**: Bundles data by parameter space (e.g., physical time) [S1, book].
2.  **Grid**: Bundles data related to a geometric entity [S1, book].
3.  **Skeleton**: Bundles data related to a topological property [S1, book]. Stores topological invariants as integer values [S1, book]:
    *   **Dimensionality**: Intrinsic property defined by neighborhood information, which can be explicit (neighbor maps for particle sets) or implicit (n-dimensional arrays for structured grids) [S1, book].
    *   **Index Depth**: Dereference/pointer indirection for agglomerations; vertices are assigned depth 0, k-cells constructed from vertices are depth 1, and complexes of cells are depth 2 [S1, book].
    *   **Refinement**: Used for adaptive mesh refinement by adding additional Skeletons [S1, book].
4.  **Representation**: Bundles data related to a specific coordinate system [S1, book]. Coordinate positions are specified as: explicitly at each point (curvilinear grid), via a tensor product of 1D arrays (rectilinear grid), or by defining only the bounding box (uniform grid) [S1, book].
5.  **Field**: Contains data representing a physical quantity [S1, book].
6.  **Fragment** (Optional): Contains a subset of a data field, used for multiblock data distribution instead of a contiguous volume [S1, book].
7.  **Component** (Optional): Contains a component of a multi-valued field; actual numerical arrays reside here [S1, book].

### Path Notation
Paths use forward slashes and arrows to denote hierarchy traversal [S1, book]. The root is denoted by `/` [S1, book].
Example for dark matter positions at time 3.4 Gy:
`/ Slice -> 3.4Gy Grid -> Dark Matter Skeleton -> Vertices Representation -> Cartesian Chart Field -> Positions` [S1, book].
Example for a structured grid density field:
`/ -> 3.4Gy -> Dark Matter -> Vertices:32x32x32 -> Cartesian Chart -> Density` [S1, book].

### Implementation Steps
1.  **Define Base Space**: Determine the topological properties of the dataset [S1, book]. If neighborhood information is unknown (particle set), dimensionality is zero [S1, book]. If structured, dimensionality is defined implicitly by the n-dimensional array [S1, book].
2.  **Construct Skeleton**: Create the Skeleton node with integer invariants (dimensionality, index depth, refinement) [S1, book]. For structured grids, this may include grid dimensions (e.g., `32x32x32`) [S1, book].
3.  **Define Representation**: Select the coordinate system (Curvilinear, Rectilinear, or Uniform) and store coordinate data accordingly [S1, book].
4.  **Attach Field**: Link the physical quantity field to the Representation [S1, book].
5.  **Decompose (Optional)**: If using HPC domain decomposition, insert Fragment nodes to specify block distributions [S1, book]. If multi-valued, insert Component nodes to separate field components [S1, book].
6.  **Access Data**: Retrieve numerical arrays by traversing the path from the root to the Component level [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class FiberBundleNode:
    def __init__(self, level_name, properties=None):
        self.level_name = level_name
        self.properties = properties or {}
        self.children = []
        self.parent = None

    def add_child(self, child_node):
        child_node.parent = self
        self.children.append(child_node)

    def get_path(self):
        if self.parent is None:
            return "/"
        return self.parent.get_path() + " -> " + self.level_name

class FiberBundleModel:
    def __init__(self):
        self.root = FiberBundleNode("Root")

    def create_dataset(self, time, entity_name, dimensionality, index_depth, 
                       coord_type, field_name, data_array, dimensions=None):
        # Level 1: Slice
        slice_node = FiberBundleNode("Slice", {"time": time})
        self.root.add_child(slice_node)

        # Level 2: Grid
        grid_node = FiberBundleNode("Grid", {"entity": entity_name})
        slice_node.add_child(grid_node)

        # Level 3: Skeleton
        skeleton_props = {
            "dimensionality": dimensionality,
            "index_depth": index_depth
        }
        if dimensions is not None:
            skeleton_props["dimensions"] = dimensions
        skeleton_node = FiberBundleNode("Skeleton", skeleton_props)
        grid_node.add_child(skeleton_node)

        # Level 4: Representation
        representation_node = FiberBundleNode("Representation", {"coord_type": coord_type})
        skeleton_node.add_child(representation_node)

        # Level 5: Field
        field_node = FiberBundleNode("Field", {"name": field_name})
        representation_node.add_child(field_node)

        # Level 6 & 7: Fragment and Component (Optional)
        # In a full implementation, Fragment would handle block distribution
        # and Component would handle multi-valued field separation.
        component_node = FiberBundleNode("Component", {"data": data_array})
        field_node.add_child(component_node)

        return component_node

    def get_data(self, path_parts):
        current_node = self.root
        for part in path_parts:
            found = False
            for child in current_node.children:
                if child.level_name == part:
                    current_node = child
                    found = True
                    break
            if not found:
                raise ValueError(f"Path not found: {part}")
        return current_node.properties.get("data")
```

### Edge Cases and Pitfalls
*   **Dimensionality Ambiguity**: The model unifies particle sets and grids by treating the difference solely as the dimensionality of the vertex skeleton [S1, book]. Implementers must correctly identify whether neighborhood information is explicit (particle) or implicit (grid) to set the dimensionality invariant [S1, book].
*   **Optional Levels**: The Fragment and Component levels are optional [S1, book]. If omitted, the Field level directly holds the data [S1, book]. Implementers must handle both cases when accessing numerical arrays [S1, book].
*   **Coordinate Specification**: The Representation level supports three coordinate types [S1, book]. Implementers must ensure the coordinate data matches the specified type (explicit points, tensor product arrays, or bounding box) [S1, book].

## Operating characteristics
*   **Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Unifies diverse data types (particles, uniform grids, curvilinear grids) under a common interface, reducing the learning curve for application developers and end-users [S1, book]. Supports adaptive mesh refinement and multiblock data distribution natively through the hierarchy [S1, book].
*   **Limitations**: Limited in applicability to a certain type of data, though this class is broad enough for most scientific visualization cases [S1, book].

## Background
The approach is based on the Vish Visualization Shell (Benger et al., 2007) [S1, book]. It was designed to contrast ad-hoc visualization solutions by routing all data structures and visualization methods through a common denominator [S1, book]. The model is based on fiber bundle theory, which intends to unify various branches of mathematics through a common treatment [S1, book]. It has been specifically discussed for its applicability to datasets from astrophysical simulations [S1, book].

## Sources
[S1] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
