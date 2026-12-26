# Fiber Bundle Data Model

Also called: Vish Visualization Shell data model, seven-level hierarchy

## Overview
The Fiber Bundle Data Model is a hierarchical framework for organizing scientific visualization data, casting diverse datasets into a strict seven-level structure based on fiber bundle theory [S1, book]. It provides a systematic, generic, and reusable approach to modeling and visualizing data by routing all structures through a common denominator, contrasting with ad-hoc solutions [S1, book]. Unlike sibling methods that focus primarily on spatial subdivision for rendering acceleration (e.g., [Ray-marching reference (min-max octree accelerated)](1554-ray-marching-reference-min-max-octree-accelerated.md)), this model focuses on semantic unification of particle sets, grids, and adaptive meshes through a filesystem-like path traversal [S1, book].

## How it works
The model organizes data into a seven-level hierarchy [S1, book]. Each data array is accessed via a hierarchical path traversing these levels, similar to a file in a filesystem [S1, book].

### Inputs and Outputs
- **Input**: Raw scientific data (e.g., simulation outputs, particle positions, field values) [S1, book].
- **Output**: A structured hierarchy of nodes defining the data's semantic and topological properties, with numerical arrays residing at the leaf level [S1, book].

### Data Structures
The hierarchy consists of seven levels [S1, book]. Only the **Grid** and **Field** levels are exposed to the end-user; the others serve internal mathematical description and HPC domain decomposition [S1, book].

1.  **Slice**: Bundles data by parameter space (e.g., time) [S1, book].
2.  **Grid**: Bundles data related to a geometric entity [S1, book].
3.  **Skeleton**: Bundles data related to a topological property [S1, book]. Stores topological invariants as integers:
    -   **Dimensionality**: Intrinsic property defined by neighborhood information (explicit neighbor maps for particles or implicit n-dimensional arrays for structured grids) [S1, book].
    -   **Index Depth**: Dereference/pointer indirection for agglomerations [S1, book]. Vertices have depth 0; k-cells constructed from vertices have depth 1; complexes of cells have depth 2 [S1, book].
    -   **Refinement**: Used for adaptive mesh refinement (additional Skeletons) [S1, book].
4.  **Representation**: Bundles data related to a specific coordinate system [S1, book]. Coordinate positions can be:
    -   Explicitly at each point (curvilinear grid) [S1, book].
    -   Via a tensor product of 1D arrays (rectilinear grid) [S1, book].
    -   By defining only the bounding box (uniform grid) [S1, book].
5.  **Field**: Contains data representing a physical quantity [S1, book].
6.  **Fragment** (Optional): Subset of a data field, used for multiblock data distribution [S1, book].
7.  **Component** (Optional): Component of a multi-valued field [S1, book]. Actual numerical array data resides exclusively here [S1, book].

### Path Notation
Paths use forward slashes and arrows to denote hierarchy traversal [S1, book]. The root node bundles all data [S1, book].
Example for dark matter positions at time 3.4Gy:
`/ Slice -> 3.4Gy Grid -> Dark Matter Skeleton -> Vertices Representation -> Cartesian Chart Field -> Positions` [S1, book]

### Algorithm: Data Access
To access a specific data array, the system traverses the hierarchy defined by the path [S1, book].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, name: str, children: dict = None, data: list = None):
        self.name = name
        self.children = children or {}
        self.data = data

    def get_child(self, name: str) -> 'Node':
        return self.children.get(name)

    def is_component(self) -> bool:
        return self.data is not None

    def get_array_data(self) -> list:
        return self.data

def get_data(root_node: Node, path: str) -> list:
    """
    Retrieves numerical data from the Fiber Bundle hierarchy.
    root_node: The root Node of the hierarchy.
    path: String representing the hierarchical path, e.g., "/Slice->Grid->Skeleton->Representation->Field->Component"
    Returns: The numerical array at the Component level.
    """
    # Split path into levels, ignoring empty strings from leading slash
    levels = [p.strip() for p in path.split('->') if p.strip()]

    current_node = root_node

    # Traverse the hierarchy
    for level_name in levels:
        child = current_node.get_child(level_name)
        if child is None:
            raise KeyError(f"Path segment '{level_name}' not found in hierarchy")
        current_node = child

    # The final node should be a Component containing the actual numerical array
    if not current_node.is_component():
        raise ValueError("Path does not terminate at a Component level")

    return current_node.get_array_data()
```

### Parameters and Edge Cases
-   **Unification of Data Types**: Particle sets and uniform grids are unified by treating the difference solely as the dimensionality of the vertex skeleton [S1, book]. Algorithms rely on common data management functions regardless of this distinction [S1, book].
-   **Multiblock Data**: Implemented by using the Fragment level to specify block distributions instead of a contiguous volume [S1, book].
-   **Adaptive Mesh Refinement**: Implemented by adding refinement levels as additional Skeletons [S1, book].
-   **Coordinate Specification**: The model supports curvilinear, rectilinear, and uniform grids via the Representation level [S1, book].

## Operating characteristics
-   **Complexity**: Not given in the sources.
-   **Performance**: Not given in the sources.
-   **Strengths**: Provides a systematic approach for modeling data and visualizing them, reducing the learning curve for application developers and end-users by avoiding ad-hoc solutions [S1, book]. Unifies various data types (particles, grids) under a common framework [S1, book].
-   **Limitations**: The concrete data structure is limited in applicability to a certain type of data, although this class is broad enough to address most cases in scientific visualization [S1, book].

## Background
The model is based on the Vish Visualization Shell (Benger et al., 2007) and was discussed for its applicability to datasets from astrophysical simulations [S1, book]. It aims to unify various branches of mathematics through a common treatment [S1, book]. The seven-level hierarchy was introduced in Benger et al. (2010) and Benger (2008) [S1, book].

## Sources
[S1] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
