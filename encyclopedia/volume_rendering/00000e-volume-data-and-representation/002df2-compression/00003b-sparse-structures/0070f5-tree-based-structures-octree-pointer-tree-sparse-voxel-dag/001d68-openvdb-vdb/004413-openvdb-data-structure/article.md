# OpenVDB Data Structure

Also called: Blender Volume Object (OpenVDB), OpenVDB Volume, OpenVDB Volume Object, Volume Object, Volume Object Data Structure

## Overview
The OpenVDB Data Structure method provides a 1:1 mapping of the OpenVDB sparse tree representation to a rectangular grid, enabling efficient storage and rendering of volumetric data such as smoke and fluids [S1][S2, unofficial]. It utilizes a hierarchical tree structure with $8 \times 8 \times 8$ leaf nodes to represent the volume [S1]. Unlike dense volume representations, it supports multiple named grids (e.g., density, color) within a single object, facilitating complex material shading in VFX pipelines [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A file path to an OpenVDB (`.vdb`) file or a procedural generation modifier; grid names (strings); transform matrices (linear or perspective) [S1][S2, unofficial].
*   **Output:** A `Volume` datablock containing a list of `VolumeGrid` objects, each holding an OpenVDB grid structure [S1].

**Data Structures:**
The data hierarchy comprises the following components [S1]:
1.  **Volume Datablock:** Contains a list of `VolumeGrid` objects and a `filepath` string [S1]. It manages on-demand loading of grid metadata and tree data [S1].
2.  **VolumeGrid:** Contains a single OpenVDB grid [S1].
3.  **OpenVDB Grid:** Composed of Metadata (name and other fields), a Transform (linear or perspective matrix mapping voxel indices to object space), and a Tree (hierarchical node structure with leaf nodes containing a fixed-size grid of $8 \times 8 \times 8$ voxels) [S1].

**Loading Process:**
The system employs lazy loading to manage memory [S1]:
1.  `BKE_volume_load()` reads the file path and loads the list of grids, including their names, metadata, and transform matrices, into memory [S1].
2.  `BKE_volume_grid_load()` is called when the grid tree and voxel data are required (e.g., for rendering or modifier evaluation) [S1]. It loads the tree structure and voxel values into memory [S1].
3.  Memory sharing between original and Copy-on-Write (CoW) datablocks is handled to optimize performance during edits [S1].

**Rendering Integration:**
The `Principled Volume` shader is the default renderer [S2, unofficial]. It automatically maps specific grid names to shader inputs: `density`, `color`, and `temperature` [S2, unofficial]. If these default names are absent, the user must manually assign grid names to shader inputs in the node editor [S2, unofficial]. Workbench renderer displays only one grid at a time, whereas Cycles and Eevee composite multiple grids via the shader [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VolumeDatablock:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.grids = []
        self.metadata_loaded = False
        self.tree_loaded = False

    def load_metadata(self):
        """Equivalent to BKE_volume_load(): loads grid list, names, metadata, and transforms."""
        if self.metadata_loaded:
            return
        # Parse file header to extract grid count, names, metadata, and transform matrices [G]
        self.grids = [VolumeGrid(name, transform, metadata) for name, transform, metadata in self._parse_vdb_header()]
        self.metadata_loaded = True

    def load_grid_tree(self, grid_index: int):
        """Equivalent to BKE_volume_grid_load(): loads tree structure and voxels for a specific grid."""
        if not self.metadata_loaded:
            self.load_metadata()
        grid = self.grids[grid_index]
        if not grid.tree_loaded:
            # Traverse and instantiate tree nodes, allocating 8x8x8 voxel arrays for leaves [G]
            grid.tree = self._parse_vdb_tree(grid_index)
            grid.tree_loaded = True

class VolumeGrid:
    def __init__(self, name: str, transform: Matrix, metadata: dict):
        self.name = name
        self.transform = transform
        self.metadata = metadata
        self.tree = None
        self.tree_loaded = False

    def get_voxel(self, x: int, y: int, z: int):
        """Retrieves voxel value at index (x, y, z) using the grid transform [G]."""
        if not self.tree_loaded:
            raise RuntimeError("Tree not loaded")
        # Apply inverse transform to map world coordinates to voxel indices, then traverse tree to leaf node [G]
        return self.tree.get_value(x, y, z)
```

**Parameters and Defaults:**
*   **OpenVDB Version:** 7 [S2, unofficial]. The implementation maintains upward compatibility with older VDB files [S2, unofficial].
*   **Default Grid Names:** `density`, `color`, `temperature` [S2, unofficial].
*   **Leaf Node Size:** $8 \times 8 \times 8$ voxels [S1].

**Edge Cases and Pitfalls:**
*   **Animation Sequences:** Importing VDB animation sequences fails if frame numbers lack consistent zero-padding (e.g., `explosion_1` vs `explosion_001`) [S2, unofficial].
*   **Viewport Rendering:** FumeFX volumes may display as a chaotic group of planes in Cycles viewport, though final renders are correct [S2, unofficial].
*   **Sparse Grids:** Sparse grid rendering is not fully implemented in Cycles and Eevee, causing higher memory usage than necessary [S2, unofficial].
*   **Large Datasets:** Large volume datasets in solid display mode may cause performance issues; lower resolution loading is planned for high-resolution thresholds [S2, unofficial].
*   **Selection:** Viewport selection is restricted to center point or wireframe; bounds display is toggled on selection to avoid clutter [S2, unofficial].
*   **Format Limitations:** Loading density from image sequences or video files is not supported; external conversion to VDB is required [S2, unofficial].
*   **Mesh Conversion:** Mesh-to-volume and volume-to-mesh conversion are not supported [S2, unofficial].
*   **3D Textures:** Volume meshes cannot be used as 3D textures, as this prevents sparse volume optimizations [S2, unofficial].

## Operating characteristics
*   **Memory Usage:** Higher than optimal when sparse grid rendering is not fully utilized, as the system may load more data than necessary [S2, unofficial].
*   **Performance:** On-demand loading (`BKE_volume_load` vs `BKE_volume_grid_load`) helps manage initial load times and memory footprint for large files [S1].
*   **Scalability:** Large volume datasets in solid display mode may cause performance issues; lower resolution loading is planned for high-resolution thresholds [S2, unofficial].
*   **Strengths:** Efficient sparse storage via tree structure; compatibility with VFX standards (OpenVDB 7); support for multiple attribute grids [S1][S2, unofficial].
*   **Limitations:** Lack of sparse rendering optimization in some engines; strict filename requirements for sequences; no direct mesh conversion [S2, unofficial].
*   **When to Use:** Animation and VFX pipelines requiring smoke, fluid, or procedural volume simulation data [S2, unofficial].
*   **When Not to Use:** Scientific visualization workflows requiring direct image or video input; scenarios requiring mesh-to-volume conversion; applications requiring Python-based volume modifiers [S2, unofficial].

## Background
The OpenVDB Data Structure method was introduced in Blender 2.83, aligning with the OpenVDB 7 library to match the VFX Platform reference standard [S2, unofficial]. It was developed to support smoke simulation, procedural volume generation, and the import of OpenVDB files from external applications like Houdini and 3ds Max [S1]. The primary use case targets animation and VFX pipelines rather than scientific visualization [S2, unofficial].

## Subtopics

### VDB Volume Rendering with OpenVDB/NanoVDB
Covers rendering engine integration for VDB data [G]. It differs from file parsing by focusing on shader and viewport rendering pipelines [G]. Choose it when implementing volume shading or viewport display [G]. [Link](804-vdb-volume-rendering-with-openvdb-nanovdb.md)

### NanoVDB Linear Representation
Provides a linearized memory layout for faster GPU access [G]. It differs from the tree structure by flattening nodes for cache-friendly traversal [G]. Choose it for GPU-accelerated rendering [G]. [Link](1527-nanovdb-linear-representation.md)

### VDB 3-4-5 Tree Traversal
Optimizes traversal algorithms for the tree structure [G]. It differs from standard traversal by using compact node encoding [G]. Choose it for high-performance CPU ray marching [G]. [Link](4996-vdb-3-4-5-tree-traversal.md)

### OpenVDB File Format Parsing
Details the binary format reading and parsing logic [G]. It differs from runtime structures by focusing on disk I/O and header extraction [G]. Choose it for file importers [G]. [Link](5173-openvdb-file-format-parsing.md)

### Sparse Field Training
Techniques for training neural fields on VDB data [G]. It differs from rendering by focusing on differentiable optimization [G]. Choose it for neural rendering pipelines [G]. [Link](8750-sparse-field-training.md)

### OpenVDB Memory Optimization Strategies
Methods to reduce memory footprint during loading and rendering [G]. It differs from standard loading by applying compression and streaming [G]. Choose it for large-scale datasets [G]. [Link](10351-openvdb-memory-optimization-strategies.md)

### VDB Sparse Voxel Tree Data Structure (5-4-3 Variant)
An alternative tree configuration for specific use cases [G]. It differs from the 8x8x8 leaf structure by using different branching factors [G]. Choose it for specialized compression needs [G]. [Link](21016-vdb-sparse-voxel-tree-data-structure-5-4-3-variant.md)

## Sources
[S1] Volume - Blender Developer Documentation, https://developer.blender.org/docs/features/objects/volume/, fetched 2026-10-27
[S2] Volume Object Feedback - Feature & Design Feedback - Developer Forum, https://devtalk.blender.org/t/volume-object-feedback/12267, fetched 2026-10-27 (unofficial)
