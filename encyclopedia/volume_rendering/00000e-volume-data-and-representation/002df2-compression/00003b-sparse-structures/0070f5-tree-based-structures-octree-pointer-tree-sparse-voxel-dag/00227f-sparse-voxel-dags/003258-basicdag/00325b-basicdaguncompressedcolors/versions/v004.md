# BasicDAGUncompressedColors

## Overview
BasicDAGUncompressedColors is a data storage strategy for Sparse Voxel DAGs that decouples color data from geometry nodes by storing uncompressed color values in a flat array indexed by the ordinal count of leaves [S1, unofficial]. It solves the problem of efficient color retrieval during ray traversal by allowing a separate color lookup structure (such as a Color DAG) to map leaf indices to their corresponding color values without embedding them in the geometry graph [S1, unofficial]. This separation enables optimized memory access patterns for color data while maintaining the compactness of the geometry DAG.
## Shared principles
The core mechanism relies on a flat array of color values where each entry corresponds to a specific leaf node in the DAG, identified by its ordinal position (leaf count) among all leaves.

**Data Structure:**
The color data is organized within a `ColorLeaf` structure. This structure contains a `StaticArray<uint32>` named `colors` [S1, unofficial]. Each element in this array stores a single color value [S1, unofficial].

**Indexing Mechanism:**
Colors are retrieved using a function `get_color(leaveCount)` [S1, unofficial]. This function returns an `UncompressedColor` struct that wraps the color value located at the index `leaveCount` within the `colors` array [S1, unofficial]. The index `leaveCount` represents the ordinal count of the leaf, ensuring a deterministic mapping between a leaf's position in the traversal order and its color data [S1, unofficial].

**Layout:**
The layout consists of the `ColorLeaf` struct containing the `StaticArray<uint32> colors` [S1, unofficial]. This structure serves as the container for the uncompressed color data associated with the leaves of the DAG [S1, unofficial].
## Subtopics

### [HashDAG Color Lookup](6746-hashdag-color-lookup.md)
A GPU kernel that retrieves pixel colors by traversing the geometry DAG path and using the ordinal count of leaves to index into a flat color array. It builds on BasicDAGUncompressedColors by separating color storage from geometry nodes, allowing efficient color retrieval during ray traversal without storing colors directly in the geometry nodes.

## Background
The concept of storing uncompressed color data in a flat array indexed by leaf count is described in the context of HashDAG implementations [S1, unofficial]. The specific implementation details, including the `ColorLeaf` structure and the `get_color` retrieval mechanism, are derived from the Phyronnaz/HashDAG repository [S1, unofficial]. This approach facilitates efficient color lookup in volume rendering pipelines that utilize Sparse Voxel DAGs for geometry representation.
## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
