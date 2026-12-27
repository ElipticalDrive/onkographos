# BasicDAGUncompressedColors
## Overview
BasicDAGUncompressedColors is a data storage strategy for Sparse Voxel DAGs that stores uncompressed color data for DAG leaves in a flat array, indexed by leaf count [S1, unofficial]. It decouples color storage from the geometry graph by using the ordinal position of leaves to map directly to color values [S1, unofficial].
## Shared principles
The core mechanism relies on a flat array of color values where each entry corresponds to a specific leaf node in the DAG, identified by its ordinal position (leaf count) among all leaves [S1, unofficial].

**Data Structure:** The color data is organized within a `ColorLeaf` structure [S1, unofficial]. This structure contains a `StaticArray<uint32>` named `colors`, where each element stores a single color value [S1, unofficial].

**Indexing Mechanism:** Colors are retrieved using a function `get_color(leaveCount)` [S1, unofficial]. This function returns an `UncompressedColor` struct that wraps the color value located at the index `leaveCount` within the `colors` array: `{ colors[leaveCount] }` [S1, unofficial]. The index `leaveCount` represents the ordinal count of the leaf, ensuring a deterministic mapping between a leaf's position in the traversal order and its color data [S1, unofficial].

**Layout:** The layout consists of the `ColorLeaf` struct containing the `StaticArray<uint32> colors` [S1, unofficial].
## Subtopics

### [HashDAG Color Lookup](6746-hashdag-color-lookup.md)
A GPU kernel that retrieves pixel colors by traversing the geometry DAG path and using the ordinal count of leaves to index into a flat color array. It builds on BasicDAGUncompressedColors by separating color storage from geometry nodes, allowing efficient color retrieval during ray traversal without storing colors directly in the geometry nodes.

## Background
The concept of storing uncompressed color data in a flat array indexed by leaf count is described in the context of HashDAG implementations [S1, unofficial].
## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
