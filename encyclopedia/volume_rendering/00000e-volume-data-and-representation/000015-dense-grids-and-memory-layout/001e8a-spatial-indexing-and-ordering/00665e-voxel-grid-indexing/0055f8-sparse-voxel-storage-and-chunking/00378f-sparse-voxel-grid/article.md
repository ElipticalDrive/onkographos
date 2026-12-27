# Sparse Voxel Grid
## Overview
A sparse voxel grid is a volume data representation that stores only non-zero elements as a list of coordinates and corresponding data [S1, unofficial]. It solves the problem of excessive memory consumption in high-resolution dense grids by harnessing the sparsity of 3D space [S1, unofficial]. Querying this representation requires either linear iteration over the list or the use of accelerated data structures such as trees or hash tables [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of active voxel coordinates $(x, y, z)$ and their associated attribute data (e.g., density, color, material index) [S1, unofficial].
- Output: A data structure containing the coordinate-value pairs, capable of supporting point queries [G].

**Data Structures:**
The core structure is a list of active voxels [S1, unofficial]. Each entry contains:
1. **Coordinates:** Integer tuple $(x, y, z)$ representing the voxel's position in the global grid [G].
2. **Data:** The attribute value(s) associated with that voxel [G].

**Steps:**
1. Store each active voxel as a coordinate-data pair in a flat list [S1, unofficial].
2. To retrieve a value, search the list for a matching coordinate tuple [S1, unofficial].
3. For acceleration, build an auxiliary data structure (e.g., a hash table or tree) that maps coordinates directly to data values [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Querying requires searching the list of coordinates, which can be done by iterating all elements or using accelerated data structures like trees or hash tables [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SparseVoxelGrid:
    def __init__(self):
        # List of tuples: (x, y, z, data)
        self.active_voxels = []
        # Optional: Hash map for O(1) lookup: key=(x,y,z), value=data
        self.hash_map = {}

    def add_voxel(self, x, y, z, data):
        # Add to the list
        self.active_voxels.append((x, y, z, data))
        # Update hash map if used
        self.hash_map[(x, y, z)] = data

    def query(self, x, y, z):
        # Method 1: Hash map lookup (if available)
        if self.hash_map:
            return self.hash_map.get((x, y, z), None)
        
        # Method 2: Linear search (fallback or if no hash map)
        for voxel in self.active_voxels:
            if voxel[0] == x and voxel[1] == y and voxel[2] == z:
                return voxel[3]
        return None
```

## Subtopics

### [Point Implicit Contouring (PIC)](16663-point-implicit-contouring-pic.md)
Point Implicit Contouring (PIC) is a sparse voxel storage format that represents a 3D object as a dense voxel grid of material indices or signs, combined with a sparse set of points lying on the object's surface within boundary cells. Unlike formats that store explicit topology or continuous surface definitions, PIC derives mesh connectivity implicitly from the voxel data (signs or material indices at cell corners) using dual triangulation methods. It is distinguished from its sibling [Ray-Rep](8022-ray-representation.md) by supporting surface smoothing and eliminating the need for post-editing regularization, though it trades off some CSG speed for this flexibility.

### [Voxel Association](19071-voxel-association.md)
Voxel Association is a mechanism for applying spatial regularizers (e.g., Eikonal, smoothness, Laplacian) to multi-resolution sparse voxel structures by reasoning on a single conceptual finest lattice. It solves the problem of spatial coupling in sparse voxel grids, which possess hard boundaries and lack the built-in spatial continuity of implicit neural fields or Gaussian primitives. Unlike hashmap-based approaches that assume a uniform grid, Voxel Association maintains a conceptual finest grid to enable consistent neighborhood queries across different Levels of Detail (LoD) while storing only occupied cells.

### Sparse Volume Data Storage
A storage strategy that keeps sampled volume data in separate cells and discards Signed Distance Fields (SDFs) after Hermite data construction to allow parallel modifications and extractions [S2]. It is distinguished by its use of typed arrays to simulate hash maps for edge data, enabling efficient multithreaded operations in environments like JavaScript Web Workers [S2].
- **Layout:** Material indices are stored in a one-dimensional typed array of 8-bit unsigned integers (`uint8`) [S2]. Edge data (edges, Zero Crossings, normals) is stored in typed arrays simulating a hash map, split into three groups, each further split into three arrays for X, Y, Z axes [S2].
- **Indexing:** Flattened index for grid point $(x, y, z)$ with resolution $n$: $index = z \times (n+1)^2 + y \times (n+1) + x$ [S2]. Ending point index $b$ for starting point index $a$: X-axis: $b = a+1$; Y-axis: $b = a+(n+1)$; Z-axis: $b = a+(n+1)^2$ [S2].
- **Parameters:** Grid resolution $n$ is an integer from 1 to 256 [S2].
- **Data Order:** Edges are stored as starting grid point indices in ascending order [S2]. Zero Crossing values and Normal vectors (x, y, z floating point triples) correspond to the order of the edges [S2].

### Weight-sharing Voxel Representation
A voxel representation where weights are shared across different spatial scales to reduce memory usage and enhance performance [S3]. It reduces model size compared to maintaining independent voxels for each scale [S3]. In experiments, $L=2$ (three total scales) was used to balance quality and training time [S3].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Querying requires iterating over all elements or using accelerated data structures like trees or hash tables [S1, unofficial].
- **Memory Complexity:** Not given in the sources. The format stores only non-zero elements, reducing memory usage compared to dense grids [S1, unofficial].
- **Strengths:** Increases resolution by harnessing 3D space sparsity [S1, unofficial].
- **Limitations:** Querying requires searching the list, which can be slow without acceleration [S1, unofficial].
- **When to Use:** When increasing voxel grid resolution by harnessing 3D space sparsity [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
The concept is rooted in increasing voxel grid resolution by harnessing the sparsity of 3D space [S1, unofficial]. In the context of Neural Radiance Fields (NeRF), Neural Sparse Voxel Fields proposed learning sparse voxel grids progressively using octree refinement [S1, unofficial]. The fundamental definition describes it as a list of coordinates and corresponding data [S1, unofficial].

## Sources
[S1] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S2] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S3] FrugalNeRF: Fast Convergence for Extreme Few-shot Novel View Synthesis without Learned Priors, https://doi.org/10.1109/cvpr52734.2025.01049, fetched 2026-10-29
