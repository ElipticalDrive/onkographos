# Voxel Attribute Decoupling

Also called: DAG-based attribute decoupling

## Overview
Voxel attribute decoupling separates voxel attributes (such as color, normals, or reflectance) from the geometric topology of a Sparse Voxel Octree (SVO) to enable independent compression of geometry and data [S1]. Unlike standard SVOs where attributes are stored per-node, this method stores attributes in a dense array and encodes child pointers as offsets relative to the parent, allowing identical subtrees to be merged into a Sparse Voxel Directed Acyclic Graph (DAG) while maintaining efficient attribute retrieval [S1].

## How it works
**Inputs:** An initial SVO with voxel attributes (e.g., 24-bit colors) and geometric topology [S1].
**Outputs:** A DAG structure with offset-encoded pointers and a dense attribute array [S1].

**Data Structures:**
1. **DAG Node:** Contains child pointers. Each pointer stores an offset value instead of a direct index or address [S1].
2. **Attribute Array:** A dense 1D array storing voxel attributes in depth-first order [S1].

**Steps:**
1. **Index Assignment:** Assign a unique index to every node in the initial SVO using a depth-first traversal order [S1]. Let $I(u)$ be the index of node $u$.
2. **Offset Calculation:** For every child pointer from parent $p$ to child $c$, calculate the offset $O$ as:
   $$ O = I(c) - I(p) $$
   Summing offsets along a path from the root to a node reconstructs the node's original index [S1].
3. **Pointer Storage:** Store the calculated offset $O$ with each child pointer in the DAG structure [S1].
4. **Attribute Extraction:** Extract all node attributes from the SVO in the same depth-first order and store them sequentially in a dense attribute array $A$ [S1].
5. **Attribute Retrieval:** During traversal, reconstruct the current node's index $I_{curr}$ by summing the offsets from the root [S1]. Retrieve the attribute from the dense array at index $I_{curr}$:
   $$ \text{Attribute} = A[I_{curr}] $$

**Parameters:**
* **Offset Encoding:** The sources note that these offsets can be compressed efficiently using entropy-based encoding to amortize storage overhead [S1]. Specific bit-widths for the offset field are not given in the primary source [S1].

**Edge Cases and Pitfalls:**
* **Overhead:** The mapping introduces storage overhead in the form of an additional offset value for every child pointer [S1].
* **Traversal Cost:** Reconstructing indices requires summing offsets along the path, adding computational cost during traversal [S1].

## Subtopics

### [Decoupled SVO Compression](1872-decoupled-svo-compression.md)
Decoupled SVO Compression separates geometric topology from voxel attributes (color, normals, reflectance) to solve high memory usage in colored voxel scenes. It outperforms standard SVOs and naive colored DAGs by applying independent compression to geometry and attributes. It is chosen when attribute compression is desired but direct storage in the SVO would prevent significant compression of the attributes themselves.

### Attribute Decoupling via Leaf Counter
A variant that decouples attributes from the DAG geometry using a leaf counter to map voxel indices to attribute data without altering DAG node uniqueness [S2, unofficial].
* **Definition:** Uses a counter to track the number of leaf nodes in subtrees to determine attribute indices [S2, unofficial].
* **Layout:** The DAG node structure is stored in a 32-bit array consisting of an 8-bit child mask and 24-bit padding [S2, unofficial]. The 24-bit padding is repurposed as the leaf counter [S2, unofficial].
* **Parameters:** The leaf counter size is 24 bits, sufficient for DAG resolutions up to $1024^3$ [S2, unofficial]. For larger resolutions, an offset for upper levels is stored in a separate 32-bit counter array [S2, unofficial].
* **Pitfalls:** Per-node counters require reading preceding child counters for each node, resulting in extra memory reads compared to per-pointer counters [S2, unofficial].
* **Comparison:** Per-node counters have negligible memory overhead (<0.1%) compared to per-pointer counters, which result in a 1.5x–1.8x larger DAG [S2, unofficial]. However, per-pointer counter lookups are 1.2x–1.9x faster than per-node counter lookups [S2, unofficial].

## Operating characteristics
* **Memory:** Introduces overhead for offset storage per pointer [S1]. However, it enables DAG merging, which reduces geometric redundancy [S1]. The leaf counter variant adds <0.1% overhead for per-node counters, while per-pointer counters increase DAG size by 1.5x–1.8x [S2, unofficial].
* **Performance:** Per-pointer counter lookups are 1.2x–1.9x faster than per-node counter lookups [S2, unofficial].
* **Strengths:** Allows identical subtrees to be merged into a DAG because depth-first indexing automatically leads to identical offsets in geometrically identical subtrees [S1]. Enables efficient entropy-based compression of offsets [S1].
* **Limitations:** Adds overhead for offset storage and traversal reconstruction cost [S1].

## Background
The technique was proposed in the context of geometry and attribute compression for voxel scenes [S1]. It builds on the concept of space-filling curves (Morton order) introduced by Giuseppe Peano in 1890, which allows mapping between 1D arrays and N-dimensional grids [S2, unofficial]. The specific decoupling method was introduced to address the limitations of storing attributes directly in SVO nodes, which hinders compression [S2, unofficial].

## Sources
[S1] Geometry and Attribute Compression for Voxel Scenes, https://timothykol.com/pub/compression.pdf, fetched 2026-10-27
[S2] On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
