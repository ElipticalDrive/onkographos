# Sparse Voxel DAGs

Also called: Deferred Sparse Voxel DAG, Disk-based Voxel Storage, Sparse Voxel Directed Acyclic Graph

## Overview
Sparse Voxel DAGs generalize the Sparse Voxel Octree (SVO) structure into a Directed Acyclic Graph to improve memory efficiency [S1, unofficial]. Unlike standard trees that store redundant copies of identical non-empty regions, DAGs allow multiple parent nodes to reference the same child node instance, reducing memory footprint [G]. This structure is chosen when memory bandwidth or capacity is the primary bottleneck, particularly for large-scale scenes with repetitive geometry [G].

## Shared principles
The Sparse Voxel DAG family shares the following mechanism:

1.  **Directed Acyclic Graph Structure:** The hierarchical subdivision is generalized from a tree to a DAG, allowing nodes to be shared among multiple parents [S1, unofficial].
2.  **Node Identity:** Nodes are identified by their memory address in pointer-based variants, or by variable-length binary labels and callers in pointerless variants [G]. Details on label-based identity are covered in [Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG)](949-pointerless-sparse-voxel-directed-acyclic-graph-psvdag.md).
3.  **Hierarchical Traversal:** Rendering traverses the graph from the root, following pointers or labels to shared nodes [G]. Traversal logic is similar to SVOs but must handle shared references correctly [G].
4.  **Variable Depth and Sparsity:** Inherits the variable depth and sparsity encoding of the parent family [G]. Empty regions are skipped, and active regions are subdivided [G].

## Subtopics

### [Bottom-up SVO to DAG Reduction](898-bottom-up-svo-to-dag-reduction.md)
Reduces an SVO to a minimal DAG by sorting and compacting nodes level-by-level from leaves to root. It guarantees finding the minimal DAG within $L$ iterations and supports streaming for large scenes. Choose this when you need a provably minimal DAG from an existing SVO and can afford a sorting-based construction phase.

### [Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG)](949-pointerless-sparse-voxel-directed-acyclic-graph-psvdag.md)
Replaces explicit pointers with variable-length binary labels and callers to achieve compact storage. It optimizes for archiving and streaming by eliminating pointer overhead, at the cost of label reconstruction during traversal. Choose this when memory bandwidth for pointer dereferencing is critical or when storing the structure on disk.

### [Sparse Voxel DAG Ray Traversal](1147-sparse-voxel-dag-ray-traversal.md)
A GPU-based traversal method for SVDAGs that computes visibility and primary intersections. It simplifies traversal by not maintaining ray distance for visibility-only queries and using beam optimizations for shadows. Choose this for efficient ray tracing on SVDAGs, especially for shadow and AO queries.

### [Isomorphic Node Recycling (DAOG)](3422-isomorphic-node-recycling-daog.md)
Converts an SVO to a Directed Acyclic Octal Graph (DAOG) by reusing isomorphic nodes via a hash table. It eliminates redundant memory allocations for identical substructures. Choose this for dynamic construction where hash-based lookup is feasible.

### [BasicDAG](6740-basicdag.md)
Stores node indices in a flat array with precomputed offsets for fast traversal and leaf extraction. It avoids dynamic pointer indirection and hash lookups. Choose this for static, cache-friendly traversal where memory layout is predictable.

### Aokana
A streaming/LOD variant that splits the world into shallow DAGs of $256^3$ voxels with distance-based streaming [S3]. It renders a 64K scene of 10 billion voxels in ~6 ms on an RTX 3060 Ti, with only 2–17% of data resident (424 MB VRAM vs 23 GB on disk) [S3]. Color dominates storage (21 GB vs 2.2 GB geometry) [S3]. Game attributes cannot use complex lossy compression [S3].

## Background
The concept of generalizing the Sparse Voxel Octree to a Directed Acyclic Graph was introduced by Kämpe, Sintorn, and Assarsson (2013) to improve memory efficiency [S1, unofficial]. The resolution is defined by minimum point spacing (e.g., 1/128 of bounding cube size) rather than fixed voxel count [S1, unofficial]. Rendering performs deep search for near volumes and shallow search for distant ones, implementing LOD [S1, unofficial]. The term "Deferred Sparse Voxel DAG" appears in contexts where it is used for far levels or disk storage when memory requirements are high [S2, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] Choose voxel data structure & LOD scheme #9, https://github.com/theHimanshuShekhar/bhayanakvoxel/issues/9, fetched 2026-10-28 (unofficial)
[S3] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
