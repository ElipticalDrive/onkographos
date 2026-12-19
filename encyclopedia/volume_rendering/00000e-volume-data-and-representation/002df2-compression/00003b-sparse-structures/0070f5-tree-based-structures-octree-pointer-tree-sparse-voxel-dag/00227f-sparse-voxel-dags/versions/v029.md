# Sparse Voxel DAGs

Also called: Deferred Sparse Voxel DAG, Disk-based Voxel Storage, Sparse Voxel Directed Acyclic Graph

## Overview
Sparse Voxel DAGs generalize the Sparse Voxel Octree (SVO) structure into a directed acyclic graph to improve memory efficiency by eliminating structural redundancy [S1, unofficial]. When measured memory requirements are high, the structure can be used as a deferred or disk-based storage solution for far levels [S2, unofficial].

## Shared principles
All children in this family share the following core mechanisms:
1. **Hierarchical Subdivision:** The 3D domain is recursively divided into sub-volumes (typically octants for octrees, or other branching factors like 64 for Tree64) [G]. Each internal node represents a bounding box, and its children represent the sub-regions [G].
2. **Sparsity via Null Nodes:** Empty or homogeneous regions are represented by null pointers or absence of child nodes, rather than storing zero-value data [G].
3. **Adaptive Resolution:** The depth of the tree is determined by the local detail of the data [G]. Fine details are stored in deep leaves, while large empty areas are represented by shallow internal nodes [G].
4. **Coordinate Mapping:** Spatial positions are mapped to tree paths using coordinate encoding (e.g., Morton/Z-order codes) or relative offsets, enabling traversal from root to leaf based on input ray or query coordinates [G].

## Subtopics

### [Bottom-up SVO to DAG Reduction](898-bottom-up-svo-to-dag-reduction.md)
Reduces an SVO to a minimal DAG by iteratively sorting and merging identical nodes from leaves to root. It guarantees a minimal DAG within $L$ iterations, where $L$ is the maximum depth, and supports streaming for large scenes.

### [Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG)](949-pointerless-sparse-voxel-directed-acyclic-graph-psvdag.md)
Eliminates explicit pointers by using a compact, variable-length binary encoding of child references via Labels and Callers. It achieves high compression (up to 5.33-fold) but requires depth-first traversal to process Labels before Callers.

### [Sparse Voxel DAG Ray Traversal](1147-sparse-voxel-dag-ray-traversal.md)
A GPU-based traversal method that leverages node sharing to reduce memory footprint while maintaining SVO-like speeds. It simplifies the loop by omitting contour intersection tests and uses beam optimizations for primary rays and soft shadows.

### [Isomorphic Node Recycling (DAOG)](3422-isomorphic-node-recycling-daog.md)
Converts a sparse octree into a Directed Acyclic Octal Graph by reusing structurally identical nodes via hash-based structural comparison. It differs from standard octrees by merging identical subtrees into single instances.

### [BasicDAG](6740-basicdag.md)
A static, index-based flat array layout for direct node access and fast traversal. It distinguishes itself by storing node indices in a flat array, enabling efficient leaf extraction and child index computation via precomputed offsets.

### Aokana
A streaming and Level of Detail (LOD) variant of the Sparse Voxel DAG [S3]. It splits the world into many shallow DAGs of $256^3$ voxels each, with octree-style LOD levels where LOD $n$ consists of 8 children merged at the same $256^3$ resolution, combined with distance-based streaming [S3]. On an RTX 3060 Ti, it renders a 64K scene of about 10 billion voxels in about 6 ms [S3]. Only about 2–17% of the data is resident in VRAM (424 MB against 23 GB on disk for the San Miguel scene at 64K) [S3]. In Aokana's storage numbers, color dominates (21 GB of color against 2.2 GB of geometry) [S3]. A key pitfall is that game attributes cannot utilize complex lossy compression [S3].

## Background
The Sparse Voxel DAG was introduced as a generalization of the Sparse Voxel Octree (SVO) to improve memory efficiency by eliminating structural redundancy [S1, unofficial]. The concept was notably implemented by Kämpe, Sintorn, and Assarsson (2013) [S1, unofficial]. In their implementation, resolution is defined by the minimum spacing between points, set to 1/128 of the bounding cube size [S1, unofficial]. For example, in a 128m bounding cube, the root stores subsampling with at least 1m distance between points, and children represent 64m cubes allowing 0.5m spacing [S1, unofficial]. This structure enables Level of Detail (LOD) during rendering, where deep searches are performed for volumes close to the camera, while distant parts are searched in the shallow part of the tree [S1, unofficial]. The DAG variant is also discussed in the context of deferred rendering and disk-based storage for far levels when memory requirements are high [S2, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] Choose voxel data structure & LOD scheme #9, https://github.com/theHimanshuShekhar/bhayanakvoxel/issues/9, fetched 2026-10-28 (unofficial)
[S3] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
