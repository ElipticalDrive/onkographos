# Unstructured 3D Clustering

Also called: Hybrids, Point cloud data

## Overview
Unstructured 3D clustering is a conceptual technique that stores volume data as point clouds or arbitrarily placed voxel-sets to reduce processing cost and memory requirements [S1, S2, unofficial]. It differs from regular grid-based methods by allowing non-uniform data distribution and can be combined with techniques like RLE or KD-trees into a hybrid solution [S2, unofficial].

## How it works
**Inputs and outputs:**
- Input: Raw point cloud data or a collection of voxel-sets representing the volume [S2, unofficial].
- Output: A clustered spatial structure optimized for rendering and culling [G].

**Data structures:**
The exact memory layout is not specified in the sources [G]. The approach implies a flexible, non-grid structure that caches spatial information, such as average values per node, to support view-dependent sampling [G].

**Steps:**
1. Represent the volume as a point cloud or define arbitrary voxel-sets [S2, unofficial].
2. Group or cluster the points spatially into a hierarchical structure where each node caches aggregate data (e.g., averages) [G].
3. Use the cached data to enable frustum culling and view-dependent sampling during rendering [G].
4. Traverse the clustered structure, optionally merging characteristics of other methods like KD-trees for optimization [S2, unofficial].

**Parameters:**
- Clustering criteria: Not specified [G].
- Hybrid components: Not specified [G].

**Edge cases and pitfalls:**
- Point cloud data is experimental technology in the games industry and is almost certainly not suitable for production purposes [S1, S2, unofficial].

## Operating characteristics
- **Strengths and limitations:** Reduces processing cost and memory requirements on CPU and GPU sides [S2, unofficial]. The method is experimental and lacks production readiness [S1, S2, unofficial].
- **When to use it and when not:** Suitable for experimental research or non-production prototypes where memory reduction is prioritized over stability; not recommended for production pipelines [S1, S2, unofficial].

## Background
The method is discussed in the context of voxel terrain rendering as a hybrid approach that combines point cloud data with other spatial partitioning techniques [S1, S2, unofficial]. It is described as a relatively new concept within the games industry [S2, unofficial].

## Sources
[S1] Rendering different materials in a voxel terrain, https://gamedev.stackexchange.com/questions/45022/rendering-different-materials-in-a-voxel-terrain, fetched 2026-10-26 (unofficial)
[S2] Rendering different materials in a voxel terrain, https://gamedev.stackexchange.com/questions/45022, fetched 2026-10-28 (unofficial)
