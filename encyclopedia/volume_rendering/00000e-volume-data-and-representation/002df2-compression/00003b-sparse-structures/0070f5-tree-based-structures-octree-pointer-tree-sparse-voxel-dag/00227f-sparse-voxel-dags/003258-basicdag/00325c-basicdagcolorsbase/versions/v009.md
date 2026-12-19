# BasicDAGColorsBase

Also called: BaseDAGColors

## Overview
BasicDAGColorsBase is a data structure for managing color information within a Sparse Voxel DAG, specifically designed to decouple the storage of leaf counts from the main geometry array. It solves the problem of efficiently tracking the number of leaves in upper-level nodes without embedding this metadata directly into the primary geometry data structure, thereby allowing for more flexible memory management and traversal logic. It differs from its siblings by serving as the foundational base class that defines the layout for enclosed leaf counts, whereas [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md) handles uncompressed color data and [Mixture Graph](11065-mixture-graph.md) introduces a different graph-based approach for color mixing.

## Shared principles
The core mechanism of BasicDAGColorsBase relies on the separation of leaf count storage from the main geometry array. This is achieved through the use of an `enclosedLeaves` array, which stores the number of leaves for upper-level nodes in the DAG hierarchy. This design allows the geometry array to focus solely on spatial and color data, while the leaf count metadata is managed separately.

The layout consists of two primary components:
1.  `topLevels`: A `uint32` value that stores the number of top levels in the DAG hierarchy. This defines the depth of the structure relevant to the color data management.
2.  `enclosedLeaves`: A `StaticArray<EnclosedLeavesType>` that stores the leaf counts for upper-level nodes. The type `EnclosedLeavesType` is not explicitly defined in the sources, but it is implied to be an integer type capable of storing the count of leaves enclosed by each node.

This structure is essential for algorithms that need to traverse the DAG and determine the scope of color computations, as the leaf count dictates how many leaves are associated with a given node. By decoupling this information, the structure supports adaptive quality control and error computation, as seen in its child [BasicDAGColorErrors](6743-basicdagcolorerrors.md), which uses the leaf count to determine the range of error calculations.

## Subtopics

### [BasicDAGColorErrors](6743-basicdagcolorerrors.md)
Computes a binary error flag by comparing compressed and uncompressed color representations for adaptive quality control. It returns a strict binary indicator (1.0 or 0.0) based on a fixed threshold, avoiding the storage of continuous floating-point error values per leaf. Choose this when binary error flags are sufficient for quality control and storage efficiency is prioritized over detailed error metrics.

## Background
BasicDAGColorsBase originates from the HashDAG implementation by Phyronnaz [S1, unofficial]. It is part of a family of data structures designed to optimize the storage and traversal of sparse voxel data in volume rendering applications. The structure is used in contexts where efficient management of leaf counts and color data is critical, such as in real-time rendering or large-scale volume visualization.

## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
