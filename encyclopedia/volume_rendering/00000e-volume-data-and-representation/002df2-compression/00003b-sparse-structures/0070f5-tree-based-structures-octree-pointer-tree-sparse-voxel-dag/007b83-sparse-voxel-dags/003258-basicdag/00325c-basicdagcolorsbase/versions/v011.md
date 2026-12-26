# BasicDAGColorsBase

Also called: BaseDAGColors

## Overview
BasicDAGColorsBase is a base class for DAG color data that decouples leaf count storage from the main geometry array using an enclosed leaves array [S1, unofficial]. It provides the foundational layout for enclosed leaf counts, distinguishing itself from [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md), which handles uncompressed color data, and [Mixture Graph](11065-mixture-graph.md), which introduces a different graph-based approach for color mixing [G].

## Shared principles
The core mechanism relies on separating leaf count storage from the main geometry array [S1, unofficial]. The layout consists of two components:
1. `topLevels`: A `uint32` storing the number of top levels in the DAG hierarchy [S1, unofficial].
2. `enclosedLeaves`: A `StaticArray<EnclosedLeavesType>` storing leaf counts for upper-level nodes [S1, unofficial].
The exact definition of `EnclosedLeavesType` is Not given in the sources [S1, unofficial]. This structure dictates the scope of operations such as color error computation in child classes [S1, unofficial].

## Subtopics

### [BasicDAGColorErrors](6743-basicdagcolorerrors.md)
Computes a binary error flag by comparing compressed and uncompressed color representations for adaptive quality control. It returns a strict binary indicator (1.0 or 0.0) based on a fixed threshold, avoiding the storage of continuous floating-point error values per leaf. Choose this when binary error flags are sufficient for quality control and storage efficiency is prioritized over detailed error metrics.

## Background
The structure originates from the HashDAG implementation [S1, unofficial]. It is part of a family of data structures designed to optimize the storage and traversal of sparse voxel data in volume rendering applications [G].

## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
