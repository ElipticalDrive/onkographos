# Resolution-selection criteria
Also called: Adaptive resolution criteria

## Overview
Resolution-selection criteria define the logic for determining when and where to refine or coarsen a sparse voxel grid during optimization or reconstruction [S1, unofficial]. They adapt the grid resolution to local data characteristics, typically derived from an observation model rather than geometry alone, rather than using a fixed uniform grid [S1, unofficial]. What sets this family apart from sibling methods is the separation of the *decision* (the criterion) from the *mechanism* (the topology update operator); the criterion acts as a predicate evaluated over the active set, which serves as the input mask for a bulk-synchronous refinement or coarsening epoch [S1, unofficial].

## Shared principles
The core mechanism shared by all resolution-selection criteria is the evaluation of a scalar predicate per grid block to determine its topological state [S1, unofficial]. The workflow consists of three steps: (1) **Evaluation**: a criterion function $C(b)$ is computed for each active block $b$, typically relying on an observation model rather than geometry alone [S1, unofficial]; (2) **Masking**: the results of $C(b)$ form a binary mask over the active set of voxels [S1, unofficial]; (3) **Bulk Rewrite**: this mask is passed to a topology evolution operator (such as those described in [Adaptive Voxel Size](2631-adaptive-voxel-size.md)), which enacts the refinement or coarsening as a single bulk operation on the GPU [S1, unofficial]. The design principle is to keep the decision logic separable from the implementation mechanism [S1, unofficial]. The same topological primitives can serve sensor-driven, variance-driven, or geometric criteria without modification [S1, unofficial]. The criteria are evaluated per block and applied incrementally as observations arrive during fusion [S1, unofficial].

## Subtopics

### Sensor-Driven Resolution
Selects integration scale or voxel size based on the effective sensor resolution at the observed depth, ensuring the grid resolution does not exceed the information content provided by the input sensors. See [Sensor-Driven Resolution](2632-sensor-driven-resolution.md).

### Variance-Driven Resolution
Adapts voxel size based on the local variance of observations (e.g., SDF values) in flat multi-resolution hash structures, where high variance indicates detail requiring refinement and low variance allows for coarsening. See [Variance-Driven Resolution](2633-variance-driven-resolution.md).

## Background
The concept of resolution-selection criteria emerged as a complementary line of work to dynamic topology evolution in sparse voxel grids [S1, unofficial]. Early implementations focused on deriving criteria from observation models rather than pure geometry [S1, unofficial]. Vespa et al. [2019] introduced sensor-driven selection within octrees, linking integration scale to effective sensor resolution at observed depth [S1, unofficial]. More recently, De Rebotti et al. [2025] applied variance-driven adaptation to flat multi-resolution hash structures [S1, unofficial]. These methods demonstrated that evaluating criteria per block and applying them incrementally allows for efficient GPU-based bulk topology rewrites, a pattern formalized in recent dynamic GPU sparse grid frameworks [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
