# Sparse Trajectory Generation
Also called: Mapping-based Trajectory Selection

## Overview
Generates a sparse trajectory by selecting specific frames from a full trajectory based on a mapping file [S1, unofficial].

## How it works
**Inputs:**
- `f_trajectory`: List of camera pose objects representing the full trajectory.
- `mapping`: List of entries defining frame selection. Each entry `m` contains an index field at `m[1]` [S1, unofficial].

**Outputs:**
- `sparse_traj`: List of camera pose objects corresponding to the selected frames.

**Data Structures:**
- `mapping`: Iterable list where each entry `m` stores a 1-based frame index at `m[1]` [S1, unofficial].
- `f_trajectory`: 0-indexed list of camera poses.

**Steps:**
1. Initialize an empty list `sparse_traj`.
2. Iterate through each entry `m` in `mapping` [S1, unofficial].
3. Convert `m[1]` to an integer and subtract 1 to obtain the 0-based index [S1, unofficial].
4. Append `f_trajectory[index]` to `sparse_traj` [S1, unofficial].
5. Return `sparse_traj`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_sparse_trajectory(f_trajectory, mapping):
    sparse_traj = []
    for m in mapping:
        index = int(m[1]) - 1
        # [G] Bounds check to prevent out-of-bounds access if mapping contains invalid indices
        if 0 <= index < len(f_trajectory):
            sparse_traj.append(f_trajectory[index])
    return sparse_traj
```

**Edge Cases and Pitfalls:**
- Indexing convention: The mapping file uses 1-based indexing (`m[1]`), while the trajectory list uses 0-based indexing [S1, unofficial].
- Out-of-bounds indices: If `m[1]` exceeds the trajectory length, the implementation must handle invalid indices gracefully [G].

## Subtopics

### [Trajectory Alignment (RANSAC)](7876-trajectory-alignment-ransac.md)
Aligns a sparse camera trajectory to a ground truth trajectory using RANSAC-based point cloud registration. It differs from standard global alignment by handling sparse, potentially noisy inputs through iterative sampling, and optionally sparsifies the input trajectory if a mapping file is provided and the trajectory length exceeds 1600 frames.

### [Extrapolated View Partitioning Procedure](16038-extrapolated-view-partitioning-procedure.md)
Creates testing views for volume rendering by partitioning a full camera trajectory into training and testing sets. It deliberately designs spatial partitions to create absolute extrapolation scenarios (e.g., translating or rotating the camera) or relative extrapolation scenarios (by sparsifying training views). Unlike sibling methods that align existing trajectories, this procedure focuses on constructing these partitions to guarantee ground truth images exist for the testing poses.

## Operating characteristics
Not given in the sources.

## Background
Originated in the 2D Gaussian Splatting repository [S1, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
