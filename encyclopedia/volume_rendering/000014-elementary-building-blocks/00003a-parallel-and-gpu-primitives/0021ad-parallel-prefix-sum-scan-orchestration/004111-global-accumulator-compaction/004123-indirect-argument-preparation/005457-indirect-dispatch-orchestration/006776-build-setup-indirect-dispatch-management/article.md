# Build Setup & Indirect Dispatch Management

Also called: Build Setup Compute, Indirect Dispatch Setup

## Overview
This method configures indirect dispatch and draw parameters after parallel volume building by clamping atomic counters to their allocated limits [S1, unofficial]. It acts as a single-thread compute shader that bridges parallel work generation and sequential GPU submission by enforcing boundary constraints [S1, unofficial]. It differs from [Indirect Dispatch Orchestration](15194-indirect-dispatch-orchestration.md) by focusing specifically on the data preparation and boundary clamping logic rather than the broader scheduling strategy [G].

## How it works
**Inputs and Outputs:**
*   **Input:** `push.setup` (enum controlling operation type), `build.maxRenderClusters` (limit), `BLAS_INSERT_CLUSTERS_WORKGROUP` (constant) [S1, unofficial].
*   **Input/Output:** `SceneBuilding buildRW` (coherent SSBO), `Readback` (SSBO) [S1, unofficial].
*   **Output:** Configured indirect parameters in `buildRW` and readback values in `Readback` [S1, unofficial].

**Data Structures:**
1.  `SceneBuilding buildRW` (Coherent SSBO): `traversalTaskCounter` (`uint`), `traversalInfoWriteCounter` (`uint`), `traversalGroupCounter` (`uint`), `renderClusterCounter` (`uint`), `indirectDrawClusters` (struct with `count`, `first`), `indirectDispatchBlasInsertion` (struct with `gridX`, `gridY`, `gridZ`), `maxTraversalInfos` (`uint`), `maxRenderClusters` (`uint`) [S1, unofficial].
2.  `Readback` (SSBO): `numRenderClusters` (`uint`), `numTraversalInfos` (`uint`), `numRenderedClusters` (`uint`) [S1, unofficial].

**Steps:**
1.  If `push.setup == BUILD_SETUP_DRAW`, clamp the render cluster counter and set indirect draw parameters: `numRenderedClusters = min(renderClusterCounter, build.maxRenderClusters)`, `buildRW.indirectDrawClusters.count = numRenderedClusters`, `buildRW.indirectDrawClusters.first = 0` [S1, unofficial].
2.  Record traversal info count for readback: `readback.numTraversalInfos = max(buildRW.traversalInfoWriteCounter, buildRW.traversalGroupCounter)` (or `buildRW.traversalInfoWriteCounter` if `USE_SEPARATE_GROUPS` is false) [S1, unofficial].
3.  If `push.setup == BUILD_SETUP_BLAS_INSERTION`, clamp the cluster counter and set the indirect dispatch grid: `buildRW.indirectDispatchBlasInsertion.gridX = (numRenderedClusters + BLAS_INSERT_CLUSTERS_WORKGROUP - 1) / BLAS_INSERT_CLUSTERS_WORKGROUP` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
BUILD_SETUP_TRAVERSAL_RUN = 0
BUILD_SETUP_DRAW = 1
BUILD_SETUP_BLAS_INSERTION = 2

def build_setup_compute(push_setup, build, readback, BLAS_INSERT_CLUSTERS_WORKGROUP, USE_SEPARATE_GROUPS):
    # Step 1: Handle Draw Setup
    if push_setup == BUILD_SETUP_DRAW:
        num_rendered_clusters = min(build.renderClusterCounter, build.maxRenderClusters)
        build.indirectDrawClusters.count = num_rendered_clusters
        build.indirectDrawClusters.first = 0

    # Step 2: Record Traversal Info for Readback
    if USE_SEPARATE_GROUPS:
        group_counter = build.traversalGroupCounter
    else:
        group_counter = build.traversalInfoWriteCounter
    effective_traversal_count = max(build.traversalInfoWriteCounter, group_counter)
    readback.numTraversalInfos = effective_traversal_count

    # Step 3: Handle BLAS Insertion Setup
    if push_setup == BUILD_SETUP_BLAS_INSERTION:
        # Use clamped count if available, otherwise clamp again
        current_cluster_count = build.renderClusterCounter
        if push_setup != BUILD_SETUP_DRAW:
            current_cluster_count = min(current_cluster_count, build.maxRenderClusters)
        grid_x = (current_cluster_count + BLAS_INSERT_CLUSTERS_WORKGROUP - 1) // BLAS_INSERT_CLUSTERS_WORKGROUP
        build.indirectDispatchBlasInsertion.gridX = grid_x
        build.indirectDispatchBlasInsertion.gridY = 1
        build.indirectDispatchBlasInsertion.gridZ = 1
```

**Parameters:**
*   `push.setup`: Enum controlling operation type. Values include `BUILD_SETUP_TRAVERSAL_RUN`, `BUILD_SETUP_DRAW`, `BUILD_SETUP_BLAS_INSERTION` [S1, unofficial].
*   `BLAS_INSERT_CLUSTERS_WORKGROUP`: Constant defining workgroup size for BLAS insertion dispatch. Typical value: Not given in the sources.
*   `USE_SEPARATE_GROUPS`: Boolean flag. If false, `traversalInfoWriteCounter` is used for readback logic [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Counter Overshoot:** Traversal and cluster counters may overshoot their allocated limits during concurrent execution; the `min()` clamp prevents out-of-bounds indirect dispatches [S1, unofficial].

## Operating characteristics
The sources do not specify time or memory complexity, measured performance, scaling behavior, or explicit strengths and limitations. Not given in the sources.

## Background
The sources do not provide origin details, history, development timeline, or specific usage contexts beyond the technical implementation notes. Not given in the sources.

## Sources
[S1] Visionary-Laboratory/Proxy-GS, https://github.com/Visionary-Laboratory/Proxy-GS, fetched 2026-10-27 (unofficial)
