# Brick Evaluation


## Overview
Brick Evaluation is the GPU compute phase of the DeepBrick method that converts a list of signed distance field (SDF) edits into a compact, fixed-precision distance field stored in a brick pool [S1, unofficial]. It solves the problem of real-time evaluation of complex, modifiable geometry by mapping CSG operations on edits to voxel distances, enabling efficient ray casting in downstream rendering [S1, unofficial]. It differs from [Brick Traversal](4170-brick-traversal.md), which navigates existing structures, by actively computing the distance values from raw edit data [S1, unofficial].

## How it works
**Inputs:**
*   Final brick count and index buffer counts [S1, unofficial].
*   Global SDF edit list [S1, unofficial].
*   Brick size and grid configuration [S1, unofficial].

**Outputs:**
*   Brick pool containing 8-bit signed normalized distance values for every voxel in every brick [S1, unofficial].

**Data Structures:**
*   **Brick Pool:** Flat array of 8-bit signed normalized values [S1, unofficial]. Each value represents a distance in the range $[-4, 4]$ voxels, where magnitude 1 corresponds to 4 voxels [S1, unofficial]. This provides a precision of 256 possible values per voxel, allowing surface representation with a precision of $1/32$ of the brick size [S1, unofficial].
*   **Index Buffer:** Per-brick list of indices into the global edit list [S1, unofficial].
*   **Edit List:** Global array of SDF definitions [S1, unofficial].

**Algorithm Steps:**
1.  **Synchronization:** The CPU waits for hierarchical brick construction to complete to determine the final brick and index counts [S1, unofficial]. This is required to allocate the brick pool and index buffers [S1, unofficial].
2.  **Dispatch:** The GPU dispatches one thread group per brick [S1, unofficial].
3.  **Thread Configuration:** Each thread group consists of $8^3 = 512$ threads [S1, unofficial]. Each thread evaluates the edit list once to obtain a single sample at its corresponding spatial location [S1, unofficial].
4.  **Shared Memory Loading:** Edits are loaded into group-shared memory in chunks of 256 [S1, unofficial]. This is necessary because the maximum number of edits (1024) exceeds the available shared memory capacity [S1, unofficial].
5.  **Evaluation Loop:** For each thread:
    a. Iterate through the brick's index buffer [S1, unofficial].
    b. For each edit index, load the edit parameters [S1, unofficial].
    c. Evaluate the SDF function for the edit at the thread's spatial coordinate [S1, unofficial].
    d. Combine the result with the current accumulated distance using the edit's CSG operation [S1, unofficial].
6.  **Storage:** Store the final combined distance value into the brick pool at the corresponding voxel location [S1, unofficial].

**Formulas:**
*   **Distance Mapping:**
    $$ d_{\text{stored}} = \frac{d_{\text{voxel}}}{4} $$
    Where $d_{\text{stored}}$ is the normalized value in $[-1, 1]$ (mapped to 8-bit signed integer) and $d_{\text{voxel}}$ is the distance in voxels, constrained to $[-4, 4]$ [S1, unofficial].
*   **Precision:**
    $$ \text{Resolution} = \frac{\text{BrickSize}}{32} $$
    Derived from 256 discrete levels over the representable range [S1, unofficial].

**Parameters:**
*   **Thread Group Size:** $8 \times 8 \times 8 = 512$ threads [S1, unofficial].
*   **Shared Memory Chunk Size:** 256 edits [S1, unofficial].
*   **Distance Range:** $[-4, 4]$ voxels [S1, unofficial].
*   **Precision:** 256 possible values per voxel (8-bit signed normalized) [S1, unofficial].

**Pitfalls:**
*   **Shared Memory Chunk Size:** Choosing a chunk size larger than 256 limits GPU occupancy due to shared memory constraints [S1, unofficial]. Choosing a smaller chunk size reduces parallelism and increases the frequency of barrier waits as threads wait for sibling threads to finish loading chunks [S1, unofficial].
*   **Pool Resizing:** If the brick pool is not allocated with sufficient worst-case capacity, resizing may be required, causing a stall or double construction [S1, unofficial].

## Subtopics

### Brick Update List Generation
This is the CPU-side preprocessing step that determines which bricks require evaluation based on SDF changes [S2, unofficial]. It computes `BrickSize = GetBrickSize(VoxSize)` and `GridMin = GetGridMin(PtrGridPos, BrickSize)` [S2, unofficial]. It sets `Thickness = BrickSize * 4` to encapsulate previous positions [S2, unofficial]. For each SDF, it gets the AABB, computes `MinF = (AABB.Min - GridMin - Thickness) / BrickSize` and `MaxF = (AABB.Max - GridMin + Thickness) / BrickSize`, then clamps them to `[0, GridMax-1]` to get `MinCell` and `MaxCell` [S2, unofficial]. It iterates z, y, x from `MinCell` to `MaxCell` [S2, unofficial]. For each cell, it computes `Min = GridCellToWorldPos(GridCell, GridMin, BrickSize)` and `Max = Min + BrickSize` [S2, unofficial]. It computes `ClosestPoint = clamp(SDF.Pos, Min, Max)` and `FarthestPoint` by selecting Min or Max per axis based on distance from `SDF.Pos` [S2, unofficial]. It computes `ClosestDist = DistFn::DistOrigin(SDF, ClosestPoint - SDF.Pos)` and `FarthestDist = DistFn::DistOrigin(SDF, FarthestPoint - SDF.Pos)` [S2, unofficial]. If `ClosestDist <= Thickness && FarthestDist >= -Thickness`, it adds `GridCellToGridIdx(GridCell)` to `UpdateListCPU` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Compact storage (8-bit), efficient use of GPU parallelism, supports dynamic geometry via edit lists [S1, unofficial].
*   **Limitations:** Limited precision (256 levels), potential for shared memory bottlenecks, requires synchronization with CPU construction phase [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Brick Evaluation is part of the DeepBrick method, introduced by Jambuttenshaw in a dissertation on real-time rendering and construction of signed distance fields [S1, unofficial]. The method aims to enable real-time rendering of modifiable SDFs by using a hierarchical brick structure and GPU-based evaluation [S1, unofficial]. The specific implementation details, including shared memory chunking and precision mapping, are derived from this work [S1, unofficial].

## Sources
[S1] Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S2] UE-SDF-Rendering-Plugin, https://github.com/stdlynn/UE-SDF-Rendering-Plugin, fetched 2026-11-07 (unofficial)
