# Global Accumulator + Compaction

Also called: FGatherVisibleCountsCS, FPrefixSumVisibleCountsCS, Global counting

## Overview
A two-pass GPU compute system that gathers per-proxy visible splat counts and computes prefix sums to generate indirect dispatch and draw arguments for global Phase-3 passes [S1, unofficial]. It determines global memory offsets and dispatch parameters for subsequent distance calculation, sorting, and drawing operations by aggregating per-proxy visibility data [S1, unofficial]. Unlike sibling methods that focus on internal block sorting [Wait-Free Radix Sort](1879-wait-free-radix-sort.md) or vertex indexing [CUDA-based Exclusive Prefix Sum for Vertex Indexing](1112-cuda-based-exclusive-prefix-sum-for-vertex-indexing.md), this method bridges per-proxy visibility culling and global execution [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `PerProxyVisibleCount` (`SRV StructuredBuffer<uint>`), `ProxyCount` (`uint`), and `MaxRenderBudget` (`uint`) [S1, unofficial].
*   **Outputs:** `GlobalBaseOffsets` (`UAV RWStructuredBuffer<uint>`), `GlobalCalcDistIndirectArgs`, `GlobalSortIndirectArgs`, `GlobalSortParams`, and `GlobalDrawIndirectArgs` (`UAV RWStructuredBuffer<uint>`) [S1, unofficial].

**Data Structures:**
1.  `PerProxyVisibleCount`: `SRV StructuredBuffer<uint>`. Size: `ProxyCount`. Each element stores the visible splat count for a specific proxy index [S1, unofficial].
2.  `GlobalVisibleCountArray`: `UAV RWStructuredBuffer<uint>`. Size: `ProxyCount`. Intermediate storage for the per-proxy counts before prefix sum [S1, unofficial].
3.  `GlobalBaseOffsets`: `UAV RWStructuredBuffer<uint>`. Size: `ProxyCount`. Stores the starting global index for each proxy's splats [S1, unofficial].
4.  Indirect Argument Buffers: `UAV RWStructuredBuffer<uint>` [S1, unofficial]. Each contains the necessary parameters for subsequent compute or draw calls [S1, unofficial].

**Steps:**

1.  **Gather Visible Counts (Pass 1):**
    *   Launch a compute shader (`FGatherVisibleCountsCS`) with one thread per proxy [S1, unofficial].
    *   Each thread at `ProxyIndex` reads the visible splat count from `PerProxyVisibleCount` and writes it to `GlobalVisibleCountArray[ProxyIndex]` [S1, unofficial].

2.  **Compute Global Prefix Sum (Pass 2):**
    *   Launch a compute shader (`FPrefixSumVisibleCountsCS`) with a single thread [S1, unofficial].
    *   Perform a one-way exclusive prefix sum over `GlobalVisibleCountArray` to compute `GlobalBaseOffsets` [S2, unofficial].
    *   The formula for the offset of proxy $i$ is $O_i = \sum_{j=0}^{i-1} C_j$ for $i > 0$, with $O_0 = 0$, where $O_i$ is the base offset and $C_j$ is the visible splat count for proxy $j$ [S2, unofficial].
    *   The implementation uses an optimized prefix sum routine for optimal performance [S2, unofficial].
    *   Clamp the total visible splat count to `MaxRenderBudget` if specified [S1, unofficial].

3.  **Generate Indirect Arguments:**
    *   Using the computed `GlobalBaseOffsets` and the original counts, calculate the dispatch and draw parameters for the next phases [S1, unofficial].
    *   Write these parameters into the respective UAV buffers (`GlobalCalcDistIndirectArgs`, `GlobalSortIndirectArgs`, `GlobalSortParams`, `GlobalDrawIndirectArgs`) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pass 1: FGatherVisibleCountsCS
# Launch: 1 thread per proxy
def FGatherVisibleCountsCS(PerProxyVisibleCount, GlobalVisibleCountArray, ProxyIndex):
    GlobalVisibleCountArray[ProxyIndex] = PerProxyVisibleCount[ProxyIndex]

# Pass 2: FPrefixSumVisibleCountsCS
# Launch: 1 thread total
def FPrefixSumVisibleCountsCS(GlobalVisibleCountArray, GlobalBaseOffsets,
                              GlobalCalcDistIndirectArgs, GlobalSortIndirectArgs,
                              GlobalSortParams, GlobalDrawIndirectArgs,
                              ProxyCount, MaxRenderBudget):
    # Exclusive one-way prefix sum over GlobalVisibleCountArray [S2, unofficial]
    GlobalBaseOffsets[0] = 0
    for i in range(1, ProxyCount):
        GlobalBaseOffsets[i] = GlobalBaseOffsets[i - 1] + GlobalVisibleCountArray[i - 1]

    # Clamp total visible splats to MaxRenderBudget [S1, unofficial]
    total_splats = GlobalBaseOffsets[ProxyCount - 1] + GlobalVisibleCountArray[ProxyCount - 1] if ProxyCount > 0 else 0
    if MaxRenderBudget > 0 and total_splats > MaxRenderBudget:
        total_splats = MaxRenderBudget

    # Write indirect dispatch/draw arguments for Phase-3 passes (exact buffer layouts not specified in sources) [S1, unofficial]
    for i in range(ProxyCount):
        # Write to GlobalCalcDistIndirectArgs, GlobalSortIndirectArgs, GlobalSortParams, GlobalDrawIndirectArgs
        pass
```

**Parameters:**
*   `MaxRenderBudget`: `uint`. Cap on the total number of visible splats. `0` means no cap [S1, unofficial].
*   `ProxyCount`: `uint`. Number of proxies processed by the system [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Visible Splats:** If a proxy has 0 visible splats, its offset is correctly computed by the exclusive scan to maintain alignment for subsequent proxies [G].
*   **Budget Clamping:** If `MaxRenderBudget` is active and the total count exceeds it, the total is clamped, though the exact method for adjusting offsets when the budget is exceeded is not specified [S1, unofficial].
*   **Precision:** Using `uint` for counts requires a guard against overflow if `ProxyCount` multiplied by the maximum splat count exceeds $2^{32}$ [G].

## Subtopics

### [Indirect Argument Preparation](10426-indirect-argument-preparation.md)
A GPU compute shader that prepares indirect dispatch and draw arguments from the visible splat count.

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial][S2, unofficial]. Measured performance, scaling, strengths, limitations, and usage conditions are not given in the sources [S1, unofficial][S2, unofficial].

## Background
The method originates from the OpenSplat4D project, a real-time 4D Gaussian Splatting renderer for Unreal Engine [S1, unofficial]. It is designed to handle the dynamic visibility of splats across multiple proxies [S1, unofficial]. The global counting logic is inspired by parallel radix sorting techniques, specifically the global positioning step that uses prefix sums to determine global offsets for sorted elements [S2, unofficial].

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
[S2] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
