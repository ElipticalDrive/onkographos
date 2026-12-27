# Cascaded 2-way Merge for Global Splat Sorting


## Overview
This method merges depth-sorted splat lists from multiple independent Gaussian Splat renderers into a single globally sorted order buffer using a cascaded binary merge tree [S1, unofficial]. It solves the problem of incorrect depth ordering when rendering multiple active splat scenes simultaneously by delegating sorting execution to a global sorter and rendering to a global renderer [S1, unofficial]. Unlike per-renderer rendering, where each renderer handles its own depth sorting and draw calls independently, this method merges the sorted lists into a single globally sorted order buffer to ensure correct depth ordering across the unified scene [S1, unofficial]. It differs from [CPU-Based Splat Sorting](2097-cpu-based-splat-sorting.md), [Half-Angle Slicing with Odd-Even Merge Sort](14210-half-angle-slicing-with-odd-even-merge-sort.md), [Bitonic Sort](14217-bitonic-sort.md), and [Index Sorting](15067-index-sorting.md) by operating on pre-sorted lists from multiple renderers in a single GPU pass [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of $K$ active renderers. Each renderer $k$ provides a sorted list of splat orders and depths [S1, unofficial].
*   **Outputs:** A single globally sorted order buffer (`m_globalOrderBuffer`) containing the indices of all splats sorted by depth [S1, unofficial].

**Data Structures:**
The algorithm uses four scratch buffers and one global output buffer, all of type `GraphicsBuffer` with size $N$ (the maximum total splat count):
*   `m_packScratchOrders`: `uint` array, name `'Gsplat.PackScratchOrders'` [S1, unofficial].
*   `m_packScratchDepths`: `float` array, name `'Gsplat.PackScratchDepths'` [S1, unofficial].
*   `m_mergeScratchOrders`: `uint` array, name `'Gsplat.MergeScratchOrders'` [S1, unofficial].
*   `m_mergeScratchDepths`: `float` array, name `'Gsplat.MergeScratchDepths'` [S1, unofficial].
*   `m_globalOrderBuffer`: `uint` array, holding the final sorted global order [S1, unofficial].

**Parameters:**
*   `k_rendererIdx`: Index of the current renderer being packed [S1, unofficial].
*   `k_srcCount`: Number of splats in the current renderer's range [S1, unofficial].
*   `k_dstOffset`: Offset in the destination scratch buffer for the current renderer's packed data [S1, unofficial].
*   `k_offsetA`: Offset of Source A (merged result) in the destination buffer [S1, unofficial].
*   `k_offsetB`: Offset of Source B (current renderer) in the destination buffer [S1, unofficial].
*   `k_countA`: Number of elements in Source A [S1, unofficial].
*   `k_countB`: Number of elements in Source B [S1, unofficial].

**Algorithm Steps:**

1.  **Early Exit:** If $K < 2$ or `m_globalOrderBuffer` is null, return immediately [S1, unofficial].
2.  **Pack Phase:** For each renderer $k$ from $0$ to $K-1$:
    *   Let $\text{cnt}_k$ be the number of splats in renderer $k$ [S1, unofficial].
    *   If $\text{cnt}_k == 0$, skip this renderer [S1, unofficial].
    *   Calculate offset $\text{off}_k$ in the scratch buffer for renderer $k$ [S1, unofficial].
    *   Dispatch kernel `m_kernelPackOrders` to copy raw orders and depths from renderer $k$'s `res.OrderBuffer` and `res.InputKeys` into `m_packScratchOrders` and `m_packScratchDepths` at offset $\text{off}_k$ [S1, unofficial].
3.  **Initialize Merge State:**
    *   $\text{mergedCount} = \text{activeGsplats}[0].\text{RemainingCount}$ [S1, unofficial].
    *   $\text{mergedOffset} = 0$.
    *   $\text{mergedInPack} = \text{true}$ (indicates the current merged result resides in `m_packScratch` buffers) [S1, unofficial].
4.  **Cascaded Merge Loop:** Iterate $k$ from $1$ to $K-1$:
    *   Let $\text{cnt}_K$ be the count of renderer $k$ [S1, unofficial].
    *   Calculate total elements for this step: $\text{total} = \text{mergedCount} + \text{cnt}_K$ [S1, unofficial].
    *   **Select Source A (Current Merged Result):**
        *   If $\text{mergedInPack}$ is true, Source A orders/depths are in `m_packScratchOrders`/`m_packScratchDepths` [S1, unofficial].
        *   Otherwise, Source A orders/depths are in `m_mergeScratchOrders`/`m_mergeScratchDepths` [S1, unofficial].
    *   **Select Source B (Renderer $k$'s Data):**
        *   Source B orders/depths are in `m_packScratchOrders`/`m_packScratchDepths` at offset $\text{off}_k$ [S1, unofficial].
    *   **Select Destination:**
        *   If $k == K-1$ (final pass), Destination Orders is `m_globalOrderBuffer`, and Destination Depths is null [S1, unofficial].
        *   Otherwise, Destination is the buffer *not* currently holding the merged result (swaps between `m_mergeScratch` and `m_packScratch`) [S1, unofficial].
    *   **Dispatch Merge Kernel:**
        *   If final pass ($k == K-1$), use `m_kernelMergeTwo` [S1, unofficial].
        *   Otherwise, use `m_kernelMergeTwoWithDepth` [S1, unofficial].
        *   Set kernel parameters:
            *   $k\_offsetA = \text{mergedOffset}$
            *   $k\_offsetB = \text{off}_k$
            *   $k\_countA = \text{mergedCount}$
            *   $k\_countB = \text{cnt}_K$
            *   $k\_outputOffset = 0$
        *   Bind Source A, Source B, Destination Orders, and Destination Depths (if not final) [S1, unofficial].
        *   Dispatch with thread count $\lceil \text{total} / 256 \rceil$ [S1, unofficial].
    *   **Update State:**
        *   $\text{mergedCount} = \text{total}$.
        *   $\text{mergedOffset} = 0$.
        *   $\text{mergedInPack} = \text{false}$ if the destination was `m_mergeScratch`, else $\text{true}$ [S1, unofficial].
5.  **Finalize:** Set `m_totalRemainingCount` = $\text{mergedCount}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def merge_two_way(src_a_orders, src_a_depths, src_b_orders, src_b_depths,
                  dst_orders, dst_depths, offset_a, offset_b, count_a, count_b, output_offset):
    i, j, out = offset_a, offset_b, output_offset
    while i < offset_a + count_a and j < offset_b + count_b:
        if src_a_depths[i] <= src_b_depths[j]:
            dst_orders[out] = src_a_orders[i]
            if dst_depths is not None: dst_depths[out] = src_a_depths[i]
            i += 1
        else:
            dst_orders[out] = src_b_orders[j]
            if dst_depths is not None: dst_depths[out] = src_b_depths[j]
            j += 1
        out += 1
    while i < offset_a + count_a:
        dst_orders[out] = src_a_orders[i]
        if dst_depths is not None: dst_depths[out] = src_a_depths[i]
        i += 1; out += 1
    while j < offset_b + count_b:
        dst_orders[out] = src_b_orders[j]
        if dst_depths is not None: dst_depths[out] = src_b_depths[j]
        j += 1; out += 1

def cascaded_2_way_merge(active_renderers, m_packScratchOrders, m_packScratchDepths, 
                         m_mergeScratchOrders, m_mergeScratchDepths, m_globalOrderBuffer):
    K = len(active_renderers)
    if K < 2 or m_globalOrderBuffer is None:
        return

    # Step 1: Pack each renderer's data into scratch buffers [S1, unofficial]
    current_offset = 0
    offsets = []
    for k in range(K):
        renderer = active_renderers[k]
        cnt_k = renderer.RemainingCount
        if cnt_k == 0:
            offsets.append(current_offset)
            continue
        # Dispatch m_kernelPackOrders to copy raw orders/depths from renderer.OrderBuffer/InputKeys 
        # to m_packScratchOrders/m_packScratchDepths at current_offset [S1, unofficial]
        offsets.append(current_offset)
        current_offset += cnt_k

    # Step 2: Initialize merge state [S1, unofficial]
    merged_count = active_renderers[0].RemainingCount
    merged_offset = 0
    merged_in_pack = True  # Result is in m_packScratch

    # Step 3: Cascaded merge loop [S1, unofficial]
    for k in range(1, K):
        renderer_k = active_renderers[k]
        cnt_k = renderer_k.RemainingCount
        total = merged_count + cnt_k
        
        # Select Source A
        if merged_in_pack:
            src_a_orders = m_packScratchOrders
            src_a_depths = m_packScratchDepths
        else:
            src_a_orders = m_mergeScratchOrders
            src_a_depths = m_mergeScratchDepths
            
        # Select Source B (always from pack scratch at offset)
        src_b_orders = m_packScratchOrders
        src_b_depths = m_packScratchDepths
        offset_b = offsets[k]
        
        # Select Destination
        is_final = (k == K - 1)
        if is_final:
            dst_orders = m_globalOrderBuffer
            dst_depths = None
        else:
            if merged_in_pack:
                dst_orders = m_mergeScratchOrders
                dst_depths = m_mergeScratchDepths
            else:
                dst_orders = m_packScratchOrders
                dst_depths = m_packScratchDepths
        
        # Dispatch merge kernel [S1, unofficial]
        # The GPU dispatches a kernel with thread count math.ceil(total / 256)
        if is_final:
            # m_kernelMergeTwo dispatch (no depth output)
            merge_two_way(src_a_orders, src_a_depths, src_b_orders, src_b_depths,
                          dst_orders, dst_depths,
                          k_offsetA=merged_offset, k_offsetB=offset_b,
                          k_countA=merged_count, k_countB=cnt_k,
                          k_outputOffset=0)
        else:
            # m_kernelMergeTwoWithDepth dispatch (outputs depths)
            merge_two_way(src_a_orders, src_a_depths, src_b_orders, src_b_depths,
                          dst_orders, dst_depths,
                          k_offsetA=merged_offset, k_offsetB=offset_b,
                          k_countA=merged_count, k_countB=cnt_k,
                          k_outputOffset=0)
            
        # Update state for next iteration [S1, unofficial]
        merged_count = total
        merged_offset = 0
        merged_in_pack = (dst_orders is m_packScratchOrders)

    m_totalRemainingCount = merged_count
```

## Subtopics

### [Global Splat Merge and Rendering](7691-global-splat-merge-and-rendering.md)
Merges multiple independent Gaussian Splat renderers into a single global draw call by packing splat data, spherical harmonic coefficients, and depth/order information into shared buffers, then performing a cascaded merge of depth-sorted orders. Unlike per-renderer rendering, which handles depth sorting and draw calls independently, this method delegates sorting to a global sorter and rendering to a global renderer. Choose it when rendering multiple active splat scenes simultaneously to improve sorting accuracy across scenes.

### Global Depth Sorting for 3DGS
Sorts Gaussians across multiple renderers globally using GPU subgroups/waves to maintain correct depth ordering in a unified scene [S1, unofficial]. Activated by the `EnableGlobalSort` boolean setting, it requires all active renderers to use compressed assets [S1, unofficial]. Choose it when unified depth ordering is critical and all assets are compressed; note that any uncompressed renderer forces a fallback to per-renderer sorting [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Requires four scratch buffers and one global order buffer, each sized to the maximum total splat count $N$ [S1, unofficial].
*   **Hardware Requirements:** Requires GPU support for wave/subgroup operations, available in D3D12, Metal, or Vulkan [S1, unofficial]. WebGPU supports subgroups but Unity has not implemented it [S1, unofficial]. Other graphics APIs are not supported [S1, unofficial].
*   **Strengths:** Improves sorting accuracy across multiple scenes by maintaining a unified depth ordering in a single globally sorted order buffer [S1, unofficial].
*   **Limitations:** Requires all active renderers to use compressed assets for global depth sorting. Fallback to per-renderer sorting occurs if uncompressed assets are present [S1, unofficial]. Limited to platforms with subgroup support [S1, unofficial].
*   **When to Use:** When rendering multiple Gaussian Splat scenes simultaneously and depth correctness across scenes is critical [S1, unofficial].
*   **When Not to Use:** When using uncompressed assets, or on platforms/APIs that do not support GPU subgroups [S1, unofficial].

## Background
This method is part of the `Gsplat` package, an unofficial implementation of Gaussian Splatting for Unity [S1, unofficial]. It builds upon the `b0nes164/GPUSorting` library for GPU-based sorting [S1, unofficial].

## Sources
[S1] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
