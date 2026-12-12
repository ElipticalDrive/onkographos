# Indirect Argument Preparation

Also called: FPrepareIndirectArgsCS

## Overview
A GPU compute shader that prepares indirect dispatch and draw arguments from the visible splat count [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `VisibleSplatCount` (`StructuredBuffer<uint>`), containing the count of visible splats per proxy [S1, unofficial].
- Outputs:
  - `IndirectDispatchArgs` (`RWStructuredBuffer<uint>`), layout `uint3` (numGroupsX, numGroupsY, numGroupsZ) [S1, unofficial].
  - `IndirectDrawArgs` (`RWStructuredBuffer<uint>`), layout 5 `uint`s for `DrawIndexedIndirect` [S1, unofficial].
  - `SortIndirectArgs` (`RWStructuredBuffer<uint>`), layout `uint3` (NumTiles, 1, 1) [S1, unofficial].
  - `SortParamsBuffer` (`RWStructuredBuffer<uint>`), layout `uint2` (SortCount, NumTiles) [S1, unofficial].

**Parameters:**
- `ComputeThreadGroupSize` (`uint32`): Thread group size for compute shaders [S1, unofficial].

**Steps:**
1. Read the total visible splat count from `VisibleSplatCount` [S1, unofficial].
2. Calculate the number of thread groups required for the compute pass based on the splat count and `ComputeThreadGroupSize` [S1, unofficial].
3. Write the calculated group dimensions to `IndirectDispatchArgs` [S1, unofficial].
4. Prepare `IndirectDrawArgs` with 5 `uint` values required for `DrawIndexedIndirect` [S1, unofficial].
5. Calculate the number of tiles (`NumTiles`) required for sorting [S1, unofficial].
6. Write `NumTiles` to `SortIndirectArgs` and `SortParamsBuffer` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prepare_indirect_args(visible_splat_count: int, compute_thread_group_size: int) -> dict:
    # 1. Read visible splat count
    # Not given in the sources.
    # visible_splat_count = visible_splat_count_buffer[0]

    # 2. Calculate thread groups
    # Not given in the sources. Standard ceiling division:
    num_groups_x = (visible_splat_count + compute_thread_group_size - 1) // compute_thread_group_size
    num_groups_y = 1
    num_groups_z = 1

    # 3. Write IndirectDispatchArgs
    indirect_dispatch_args = [num_groups_x, num_groups_y, num_groups_z]

    # 4. Prepare IndirectDrawArgs (5 uints)
    # Not given in the sources.
    indirect_draw_args = [0, 0, 0, 0, 0]

    # 5. Calculate NumTiles
    # Not given in the sources.
    num_tiles = 0

    # 6. Write SortIndirectArgs and SortParamsBuffer
    sort_indirect_args = [num_tiles, 1, 1]
    sort_params_buffer = [visible_splat_count, num_tiles]

    return {
        "IndirectDispatchArgs": indirect_dispatch_args,
        "IndirectDrawArgs": indirect_draw_args,
        "SortIndirectArgs": sort_indirect_args,
        "SortParamsBuffer": sort_params_buffer
    }
```

## Subtopics

### [Indirect Dispatch Orchestration](15194-indirect-dispatch-orchestration.md)
Orchestrates the sequential execution of GPU compute kernels for isosurface mesh generation, transitioning from direct dispatches to indirect dispatches for kernels that depend on dynamically computed vertex and triangle counts. It differs from [Indirect Argument Preparation](10426-indirect-argument-preparation.md) by executing the dispatch sequence rather than preparing the arguments [G].

## Operating characteristics
Not given in the sources.

## Background
Origin: Not given in the sources.

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
