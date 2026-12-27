# Indirect Draw via Atomic Counter

Also called: Counter becomes command, Draw command written by kernel

## Overview
This technique eliminates the host round-trip required to finalize a draw command by having the GPU kernel write the `VkDrawIndexedIndirectCommand` directly into global memory using an atomic counter [S1, unofficial]. It solves the synchronization overhead of a separate "finalize" kernel by making the atomic accumulator's value the command's `indexCount` field itself [S1, unofficial]. Unlike a two-kernel approach that requires a blocking fence, this method completes the command generation as a side effect of mesh extraction, avoiding a full GPU round-trip per extract [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A GPU kernel performing mesh extraction (e.g., Marching Cubes) [S1, unofficial].
- **Output:** A valid `VkDrawIndexedIndirectCommand` in global memory, specifically the `indexCount` field, ready for `vkCmdDrawIndexedIndirect` [S1, unofficial].

**Data Structures:**
- **`index_count` buffer:** A 4-byte (`uint32`) buffer located at offset 0 [S1, unofficial]. This buffer serves dual purposes: it is the target of the atomic operation and the storage location for the `indexCount` field of the indirect command [S1, unofficial].
- **`VkDrawIndexedIndirectCommand`:** The Vulkan structure where the first field is `indexCount` [S1, unofficial]. The kernel writes directly to this field via the atomic at offset 0 [S1, unofficial].

**Parameters:**
- **`kIndicesPerTriangle`:** A constant value of `3u` [S1, unofficial]. This converts triangle counts to index counts, as each triangle requires three indices [S1, unofficial].

**Steps:**
1. **Atomic Accumulation:** For every triangle processed by the kernel, perform an atomic add to the `index_count` buffer using the value `3u` [S1, unofficial]. This ensures the accumulator tracks the total number of indices required, not just the number of triangles [S1, unofficial].
2. **Slot Index Calculation:** Divide the result of the atomic add by `3u` to determine the triangle's slot index [S1, unofficial]. The quotient corresponds to the triangle's position in the output buffer, maintaining compatibility with previous logic where units were triangles [S1, unofficial].
3. **Clamping:** Before the command handle escapes the kernel, clamp the `indexCount` value to the bounds of the arena [S1, unofficial]. The kernel counts both written and dropped triangles; this over-count can cause `indexCount` to exceed the arena size if the initial guess was undersized [S1, unofficial]. Clamping prevents reading past arena bounds during the draw call [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard GPU atomic add primitive
def atomic_add(buffer: uint32, value: uint32) -> uint32:
    # Atomically adds value to buffer and returns the previous value
    # (Standard GPU atomic primitive)
    return buffer

# Constants
kIndicesPerTriangle = 3

# Global memory buffer for the command's indexCount field
# Located at offset 0 of the indirect command buffer
index_count_buffer: uint32

# Arena size limit for the command
arena_size: uint32

# Inside the mesh extraction kernel, for each generated triangle:

# 1. Atomically add 3 indices to the counter
# The return value is the previous value of index_count_buffer
previous_index_total = atomic_add(index_count_buffer, kIndicesPerTriangle)

# 2. Calculate the triangle slot index
# Division by 3 converts the index count back to a triangle count
triangle_slot_index = previous_index_total / kIndicesPerTriangle

# 3. Clamp indexCount before the command escapes the kernel
# The kernel counts dropped triangles, so indexCount may exceed arena_size
if index_count_buffer > arena_size:
    index_count_buffer = arena_size
```

**Edge Cases and Pitfalls:**
- **`uint32` Overflow:** If the counter wraps around `2^32`, the division by 3 desynchronizes the slot index calculation, corrupting the surface [S1, unofficial]. The overflow guard must bound indices, not triangles, to remain correct [S1, unofficial].
- **Shared Command Hazard:** If the command buffer is shared across generations, generation `N+1`'s count could be read by generation `N`'s draw [S1, unofficial]. The command must live in the slot, not beside the ring, to prevent this hazard [S1, unofficial].
- **Undersized Arena:** If the initial guess for the arena size is too small, the kernel's over-count (including dropped triangles) will cause `indexCount` to exceed the arena [S1, unofficial]. The clamp ensures the command remains in range by construction [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ additional overhead per triangle for the atomic operation and division [S1, unofficial]. No additional kernel dispatches or host-GPU synchronization barriers are required for command finalization [S1, unofficial].
- **Memory Complexity:** $O(1)$ extra memory for the 4-byte `index_count` buffer, which is part of the indirect command structure [S1, unofficial].
- **Performance:** Eliminates the latency of a second dispatch and a full GPU round-trip (blocking on a fence) that would be required by a separate finalize kernel [S1, unofficial].
- **Strengths:** Reduces host-GPU synchronization overhead; simplifies the pipeline by integrating command generation into the extraction kernel [S1, unofficial].
- **Limitations:** Requires careful management of buffer lifetimes and generation safety to avoid reading stale or future counts [S1, unofficial]. The atomic operation adds a small per-triangle cost [S1, unofficial].

## Background
This technique was introduced in the `recon_mesh_marching_cubes` module and its sparse counterpart for volumetric mesh extraction [S1, unofficial]. It addresses a limitation where the counter buffer lacked `INDIRECT_BUFFER` usage, preventing the expression of `vkCmdDrawIndexedIndirect` [S1, unofficial]. By repurposing the atomic counter as the command's `indexCount` field, the method allows the kernel to write a drawable command as a side effect of its primary work [S1, unofficial].

## Sources
[S1] feat(mesh): the draw command, written by the kernel that counts it, https://github.com/taojin-6/volumetric_kit_recon/pull/49, fetched 2026-11-06 (unofficial)
