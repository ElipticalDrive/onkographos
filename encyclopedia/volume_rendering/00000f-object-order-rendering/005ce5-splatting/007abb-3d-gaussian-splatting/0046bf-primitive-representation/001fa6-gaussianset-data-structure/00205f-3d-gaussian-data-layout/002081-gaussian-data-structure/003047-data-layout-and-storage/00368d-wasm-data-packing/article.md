# WASM Data Packing

Also called: DataWorker Packing, Splat Buffer Allocation

## Overview
WASM Data Packing manages WebAssembly memory allocation and data packing for 3D Gaussian splat attributes to prepare them for GPU upload or WASM-side processing [S1, unofficial]. It serializes JavaScript objects into contiguous typed arrays within the WebAssembly linear memory heap, ensuring efficient binary transfer to the GPU or internal WASM computations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `splat` object containing attribute arrays (`positions`, `rotations`, `scales`, `colors`, `selection`) and metadata (`vertexCount`) [S1, unofficial].
*   **Output:** Contiguous regions in the WebAssembly `HEAPF32` (for floats) and `HEAPU8` (for bytes) memory, with pointers returned or stored for subsequent use [S1, unofficial].

**Data Structures:**
The `Splat` class fields include:
*   `offset`: number
*   `position`: `Float32Array[3]`
*   `rotation`: `Float32Array[4]`
*   `scale`: `Float32Array[3]`
*   `selected`: boolean
*   `vertexCount`: number
*   `positions`: `Float32Array`
*   `rotations`: `Float32Array`
*   `scales`: `Float32Array`
*   `colors`: `Uint8Array`
*   `selection`: `Uint8Array` [S1, unofficial].

**Buffer Layout and Sizes:**
Memory is allocated in powers of 2. Let $V_{alloc}$ be the target allocated vertex count (next power of 2 $\ge$ `splat.vertexCount`) [S1, unofficial]. The following pointers and sizes are used:

1.  **Positions:** `positionsPtr`. Size: $3 \times V_{alloc} \times 4$ bytes [S1, unofficial].
2.  **Rotations:** `rotationsPtr`. Size: $4 \times V_{alloc} \times 4$ bytes [S1, unofficial].
3.  **Scales:** `scalesPtr`. Size: $3 \times V_{alloc} \times 4$ bytes [S1, unofficial].
4.  **Colors:** `colorsPtr`. Size: $4 \times V_{alloc}$ bytes [S1, unofficial].
5.  **Selection:** `selectionPtr`. Size: $V_{alloc}$ bytes [S1, unofficial].
6.  **Data:** `dataPtr`. Size: $8 \times V_{alloc} \times 4$ bytes [S1, unofficial].
7.  **World Positions:** `worldPositionsPtr`. Fixed-size allocation for a single vertex: $3 \times 4 \times 4$ bytes [S1, unofficial].
8.  **World Rotations:** `worldRotationsPtr`. Fixed-size allocation for a single vertex: $4 \times 4 \times 4$ bytes [S1, unofficial].
9.  **World Scales:** `worldScalesPtr`. Fixed-size allocation for a single vertex: $3 \times 4 \times 4$ bytes [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Call `initWasm()` to load the WASM module via `createDataModule()` [S1, unofficial]. If the module is not yet loaded, `pack()` waits for loading to finish, initializes WASM, and proceeds [S1, unofficial].
2.  **Capacity Calculation:** Calculate `targetAllocatedVertexCount` as the smallest power of 2 greater than or equal to `splat.vertexCount` [S1, unofficial].
    $$ V_{alloc} = 2^{\lceil \log_2(\text{splat.vertexCount}) \rceil} $$
    [S1, unofficial]
3.  **Memory Reallocation:** If `targetAllocatedVertexCount` is larger than the current `allocatedVertexCount`:
    *   Free old WASM buffers using `wasmModule._free()` [S1, unofficial].
    *   Update `allocatedVertexCount` to `targetAllocatedVertexCount` [S1, unofficial].
    *   Allocate new buffers using `wasmModule._malloc()` for each attribute pointer defined above [S1, unofficial].
4.  **Data Copying:** Copy splat attribute arrays into the newly allocated WASM memory regions [S1, unofficial]:
    *   Use `wasmModule.HEAPF32.set()` for float arrays (positions, rotations, scales) [S1, unofficial].
    *   Use `wasmModule.HEAPU8.set()` for byte arrays (colors, selection) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import time

class WasmMemory:
    """Simulates WebAssembly linear memory heap for self-contained pseudocode [G]."""
    def __init__(self):
        self.heap_f32 = []
        self.heap_u8 = bytearray()
        self.allocated = {}

    def _malloc(self, size_bytes):
        ptr = len(self.heap_u8)
        self.heap_u8.extend(b'\x00' * size_bytes)
        self.allocated[ptr] = size_bytes
        return ptr

    def _free(self, ptr):
        if ptr in self.allocated:
            del self.allocated[ptr]

    def set_f32(self, src, dst_idx):
        for i, val in enumerate(src):
            self.heap_f32[dst_idx + i] = val

    def set_u8(self, src, dst_idx):
        for i, val in enumerate(src):
            self.heap_u8[dst_idx + i] = val

def create_data_module():
    """Returns a simulated WASM module instance [G]."""
    return WasmMemory()

# Global state representing the WASM environment
wasm_module_loaded = False
wasm_module = None
allocated_vertex_count = 0
positions_ptr = rotations_ptr = scales_ptr = colors_ptr = selection_ptr = data_ptr = 0
world_positions_ptr = world_rotations_ptr = world_scales_ptr = 0

def init_wasm():
    """Loads the WASM module via createDataModule() and populates wasm_module [G]."""
    global wasm_module_loaded, wasm_module
    wasm_module = create_data_module()
    wasm_module_loaded = True

def pack(splat):
    global allocated_vertex_count, positions_ptr, rotations_ptr, scales_ptr
    global colors_ptr, selection_ptr, data_ptr, world_positions_ptr
    global world_rotations_ptr, world_scales_ptr

    # Ensure WASM module is loaded; yield to event loop if initializing
    if not wasm_module_loaded:
        init_wasm()
        while not wasm_module_loaded:
            time.sleep(0)  # Yield to event loop to allow async load to complete [G]

    # Calculate next power of 2 capacity
    vertex_count = splat.vertexCount
    if vertex_count == 0:
        target_alloc = 1
    else:
        target_alloc = 2 ** math.ceil(math.log2(vertex_count))

    # Check if reallocation is needed
    if target_alloc > allocated_vertex_count:
        # Free old buffers
        if allocated_vertex_count > 0:
            wasm_module._free(positions_ptr)
            wasm_module._free(rotations_ptr)
            wasm_module._free(scales_ptr)
            wasm_module._free(colors_ptr)
            wasm_module._free(selection_ptr)
            wasm_module._free(data_ptr)
            wasm_module._free(world_positions_ptr)
            wasm_module._free(world_rotations_ptr)
            wasm_module._free(world_scales_ptr)

        # Update count
        allocated_vertex_count = target_alloc

        # Allocate new buffers
        positions_ptr = wasm_module._malloc(3 * target_alloc * 4)
        rotations_ptr = wasm_module._malloc(4 * target_alloc * 4)
        scales_ptr = wasm_module._malloc(3 * target_alloc * 4)
        colors_ptr = wasm_module._malloc(4 * target_alloc)
        selection_ptr = wasm_module._malloc(target_alloc)
        data_ptr = wasm_module._malloc(8 * target_alloc * 4)
        world_positions_ptr = wasm_module._malloc(3 * 4 * 4)
        world_rotations_ptr = wasm_module._malloc(4 * 4 * 4)
        world_scales_ptr = wasm_module._malloc(3 * 4 * 4)

    # Copy data to WASM heap
    # Positions: Float32Array[3] per vertex
    wasm_module.set_f32(splat.positions, positions_ptr // 4)
    
    # Rotations: Float32Array[4] per vertex
    wasm_module.set_f32(splat.rotations, rotations_ptr // 4)
    
    # Scales: Float32Array[3] per vertex
    wasm_module.set_f32(splat.scales, scales_ptr // 4)
    
    # Colors: Uint8Array[4] per vertex (RGBA)
    wasm_module.set_u8(splat.colors, colors_ptr)
    
    # Selection: Uint8Array[1] per vertex
    wasm_module.set_u8(splat.selection, selection_ptr)
```

**Parameters:**
*   `positionsPtr`: allocated size = $3 \times V_{alloc} \times 4$ bytes [S1, unofficial].
*   `rotationsPtr`: allocated size = $4 \times V_{alloc} \times 4$ bytes [S1, unofficial].
*   `scalesPtr`: allocated size = $3 \times V_{alloc} \times 4$ bytes [S1, unofficial].
*   `colorsPtr`: allocated size = $4 \times V_{alloc}$ bytes [S1, unofficial].
*   `selectionPtr`: allocated size = $V_{alloc}$ bytes [S1, unofficial].
*   `dataPtr`: allocated size = $8 \times V_{alloc} \times 4$ bytes [S1, unofficial].
*   `worldPositionsPtr`, `worldRotationsPtr`, `worldScalesPtr`: allocated sizes = $3 \times 4 \times 4$, $4 \times 4 \times 4$, $3 \times 4 \times 4$ bytes respectively [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Concurrency:** Concurrent calls to `pack()` are serialized via a loading flag and a `while` loop with `setTimeout` to yield to the event loop, preventing race conditions during WASM initialization [S1, unofficial].
*   **Memory Efficiency:** Memory is only freed and reallocated when the next power-of-2 capacity exceeds the current `allocatedVertexCount`, preventing frequent reallocations for incremental vertex count changes [S1, unofficial].
*   **Zero Vertex Count:** The logarithm in the capacity formula is undefined for zero splats; the implementation must guard against this and default to a minimum capacity of 1 [G].

## Operating characteristics
*   **Time Complexity:** Allocation is $O(1)$ amortized due to power-of-2 growth [S1, unofficial]. Copying is $O(N)$ where $N$ is the number of vertices [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the WASM heap buffers [S1, unofficial].
*   **Strengths:** Efficient binary packing for WASM/GPU interfaces; avoids frequent reallocations [S1, unofficial].
*   **Limitations:** Requires WebAssembly environment; power-of-2 allocation may waste memory if $N$ is not close to a power of 2 [S1, unofficial].
*   **When to use:** When rendering 3D Gaussian Splatting in a browser using WebAssembly [S1, unofficial].

## Background
WASM Data Packing is part of the `gsplat.js` library, an unofficial implementation of 3D Gaussian Splatting for the web [S1, unofficial]. It addresses the need to efficiently transfer Gaussian attributes from JavaScript to WebAssembly for rendering [S1, unofficial].

## Sources
[S1] huggingface/gsplat.js, https://github.com/huggingface/gsplat.js, fetched 2026-10-27 (unofficial)
