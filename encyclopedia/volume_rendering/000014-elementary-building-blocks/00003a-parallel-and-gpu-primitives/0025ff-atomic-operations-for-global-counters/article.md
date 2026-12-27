# Atomic Operations for Global Counters

Also called: atomicAdd, atomic operations

## Overview
Atomic operations for global counters provide a mechanism to safely write to global memory from multiple GPU threads simultaneously, avoiding race conditions (collisions) [S1, unofficial]. This method solves the problem of concurrent access to shared state by using hardware-supported read-modify-write primitives, allowing threads to obtain unique indices or update counters without explicit locking [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A global memory buffer containing a counter (typically `uint`) initialized to zero, and a target array buffer for storing results [S1, unofficial].
*   **Output:** The counter is incremented by the number of active threads, and the target array is populated with unique indices returned by the atomic operation [S1, unofficial].

**Data Structures:**
*   **Count Buffer:** A `std430` storage buffer binding 0 containing a single `uint` variable named `count` [S1, unofficial].
*   **Array Buffer:** A `std430` storage buffer binding 1 containing a dynamic `uint` array named `array` [S1, unofficial].

**Parameters:**
*   **local_size_x:** The number of threads per workgroup. A typical value used in examples is 64 [S1, unofficial].

**Steps:**
1.  Initialize the global counter buffer to 0 on the host or via a clear operation [S1, unofficial].
2.  In the compute shader, each thread reads its global ID from the built-in variable `gl_GlobalInvocationID.x` [S1, unofficial].
3.  Invoke `atomicAdd(count, 1)` on the counter buffer. This operation atomically increments the value and returns the pre-increment value [S1, unofficial].
4.  The returned value serves as a unique index for the calling thread [S1, unofficial].
5.  Store the returned index into the global array at the thread's global ID position: `array[gid] = index` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute shader logic for atomic counter indexing
def compute_shader():
    # Built-in: returns the x-coordinate of the global invocation ID
    gid = gl_GlobalInvocationID.x
    
    # Atomically increment the global counter and return the pre-increment value
    # atomic_add is a standard hardware read-modify-write primitive
    index = atomic_add(count, 1)
    
    # Store the unique index in the output array at the thread's global ID
    array[gid] = index

# Conditional packing variant
def compute_shader_conditional():
    gid = gl_GlobalInvocationID.x
    value = gid * gid
    if value % 100 == 0:
        index = atomic_add(count, 1)
        array[index] = value

# Standard host-side setup operations (defined for completeness)
def allocate_buffer(size, dtype):
    # Allocates a contiguous memory block of the specified size and type
    return Buffer(size=size, dtype=dtype)

def dispatch_compute_shader(shader, local_size_x, group_x):
    # Launches the shader with the specified workgroup size and dispatch count
    pass
```

**Conditional Packing:**
For scenarios where only specific threads should contribute (e.g., conditional packing), the thread checks a condition before calling `atomicAdd` [S1, unofficial].
1.  Compute a value (e.g., `value = gid * gid`) [S1, unofficial].
2.  Check a condition (e.g., `value % 100 == 0`) [S1, unofficial].
3.  If true, call `atomicAdd(count, 1)` to get a unique index [S1, unofficial].
4.  Store the value at `array[index]` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Race Conditions:** Using non-atomic increment (e.g., `count++`) on global memory results in incorrect counts due to race conditions [S1, unofficial].
*   **Ordering:** The order of indices returned by `atomicAdd` is not guaranteed to be sorted, even if it appears sorted in small, single-workgroup examples [S1, unofficial].
*   **Buffer Size:** The target array must be sized to accommodate the maximum possible number of successful atomic operations to avoid out-of-bounds writes [G].

## Subtopics

### [Thread-Safe Circular Buffer for Brick Allocation](4567-thread-safe-circular-buffer-for-brick-allocation.md)
A thread-safe mechanism for allocating and recycling brick indices on the CPU side using a circular buffer with atomic head and tail pointers. It prevents cache false sharing during concurrent recycling by stepping through the buffer with a prime stride. It sets itself apart from standard circular buffers by using a prime-stepped recycling stride to mitigate false sharing, a critical optimization for CPU cache performance.

### [Atomic Operation Variants](5912-atomic-operation-variants.md)
Atomic Operation Variants provide hardware-supported read-modify-write operations on global memory to avoid race conditions without explicit locking. This family extends the base atomic write primitive with arithmetic, logical, and conditional updates, differing from sibling techniques like [Thread-Safe Circular Buffer for Brick Allocation](4567-thread-safe-circular-buffer-for-brick-allocation.md) by operating directly on scalar or vector memory locations rather than managing buffer indices.

### Atomic Compare-and-Swap
Uses atomic compare-and-swap to handle concurrent writes to the same voxel [S2, unofficial]. It takes a pointer to the data, an expected value, and a new value [S2, unofficial]. The write only occurs if the actual data matches the expected value [S2, unofficial]. The return value is checked against the assumed value to determine if the write was successful [S2, unofficial].

### Atomic Bit Setter
A device function to set a specific bit in a global memory array of unsigned integers using atomic OR operations [S3, unofficial].
1.  Calculate integer array index: `size_t int_location = index / 32` [S3, unofficial].
2.  Calculate bit position (Right-to-Left counting): `unsigned int bit_pos = 31 - (index % 32)` [S3, unofficial].
3.  Create mask: `unsigned int mask = 1 << bit_pos` [S3, unofficial].
4.  Perform atomic OR: `atomicOr(&(voxel_table[int_location]), mask)` [S3, unofficial].
Pitfall: Bit ordering counts Right-to-Left (31 down to 0) while array indices are Left-to-Right, handled by `31 - (index % 32)` [S3, unofficial]. An alternative buffered approach exists but performs a single atomic OR per 32-bit word, whereas the active `setBit` performs an atomic OR for every bit, which is simpler but potentially slower due to atomic overhead [S3, unofficial].

### Atomic Scatter-Reduction
Handles builtin operations like scatter operations and atomic scatter-reductions that mutate existing arrays [S4]. Read access or arithmetic involving variables marked as being affected by queued side effects triggers a kernel launch to materialize them [S4].

## Operating characteristics
*   **Time Complexity:** O(1) per atomic operation, but contention can lead to serialization and increased latency under high concurrency [G].
*   **Memory Complexity:** O(1) for the counter buffer, O(N) for the output array where N is the number of threads or potential writes [G].
*   **Performance:** Atomic operations can reduce performance due to serialization and cache coherency traffic [S2, unofficial].
*   **Strengths:** Simple to implement, guarantees correctness without complex synchronization logic, suitable for dynamic data structures where the number of elements is not known in advance [G].
*   **Limitations:** High contention can become a bottleneck. Order of operations is not guaranteed. Not suitable for operations requiring strict ordering or complex conditional logic beyond simple compare-and-swap [G].
*   **When to use:** When multiple threads need to append to a shared list or increment a counter without prior knowledge of the final size [G].
*   **When not to use:** When strict ordering is required, or when contention is extremely high (consider [Parallel Prefix Sum (Scan) Orchestration](2593-parallel-prefix-sum-scan-orchestration.md) or [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) instead) [G].

## Background
Atomic operations are a fundamental primitive in parallel computing, supported by modern GPU architectures (Vulkan Compute Shaders, CUDA, OpenCL) [G]. They are essential for implementing dynamic data structures, histograms, and concurrent lists in volume rendering and other graphics applications [G].

## Sources
[S1] 【WIP】GPUのatomic演算とsubgroup演算の練習帳(GLSL/OpenGL), https://zenn.dev/nishiki/articles/3db056030aaad1, fetched 2026-10-30 (unofficial)
[S2] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S3] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S4] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
