# Single-kernel Octree Traversal

Also called: Iterative Octree Traversal in CUDA, Stack-based Ray Traversal

## Overview
Single-kernel octree traversal is a technique for traversing an octree for ray tracing by performing the entire traversal logic, including recursion simulation, within a single CUDA kernel execution per ray, rather than using multiple kernel launches for each recursion depth [S1, unofficial]. It is preferred over multi-kernel recursion because kernel invocation overhead is high [S1, unofficial]. Although single-kernel traversal may cause thread divergence due to the SIMD nature of GPUs, coherent rays in a warp traverse similarly, mitigating this issue [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin, ray direction, octree node data, and a maximum stack size parameter [S1, unofficial].
*   **Output:** Traversal results (e.g., hit node indices) stored in local or shared memory structures [S1, unofficial].

**Data Structures:**
*   **Traversal Stack:** A fixed-size array stored in local or shared memory [S1, unofficial].
    *   **Fields:** Node indices to be visited [G].
    *   **Size:** Manually defined maximum value because dynamic sizing is not possible in local/shared memory [S1, unofficial]. If too small, overflow occurs; if too large, memory is wasted [S1, unofficial].

**Steps:**
1.  **Kernel Launch:** Launch a single CUDA kernel where each thread represents a single ray [S1, unofficial]. A 2D grid and 2D block configuration is recommended to help with cache hits [S1, unofficial].
2.  **Initialization:** Initialize the traversal stack with the root node index [G].
3.  **Traversal Loop:** While the stack is not empty:
    a.  Pop the top node index from the stack [G].
    b.  If the node is a leaf, perform the leaf operation (e.g., ray-march or intersection test) [G].
    c.  If the node is internal, compute the child node indices intersected by the ray using explicit ray-box intersection [G].
    d.  Push the child node indices onto the stack in reverse order of traversal preference [G].
4.  **Termination:** The kernel completes when all rays have finished their traversal or hit a termination condition [G].

**Parameters:**
*   **Stack Size:** A manually defined maximum value for the traversal stack size [S1, unofficial]. Typical values depend on the octree depth and scene complexity, but must be chosen to balance memory waste and overflow risk [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Register Spilling:** If the kernel uses too many registers, the compiler spills variables to local memory (which is physically global memory), causing a significant performance penalty [S1, unofficial]. This is determined at compile time, not runtime [S1, unofficial].
*   **Silent Failure:** Exceeding register limits or program size limits can cause the kernel to fail silently without error messages, making debugging difficult [S1, unofficial].
*   **Memory Waste:** Using a fixed-size stack for all threads can lead to significant memory waste if the actual traversal depth varies greatly among rays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_kernel_octree_traversal(ray_origin, ray_direction, octree_nodes, max_stack_size):
    # Local memory stack [G]
    stack = [0] * max_stack_size
    stack_top = 0
    
    # Push root node index [G]
    stack[stack_top] = 0
    stack_top += 1
    
    while stack_top > 0:
        # Pop node [G]
        stack_top -= 1
        node_idx = stack[stack_top]
        node = octree_nodes[node_idx]
        
        # Explicit ray-box intersection (slab method) [G]
        # Fixes previous bug where undefined helpers caused premature None returns
        t_min = [(node.min_b[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
        t_max = [(node.max_b[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
        t_enter = max(min(t_min), min(t_max))
        t_exit = min(max(t_min), max(t_max))
        if t_enter > t_exit or t_exit <= 0:
            continue
            
        if node.is_leaf:
            return node_idx
            
        # Compute intersected children and push in reverse order [G]
        for child_idx in range(7, -1, -1):
            # Octree child bounding box calculation [G]
            half_size = [(node.max_b[i] - node.min_b[i]) / 2.0 for i in range(3)]
            child_min = [node.min_b[i] + ((child_idx >> i) & 1) * half_size[i] for i in range(3)]
            child_max = [child_min[i] + half_size[i] for i in range(3)]
            
            # Reuse intersection logic for child
            t_min_c = [(child_min[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
            t_max_c = [(child_max[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
            t_enter_c = max(min(t_min_c), min(t_max_c))
            t_exit_c = min(max(t_min_c), max(t_max_c))
            
            if t_enter_c <= t_exit_c and t_exit_c > 0:
                if stack_top < max_stack_size:
                    stack[stack_top] = child_idx
                    stack_top += 1
                else:
                    raise MemoryError("Stack overflow")
                    
    return None
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of nodes visited per ray [G]. The overhead of kernel invocation is eliminated compared to multi-kernel approaches [S1, unofficial].
*   **Memory Complexity:** O(D) per ray, where D is the maximum stack depth, stored in local or shared memory [S1, unofficial].
*   **Performance:** Kernel invocation overhead is high, making single-kernel traversal more efficient than multi-kernel recursion [S1, unofficial]. Thread divergence may occur, but coherent rays mitigate this [S1, unofficial].
*   **Strengths:** Reduced kernel launch overhead, better cache utilization with coherent rays [S1, unofficial].
*   **Limitations:** Risk of register spilling and silent failure if register limits are exceeded [S1, unofficial]. Fixed stack size can lead to memory waste or overflow [S1, unofficial].
*   **When to Use:** When kernel invocation overhead is a bottleneck and rays are coherent [S1, unofficial].
*   **When Not to Use:** When register pressure is high and cannot be managed, or when stack depth is highly variable and unpredictable [S1, unofficial].

## Background
The technique was discussed in the context of CUDA programming for raytracing on the NVIDIA Developer Forums in 2009 [S1, unofficial]. It was proposed as an alternative to multi-kernel recursion to avoid the high cost of kernel invocations [S1, unofficial]. References to related work include "GigaVoxels: Ray-Guided Streaming for Efficient and Detailed Voxel Rendering" [S1, unofficial].

## Sources
[S1] Best way of traversing an octree in CUDA? - CUDA Programming and Performance - NVIDIA Developer Forums, https://forums.developer.nvidia.com/t/best-way-of-traversing-an-octree-in-cuda/9179, fetched 2026-10-24 (unofficial)
