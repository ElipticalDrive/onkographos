# Indirect Dispatch Orchestration
Also called: IsoMesh Compute Pipeline Dispatch
## Overview
Orchestrates the sequential execution of GPU compute kernels for isosurface mesh generation, transitioning from direct dispatches to indirect dispatches for kernels that depend on dynamically computed vertex and triangle counts [S1, unofficial]. It differs from [Indirect Argument Preparation](10426-indirect-argument-preparation.md) by executing the dispatch sequence rather than preparing the arguments [G].
## How it works
**Inputs and Outputs:**
- Input: Atomic counters tracking vertex, triangle, and intermediate vertex counts, populated by preceding kernels [S1, unofficial].
- Output: Execution of seven kernel dispatches in a fixed sequence [S1, unofficial].
- Specific buffer layouts and argument structures are Not given in the sources [S1, unofficial].

**Data Structures:**
- `CounterBuffer`: Holds atomic counters for vertex, triangle, and intermediate vertex counts [S1, unofficial]. Layout details are Not given in the sources [S1, unofficial].
- `IndirectArgs`: Holds dispatch parameters (thread group counts) for indirect dispatches [G]. Layout details are Not given in the sources [S1, unofficial].

**Steps:**
1. Reset all append buffer counters to zero [S1, unofficial].
2. Dispatch the map kernel using thread group sizes derived from the compute shader instance [S1, unofficial].
3. Dispatch the vertex generation kernel [S1, unofficial].
4. Dispatch the vertex counting kernel using indirect dispatch with an offset pointing to the vertex count in the counter buffer [S1, unofficial].
5. Dispatch the triangle generation kernel using indirect dispatch with the same offset [S1, unofficial].
6. Dispatch the index buffer building kernel using indirect dispatch with an offset pointing to the triangle count [S1, unofficial].
7. Dispatch the intermediate vertex indexing kernel using indirect dispatch with an offset pointing to the intermediate vertex count [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def indirect_dispatch_orchestration(counter_buffer, map_groups, vertex_gen_groups,
                                    vertex_count_groups, triangle_count_groups,
                                    index_build_groups, intermediate_idx_groups):
    # Step 1: Reset all append buffer counters to zero
    counter_buffer.vertex_count = 0
    counter_buffer.triangle_count = 0
    counter_buffer.intermediate_vertex_count = 0

    # Step 2: Dispatch the map kernel using thread group sizes derived from the compute shader instance
    # Thread group derivation details not given in the sources [G].
    # Standard GPU direct compute dispatch
    # dispatch_compute(map_groups)

    # Step 3: Dispatch the vertex generation kernel
    # Standard GPU direct compute dispatch
    # dispatch_compute(vertex_gen_groups)

    # Step 4: Dispatch the vertex counting kernel using indirect dispatch with an offset pointing to the vertex count in the counter buffer
    vertex_groups_x = (counter_buffer.vertex_count + vertex_count_groups.x - 1) // vertex_count_groups.x if vertex_count_groups.x > 0 else 0
    indirect_args_vertex = [vertex_groups_x, 1, 1, 0]
    # Standard GPU indirect dispatch using indirect_args_vertex at the specified offset [G]
    # dispatch_indirect(indirect_args_vertex, offset=0)

    # Step 5: Dispatch the triangle generation kernel using indirect dispatch with the same offset
    triangle_groups_x = (counter_buffer.triangle_count + triangle_count_groups.x - 1) // triangle_count_groups.x if triangle_count_groups.x > 0 else 0
    indirect_args_triangle = [triangle_groups_x, 1, 1, 0]
    # Standard GPU indirect dispatch using indirect_args_triangle at the specified offset [G]
    # dispatch_indirect(indirect_args_triangle, offset=0)

    # Step 6: Dispatch the index buffer building kernel using indirect dispatch with an offset pointing to the triangle count
    index_groups_x = (counter_buffer.triangle_count + index_build_groups.x - 1) // index_build_groups.x if index_build_groups.x > 0 else 0
    indirect_args_index = [index_groups_x, 1, 1, 0]
    # Standard GPU indirect dispatch using indirect_args_index at the specified offset [G]
    # dispatch_indirect(indirect_args_index, offset=0)

    # Step 7: Dispatch the intermediate vertex indexing kernel using indirect dispatch with an offset pointing to the intermediate vertex count
    intermediate_groups_x = (counter_buffer.intermediate_vertex_count + intermediate_idx_groups.x - 1) // intermediate_idx_groups.x if intermediate_idx_groups.x > 0 else 0
    indirect_args_intermediate = [intermediate_groups_x, 1, 1, 0]
    # Standard GPU indirect dispatch using indirect_args_intermediate at the specified offset [G]
    # dispatch_indirect(indirect_args_intermediate, offset=0)
```

**Parameters:**
- Thread group sizes: Not given in the sources [S1, unofficial].
- Offsets: Point to the vertex count, triangle count, or intermediate vertex count in the counter buffer [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Not given in the sources [S1, unofficial].
- Boundary constraints: Not given in the sources [S1, unofficial].

## Subtopics

### [Build Setup & Indirect Dispatch Management](19874-build-setup-indirect-dispatch-management.md)
Configures indirect dispatch parameters after parallel volume building by clamping atomic counters to allocated limits. It differs from this method by focusing on boundary constraints rather than the dispatch sequence itself [G]. Choose it when enforcing allocated limits is required before dispatch submission.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Part of the IsoMesh project [S1, unofficial].

## Sources
[S1] EmmetOT/IsoMesh, https://github.com/EmmetOT/IsoMesh, fetched 2026-10-26 (unofficial)
