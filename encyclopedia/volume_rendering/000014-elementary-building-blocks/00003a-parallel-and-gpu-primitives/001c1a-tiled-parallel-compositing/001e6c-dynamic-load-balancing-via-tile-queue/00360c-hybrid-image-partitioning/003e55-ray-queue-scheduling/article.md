# Ray Queue Scheduling

Also called: Cell-Based Ray Queue, Dynamic Ray-Task Scheduling

## Overview
Ray Queue Scheduling is a hybrid load-balancing scheme for distributed ray tracing that dynamically updates task assignments within the local partition of each render node [S1, unofficial]. It addresses uneven computational loads by processing one cell at a time and routing rays to the queues of their next intersected cells [S1, unofficial]. It sets itself apart from static block assignment by dynamically queuing rays per cell and processing cells only when loaded into main memory, minimizing redundant voxel accesses [S1, unofficial]. The method builds on [Hybrid Image Partitioning](7675-hybrid-image-partitioning.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A distributed volumetric scene partitioned into flex-blocks (cells), an initial set of active rays, and local memory per render node [S1, unofficial].
*   **Output:** Completed ray traces and updated ray queues reflecting ray positions [S1, unofficial].

**Data Structures:**
*   **Flex-blocks:** Spatial subdivision units with defined data extents used for automated space skipping [S1, unofficial].
*   **Ray Queue:** A per-cell data structure holding pending rays [S1, unofficial].
*   **Cell Memory Status:** Tracks whether a cell is loaded into main memory, as rays are only traced when the cell is resident [S1, unofficial].

**Steps:**
1.  **Initialization:** Distribute the initial set of rays into the ray queues of the cells they first intersect [G].
2.  **Cell Selection:** Choose a cell to process using a greedy max-work approach [S1, unofficial].
3.  **Ray Traversal:** If the selected cell is in main memory, trace all rays in its queue through the cell [S1, unofficial]. Space skipping is automated using the flex-block's data extents [S1, unofficial].
4.  **Ray Propagation:** When a ray exits the current cell, determine the next cell it intersects and enqueue it there [S1, unofficial].
5.  **Queue Management:** If the current cell's queue is empty, return to Step 2 to select another cell [S1, unofficial].
6.  **Iteration:** Repeat until all rays complete or the rendering pass finishes [G].

**Pitfalls and Edge Cases:**
*   **Revisits:** The same cell may be revisited by a ray and its descendants any number of times [S1, unofficial].
*   **Delayed Generation:** Descendants may not be generated until the cell has been processed within another cell, complicating optimization [S1, unofficial].
*   **Scheduling Difficulty:** Optimizing ray traversal is difficult due to the dynamic and non-deterministic nature of ray generation and cell revisits [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_queue_scheduling(scene, initial_rays):
    # Initialize per-cell ray queues
    cell_queues = {cell: [] for cell in scene.cells}
    for ray in initial_rays:
        cell_queues[ray.start_cell].append(ray)

    while not all_rays_completed():
        # Greedy max-work selection
        target_cell = select_cell_greedy_max_work(cell_queues)

        # Process only if in main memory
        if is_in_main_memory(target_cell):
            while cell_queues[target_cell]:
                ray = cell_queues[target_cell].pop()
                trace_ray_through_cell(ray, target_cell)
                if ray.exits_cell():
                    next_cell = find_next_intersected_cell(ray)
                    cell_queues[next_cell].append(ray)
```

## Subtopics

### Pyramid Clipping Scheduling
A technique by Reinhard et al. that combines pyramid clipping with demand-driven scheduling of shadow ray tracing [S1, unofficial]. Each processor handles both data parallel and shadow ray tasks, with data parallel tasks given higher priority [S1, unofficial]. A pyramid is constructed around a bundle of rays and intersected with an octree subdivision of the volume to determine relevant cells [S1, unofficial]. Clusters of rays are gathered to improve coherence [S1, unofficial].

### [Dynamic Task Scheduling](9785-dynamic-task-scheduling.md)
Dynamic Task Scheduling is a load-balancing method for distributed volume rendering and ray tracing that dynamically assigns computational units (subvolumes, flex-bricks, or ray segments) to processing nodes or threads during execution. It solves load imbalance caused by uneven data distribution, variable pixel traversal costs, or irregular scene geometry, which static assignment methods fail to handle efficiently. Unlike static data distribution that pre-assigns fixed blocks, dynamic scheduling adapts to actual rendering costs by using queues and neighbor communication to redistribute work as rays progress. See [Dynamic Task Scheduling](9785-dynamic-task-scheduling.md).

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Not given in the sources.
*   **Memory:** Requires memory for per-cell ray queues and temporary storage of flex-blocks in main memory during processing [S1, unofficial].

**Performance and Scaling:**
*   **Measured performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Handles uneven computational loads in distributed environments [S1, unofficial].
*   **Limitations:** Optimization is difficult due to frequent cell revisits and delayed descendant generation [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Originating from research on distributed volume visualization, the method addresses load balancing challenges in distributed ray tracing systems [S1, unofficial]. It builds on flex-block partitioning and dynamic task scheduling to handle massive datasets like the Visible Korean data set [S1, unofficial]. The approach is part of a broader framework for volumetric ray tracing that includes global illumination effects [S1, unofficial].

## Sources
[S1] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
