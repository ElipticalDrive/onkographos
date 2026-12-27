# Dynamic Task Scheduling

Also called: Deferred Work Scheduling, Dynamic Ray-Task Scheduling, Job Scheduling (Tick Events), Scheduler Tick Events

## Overview
Dynamic Task Scheduling is a method for load balancing in distributed volume rendering and ray tracing by dynamically assigning computational units (such as subvolumes, flex-bricks, or ray segments) to processing nodes or threads during execution [S1, unofficial][S2, unofficial]. It solves the problem of load imbalance caused by uneven data distribution, variable pixel traversal costs, or irregular scene geometry, which static assignment methods fail to handle efficiently [S1, unofficial]. Unlike static data distribution, which pre-assigns fixed blocks of data to nodes, dynamic scheduling adapts to the actual cost of rendering different regions by using queues and neighbor communication to redistribute work as rays progress through the scene [S1, unofficial].

## How it works
The method operates differently depending on the context: distributed ray tracing of massive volumes [S1, unofficial] or deferred work scheduling in game engines [S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   For Ray Tracing: A volume dataset partitioned into cells and flex-blocks (tightly cropped subvolumes); a set of active rays; neighbor node information [S1, unofficial].
    *   For Engine Scheduling: A `Scheduler` instance; an `Action` delegate (the work to perform); a tick delay (integer); optional job handles [S2, unofficial].
*   **Outputs:**
    *   Rendered images or updated scene state; executed deferred actions [S1, unofficial][S2, unofficial].

### Data Structures
1.  **Ray Queue:** A data structure held by each node (or cell) that stores pending rays waiting to be processed for a specific portion of the volume [S1, unofficial].
2.  **Flex-Block Dependency Graph:** A graph representing the spatial and logical dependencies between flex-blocks (subvolumes) to determine traversal order [S1, unofficial].
3.  **Task Buffer:** A buffer storing remaining ray segments for rays that have not yet converged, used in GPU sphere tracing contexts [S3].
4.  **Scheduler Class:** An API object providing methods to register tick events and jobs [S2, unofficial].

### Steps

#### Context A: Distributed Ray Tracing with Flex-Blocks [S1, unofficial]
1.  **Initialization:** Partition the volume into cells. Each cell contains tightly cropped subvolumes called flex-blocks [S1, unofficial].
2.  **Ray Queue Population:** For each cell in main memory, populate the local ray queue with rays that intersect that cell [S1, unofficial].
3.  **Processing:**
    *   Select a cell to process.
    *   Trace all rays in the corresponding ray queue through the current cell's flex-blocks [S1, unofficial].
    *   Space skipping is automated by advancing rays forward according to the data extents of each flex-block [S1, unofficial].
4.  **Ray Propagation:**
    *   When a spawned ray exits the current cell, determine the next cell it intersects [S1, unofficial].
    *   Place the ray on the ray queue of that next cell [S1, unofficial].
    *   Communicate ray information to neighboring nodes if the next cell resides on a different node [S1, unofficial].
5.  **Neighbor Selection:** Use the flex-block dependency graph to determine the next neighbor to enter, selected by the direction of the ray segment [S1, unofficial].
6.  **Iteration:** Repeat steps 3-5 until all rays are converged or the rendering is complete. Each node calculates ray contributions for the portion of data assigned to it dynamically [S1, unofficial].

#### Context B: Engine Deferred Work Scheduling [S2, unofficial]
1.  **Access Scheduler:** Obtain the `Scheduler` class instance via the world API [S2, unofficial].
2.  **Define Action:** Create an `Action` delegate containing the code to be executed [S2, unofficial].
3.  **Register Tick Event:** Call the scheduler's method (e.g., `After(n).Tick += action`) passing the action and a tick delay `n` [S2, unofficial].
4.  **Execution:** The scheduler executes the action after the specified number of ticks have passed [S2, unofficial].
5.  **Job Scheduling (Alternative):** Register a job handle with a function [S2, unofficial]. The function is called with every element enqueued to the job in a given tick [S2, unofficial]. Supports sequential and parallel processing [S2, unofficial].

#### Context C: GPU Sphere Tracing for Compound KRS [S3]
1.  **Task Breakdown:** Break ray evaluation into tasks, where each task evaluates a few sphere tracing iterations [S3].
2.  **Convergence Check:**
    *   If the ray has converged (intersection found), store the intersection point [S3].
    *   If not converged, insert the remaining ray segment into a task buffer for the next turn [S3].
3.  **Compound Model Handling:**
    *   Maintain multiple task buffers, one for every component type in compound Kernel-Reflection Sequence (KRS) models [S3].
    *   Maintain per-component free distances for every ray and a small sorted index for faster minimum selection [S3].
4.  **Component Selection:** Before every turn, for every ray, choose the component with the minimal free distance [S3].
5.  **Task Insertion:** Insert a task into the respective buffer or store the intersection point if already converged [S3].
6.  **Processing:** Process all task buffers one after another [S3].
7.  **Update:** When a task is finished, update the free distance and the index [S3].
8.  **Primary Ray Optimization:** For primary rays, exploit coherence by performing the first few steps of sphere tracing at a lower resolution [S3]. Advance the current point on the ray only as far as the frustum of the low-res pixel is entirely covered by the unbounding sphere [S3].
9.  **Shading:** Repeat steps 2-7 until all rays are converged, then perform shading for all intersection points in a deferred manner [S3].

### Parameters
*   **Tick Delay:** Integer number of ticks to wait before executing a deferred action [S2, unofficial].
*   **Task Size:** Number of sphere tracing iterations per task in GPU scheduling [S3].
*   **Flex-Block Size:** Determines the granularity of the subvolumes [S1, unofficial].

### Edge Cases and Pitfalls
*   **NP-Completeness:** Determining the optimum order in which cells are cached is NP-Complete [S1, unofficial]. Heuristics (like the dependency graph) are used instead of optimal solutions [S1, unofficial].
*   **Precision:** In GPU sphere tracing, varying convergence times can lead to thread divergence if not broken into tasks [S3].
*   **Boundary Conditions:** In distributed ray tracing, it is not generally possible to create a schedule which fetches each cell only once [S1, unofficial]. Over-fetching or redundant communication may occur [S1, unofficial].
*   **Empty Masks:** In data preprocessing, region growing is skipped if a mask volume is provided, which may affect the creation of flex-blocks if the mask is inaccurate [S1, unofficial].

## Subtopics

### [Dynamic Work Assignment](16307-dynamic-work-assignment.md)
Dynamic work assignment is a parallel raycasting algorithm that redistributes computational tasks among processing nodes to achieve better load balancing compared to static assignment, resulting in improved overall performance. It addresses the problem of idle resources caused by uneven tile lists and variable pixel traversal. Unlike static assignment, which suffers from load imbalance when block sizes are large or scene coverage varies, dynamic assignment adapts to the actual cost of rendering different regions. See [Dynamic Work Assignment](16307-dynamic-work-assignment.md).

### GPU Scheduling for KRS
A task-based GPU scheduling scheme designed to handle variable sphere tracing convergence times and compound Kernel-Reflection Sequence (KRS) models that use different distance evaluation code [S3]. It breaks ray evaluation into tasks, each evaluating a few sphere tracing iterations [S3]. If a ray converges, the intersection point is stored; otherwise, the remaining ray segment is inserted into a task buffer for the next turn [S3]. The process repeats until all rays converge, followed by deferred shading [S3]. For compound KRS models, it maintains multiple task buffers (one per component type), per-component free distances for every ray, and a small sorted index for minimum selection [S3]. Before each turn, the component with the minimal free distance is chosen for each ray [S3]. Primary rays exploit coherence by performing initial sphere tracing steps at a lower resolution, advancing the ray only as far as the low-res pixel frustum is covered by the unbounding sphere [S3].

## Operating characteristics
*   **Time Complexity:** In distributed ray tracing, the complexity is influenced by the NP-Complete nature of optimal cell caching, so heuristics are used [S1, unofficial]. In GPU scheduling, the number of steps varies heavily per ray, but task-based scheduling ensures that thread block execution time is not determined by the single most expensive ray, improving parallel efficiency [S3].
*   **Memory Complexity:** Requires storage for ray queues per cell [S1, unofficial] and task buffers for non-converged rays [S3].
*   **Performance:** Dynamic assignment improves overall performance by reducing idle resources caused by uneven tile lists and variable pixel traversal [S1, unofficial].
*   **Strengths:** Adapts to variable scene complexity; handles irregular data distributions; reduces idle time in parallel systems [G].
*   **Limitations:** Overhead of queue management and inter-node communication; NP-Complete scheduling problem requires heuristic approximations; not generally possible to fetch each cell only once [S1, unofficial].
*   **When to Use:** When scene geometry or data density is highly irregular, causing static load balancing to fail; when using distributed systems with variable node performance [G].
*   **When Not to Use:** When data distribution is uniform and predictable; when communication overhead outweighs the benefits of dynamic rebalancing [G].

## Background
Dynamic Task Scheduling originated in the context of distributed volume visualization and ray tracing for massive datasets [S1, unofficial]. It was developed to address the limitations of static data distribution, which failed to balance load effectively when dealing with large, complex volumes [S1, unofficial]. The concept of using ray queues and flex-blocks for dynamic scheduling was detailed in research on massive data management for distributed volume visualization [S1, unofficial]. In the context of game engines, deferred work scheduling (tick events and jobs) was implemented in the DigBuild engine to handle recurring and deferred workloads like physics and animations [S2, unofficial]. GPU scheduling for KRS was introduced to handle the variable convergence times of sphere tracing in procedural geometry generation [S3].

## Sources
[S1] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S2] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S3] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
