# Dynamic Task Scheduling

Also called: Deferred Work Scheduling, Dynamic Ray-Task Scheduling, Job Scheduling (Tick Events), Scheduler Tick Events

## Overview
Dynamic Task Scheduling is a method for load balancing in distributed volume rendering and ray tracing by dynamically assigning computational units (such as subvolumes, flex-bricks, or ray segments) to processing nodes during execution [S1, unofficial][S2, unofficial]. It adapts to variable rendering costs by using queues and neighbor communication to redistribute work as rays progress, unlike static data distribution which pre-assigns fixed blocks [S1, unofficial]. In game engines, it defers workloads to future ticks using a scheduler API [S2, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** Volume dataset partitioned into cells and flex-blocks; active rays; neighbor node topology [S1, unofficial]. Scheduler instance; `Action` delegate; tick delay; job handles [S2, unofficial]. Task buffers and per-component free distances for compound KRS models [S3].
*   **Outputs:** Updated ray queues; ray contributions calculated per node [S1, unofficial]. Executed deferred actions and updated scene state [S2, unofficial]. Converged intersection points for deferred shading [S3].

### Data Structures
1.  **Ray Queue:** Holds pending rays for each cell [S1, unofficial].
2.  **Flex-Block Dependency Graph:** Represents spatial and logical dependencies between flex-blocks to determine traversal order [S1, unofficial].
3.  **Task Buffer:** Stores remaining ray segments for non-converged rays in GPU sphere tracing [S3].
4.  **Scheduler Class:** API object providing methods to register tick events and jobs [S2, unofficial].
5.  **Per-Component Free Distance Array:** Stores distance to next intersection for each ray component, paired with a small sorted index for minimum selection [S3].

### Steps
1.  Partition the volume into cells. Leaf nodes are cells containing a combination of empty space and tightly cropped subvolumes, or flex-blocks [S1, unofficial].
2.  Initialize a ray queue for each cell to hold pending rays [S1, unofficial].
3.  For each cell loaded into main memory, trace all rays in the corresponding ray queue through that cell's flex-blocks [S1, unofficial]. Space skipping is automated by advancing rays forward according to the data extents of each flex-block [S1, unofficial].
4.  When a spawned ray exits the current cell, determine the next cell it intersects [S1, unofficial]. Place the ray on the queue of that next cell [S1, unofficial].
5.  Communicate ray information to neighboring nodes if the next cell resides on a different node [S1, unofficial]. Use the flex-block dependency graph to determine the next neighbor to enter, as selected by the direction of the ray segment [S1, unofficial].
6.  Each node calculates the ray contributions for the portion of data assigned to it dynamically [S1, unofficial]. Repeat steps 3–5 until all rays converge or rendering completes.
7.  For engine deferred work: Access the `Scheduler` class via the world API [S2, unofficial]. Create a tick event by passing an `Action` delegate and a tick delay [S2, unofficial]. The scheduler executes the action after the specified number of ticks [S2, unofficial]. Alternatively, register a job handle with a function that processes every enqueued element per tick, supporting sequential and parallel execution [S2, unofficial].
8.  For GPU sphere tracing: Break ray evaluation into tasks, each evaluating a few sphere tracing iterations [S3]. If a ray converges, store the intersection point; otherwise, insert the remaining ray segment into a task buffer for the next turn [S3]. Repeat until all rays converge, then perform deferred shading [S3].
9.  For compound KRS models: Maintain multiple task buffers (one per component type), per-component free distances for every ray, and a small sorted index for faster minimum selection [S3]. Before every turn, choose the component with the minimal free distance for each ray [S3]. Insert a task into the respective buffer or store the intersection point if converged [S3]. Process all task buffers sequentially [S3]. When a task finishes, update the free distance and the index [S3].
10. For primary rays: Exploit coherence by performing the first few steps of sphere tracing at a lower resolution [S3]. Advance the current point on the ray only as far as the frustum of the low-res pixel is entirely covered by the unbounding sphere [S3].

### Parameters
*   **Tick Delay:** Integer number of ticks to wait before executing a deferred action [S2, unofficial].
*   **Task Size:** Number of sphere tracing iterations per task in GPU scheduling [S3].
*   **Flex-Block Size:** Determines the granularity of the subvolumes [S1, unofficial].

### Edge Cases and Pitfalls
*   Determining the optimum order in which cells are cached is NP-Complete, requiring heuristic approximations like the dependency graph [S1, unofficial].
*   It is not generally possible to create a schedule which fetches each cell only once, leading to potential redundant communication [S1, unofficial].
*   Varying convergence times in GPU sphere tracing cause thread divergence if rays are not broken into tasks [S3].
*   Region growing is skipped if a mask volume is provided during preprocessing, which may affect flex-block creation if the mask is inaccurate [S1, unofficial].

## Subtopics

### [Dynamic Work Assignment](16307-dynamic-work-assignment.md)
Dynamic work assignment is a parallel raycasting algorithm that redistributes computational tasks among processing nodes to achieve better load balancing compared to static assignment. It addresses idle resources caused by uneven tile lists and variable pixel traversal. Unlike static assignment, which suffers from load imbalance when block sizes are large or scene coverage varies, dynamic assignment adapts to the actual cost of rendering different regions. See [Dynamic Work Assignment](16307-dynamic-work-assignment.md).

### GPU Scheduling for KRS
A task-based GPU scheduling scheme designed to handle variable sphere tracing convergence times and compound Kernel-Reflection Sequence (KRS) models that use different distance evaluation code [S3]. It breaks ray evaluation into tasks, each evaluating a few sphere tracing iterations [S3]. If a ray converges, the intersection point is stored; otherwise, the remaining ray segment is inserted into a task buffer for the next turn [S3]. The process repeats until all rays converge, followed by deferred shading [S3]. For compound KRS models, it maintains multiple task buffers (one per component type), per-component free distances for every ray, and a small sorted index for minimum selection [S3]. Before each turn, the component with the minimal free distance is chosen for each ray [S3]. Primary rays exploit coherence by performing initial sphere tracing steps at a lower resolution, advancing the ray only as far as the low-res pixel frustum is covered by the unbounding sphere [S3].

## Operating characteristics
*   **Time Complexity:** Influenced by the NP-Complete nature of optimal cell caching, so heuristics are used [S1, unofficial]. In GPU scheduling, the number of steps varies heavily per ray, but task-based scheduling ensures that thread block execution time is not determined by the single most expensive ray, improving parallel efficiency [S3].
*   **Memory Complexity:** Requires storage for ray queues per cell [S1, unofficial] and task buffers for non-converged rays [S3].
*   **Strengths:** Adapts to variable scene complexity; handles irregular data distributions; reduces idle time in parallel systems [G].
*   **Limitations:** Overhead of queue management and inter-node communication; NP-Complete scheduling problem requires heuristic approximations; not generally possible to fetch each cell only once [S1, unofficial].
*   **When to Use:** When scene geometry or data density is highly irregular, causing static load balancing to fail; when using distributed systems with variable node performance [G].
*   **When Not to Use:** When data distribution is uniform and predictable; when communication overhead outweighs the benefits of dynamic rebalancing [G].

## Background
Dynamic Task Scheduling originated in distributed volume visualization and ray tracing for massive datasets [S1, unofficial]. The concept of using ray queues and flex-blocks for dynamic scheduling was detailed in research on massive data management for distributed volume visualization [S1, unofficial]. In game engines, deferred work scheduling (tick events and jobs) was implemented in the DigBuild engine to handle recurring and deferred workloads like physics and animations [S2, unofficial]. GPU scheduling for KRS was introduced to handle the variable convergence times of sphere tracing in procedural geometry generation [S3].

## Sources
[S1] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S2] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S3] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
