# Screen Parallel Rendering

Also called: Image domain subdivision, Image-space decomposition

## Overview
Screen Parallel Rendering is a parallelization strategy that splits the output image plane (viewport) into independent regions, rendering each region separately before assembling the final image [S1][S4, S5, unofficial]. It solves the problem of rendering large scenes or high-resolution images by exploiting parallelism in screen space, assigning tasks associated with specific screen regions to different processors [S3, S5, unofficial]. Unlike its sibling [Tile-Based Rasterization](5910-tile-based-rasterization.md), which focuses on the rasterization stage, Screen Parallel Rendering is a broader architectural pattern often implemented as a "sort-first" approach where primitives are distributed to processors based on their projected screen location [S6, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A scene (primitives or volume data), a camera view (projection matrix, viewport dimensions), and a set of $p$ processors/threads.
- Output: A composite image covering the full viewport.

**Data Structures:**
- **Viewport:** Defined by width $W$ and height $H$.
- **Tiles/Subscreens:** The viewport is divided into $p$ disjoint regions. In simple implementations, these are horizontal strips or rectangular blocks [S5, S6, unofficial].
- **Primitive List:** A list of scene primitives with their object-space coordinates [S6, unofficial].
- **Volume Data:** The voxel grid, which must be accessible to all processors in this scheme [S5, unofficial].

**Steps:**
1. **Screen Decomposition:** Divide the screen into $p$ subscreens or tiles [S5, S6, unofficial].
2. **Pre-transformation (Sort-First):** For each primitive, compute its screen-space coordinates [S6, unofficial]. Determine which tile each primitive falls into [S6, unofficial].
3. **Redistribution:** Assign primitives to the processors responsible for their respective tiles [S6, unofficial]. If a primitive overlaps multiple tile boundaries, it may be processed by more than one renderer [S6, unofficial].
4. **Task Assignment:** Assign tasks associated with each subscreen to processors. A cyclic assignment strategy can be used to statically balance processing workloads [S5, unofficial].
5. **Rendering:** Each processor renders its assigned region independently.
   - In ray-casting contexts, each processor casts rays for its subscreen [S5, unofficial].
   - In rasterization contexts, each processor rasterizes its assigned primitives [S6, unofficial].
   - Example implementation using atomic row counters for multi-threading:
     - Define `RENDERING_THREADS` (e.g., 8) [S2, unofficial].
     - Use an atomic counter `current_row` initialized to 0 [S2, unofficial].
     - Each thread loops `y` from `current_row` (atomically incremented) to `resolution[1]` [S2, unofficial].
     - For each `y`, loop `x` from 0 to `resolution[0]` [S2, unofficial].
     - Compute ray direction:
       $$rx = (x - \text{resolution}[0]/2) \times x\_factor$$
       $$ry = (y - \text{resolution}[1]/2) \times y\_factor$$
       $$rz = 1.0f$$
       where $x\_factor = \tan(\text{fov}) / (\text{resolution}[0] / 2)$ and $y\_factor = (\tan(\text{fov}) / (\text{resolution}[1] / 2)) \times (\text{resolution}[1] / \text{resolution}[0])$ [S2, unofficial].
     - Rotate ray using Rodrigues' rotation formula around the camera rotation vector [S2, unofficial].
     - Call volume ray-casting function with `ray_origin` and `ray_direction` [S2, unofficial].
     - Store result in buffer at index `y * resolution[0] + x` [S2, unofficial].
6. **Compositing/Assembly:** Paste the rendered portions together to form the final image [S4, unofficial]. In display wall setups, each screen is assigned to a different node, and images are displayed directly [S1].

**Parameters:**
- $p$: Number of processors/threads [S5, unofficial].
- `RENDERING_THREADS`: Number of threads, typically set to 8 in example implementations [S2, unofficial].
- `fov`: Field of view angle [S2, unofficial].
- `resolution`: Image dimensions $(W, H)$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Requirements:** Every processor needs to load the entire volume into memory, requiring large main memory [S5, unofficial]. This makes the approach infeasible for massive datasets where data cannot be replicated [S3, unofficial].
- **Load Balancing:** Primitives may cluster into specific regions, causing load balancing problems between renderers [S6, unofficial].
- **Boundary Overlap:** Primitives overlapping screen region boundaries may be processed by more than one renderer, potentially causing redundancy or artifacts if not handled [S6, unofficial].
- **Data Size:** Data sets are often too large for all data to be replicated and accessed by all compute entities [S3, unofficial].

## Subtopics

### [Screen-space Subdivision with Virtual Patches](22226-screen-space-subdivision-with-virtual-patches.md)
Divides the screen into small, disjoint 128x128-pixel regions (patches) processed by independent SIMD engines. It differs by using multiple small engines for flexible mapping and cost/performance trading, building on Screen Parallel Rendering.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels and primitives, assuming balanced load. However, load imbalance due to primitive clustering can degrade performance [S6, unofficial].
- **Memory Complexity:** $O(N)$ where $N$ is the size of the volume data, as every processor must store a copy of the entire volume [S5, unofficial]. This is a significant limitation for large datasets [S3, unofficial].
- **Strengths:**
  - Exploits frame-to-frame coherence well, as few primitives move between tiles from one frame to the next [S6, unofficial].
  - Simple to implement for small datasets [S5, unofficial].
  - Can use any rendering algorithm since each processor has all necessary information for its region [S6, unofficial].
- **Limitations:**
  - High memory consumption due to data replication [S5, unofficial].
  - Load balancing issues if primitives are not uniformly distributed [S6, unofficial].
  - Not suitable for large-scale datasets without data decomposition [S5, unofficial].
- **When to Use:** Small datasets, display walls, or scenarios where data replication is feasible and memory is not a constraint [S1][S5, unofficial].
- **When Not to Use:** Massive datasets that cannot fit in memory on each node [S3, S5, unofficial].

## Background
Screen Parallel Rendering is a foundational technique in parallel volume rendering, classified under image-space partitioning [S3, unofficial]. It is often implemented as a "sort-first" parallel rendering strategy, where primitives are sorted into screen regions during geometry preprocessing [S6, unofficial]. The Chromium System uses this approach to distribute rendering work to cluster nodes before transformation and lighting stages [S4, unofficial]. Early parallel schemes classified rendering into screen parallel and object parallel categories, with screen parallel rendering assigning subscreens to processors [S5, unofficial]. The technique is particularly relevant for multi-projector displays and cluster-based rendering [S4, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] rools/voxl, https://github.com/rools/voxl, fetched 2026-10-26 (unofficial)
[S3] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S4] Volume visualization of time-varying data using parallel, multiresolution and adaptive-resolution techniques, https://scholars.unh.edu/cgi/viewcontent.cgi?article=1245&context=thesis, fetched 2026-10-27 (unofficial)
[S5] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S6] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
