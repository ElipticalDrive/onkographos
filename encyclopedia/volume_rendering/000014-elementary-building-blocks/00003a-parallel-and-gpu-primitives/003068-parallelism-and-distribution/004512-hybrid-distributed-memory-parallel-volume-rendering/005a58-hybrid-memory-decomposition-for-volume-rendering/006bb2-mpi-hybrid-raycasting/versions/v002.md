# MPI-hybrid Raycasting

## Overview
MPI-hybrid raycasting is a parallel volume rendering approach where each MPI process element (PE) aggregates $1 \times 2 \times 3$ cubic blocks into larger rectangular blocks and launches six raycasting threads to process them, sharing memory among threads [S1, S2]. It solves the problem of diminishing returns and high communication costs in pure MPI implementations by reducing the number of MPI participants and optimizing block geometry for raycasting efficiency [S1, S2].
## How it works
**Inputs:** Distributed volume dataset decomposed into blocks, camera parameters, transfer function, and rendering target [S2].
**Outputs:** Final composited image [S2].
**Data Structures:**
- **Block Geometry:** The volume is decomposed into rectangular blocks formed by aggregating $1 \times 2 \times 3$ cubic blocks, which are longest in the z-direction [S1, S2].
- **Thread Pool:** Each MPI PE launches six raycasting threads [S1, S2].
**Steps:**
1. **Decomposition:** The volume is partitioned into rectangular blocks using the $1 \times 2 \times 3$ aggregation scheme [S1, S2].
2. **Data Distribution:** Each MPI PE obtains its assigned data block, which requires less exchange and storage of ghost data by roughly $40\%$ across all concurrencies compared to perfectly cubic distributed blocks [S2].
3. **Thread Launch:** Each MPI PE launches six raycasting threads [S1, S2].
4. **Ray Tracing (Per Thread):** Each thread independently processes its assigned rays [S2]. For each ray, the thread tests for intersections along the data block's bounding box [S2]. If a hit occurs, it integrates the ray by sampling data values at a fixed interval along the ray [S2]. The method uses trilinear interpolation for data sampling and a Phong-style shader [S2]. It applies a transfer function to the sampled values and aggregates the resulting color and opacity in a fragment for that ray's image position [S2].
5. **Synchronization:** The final raycasting time is essentially the runtime of the thread that takes the most integration steps [S2].
6. **Compositing:** Results from all threads and PEs are composited to form the final image [S2].
**Formulas:**
- The exact mathematical formulations for ray sampling, transfer function evaluation, and front-to-back compositing are not given in the sources [S2].
**Parameters:**
- **Aggregation Factor:** $1 \times 2 \times 3$ cubic blocks [S1, S2].
- **Threads per PE:** 6 [S1, S2].
- **Interpolation:** Trilinear [S2].
- **Shader:** Phong-style [S2].
**Edge Cases and Pitfalls:**
- **Performance Scaling Limit:** Scaling is limited by the maximum number of ray integration steps, which is determined by the interaction of decomposition geometry and camera direction [S1, S2].
- **Concurrency Dependency:** At lower concurrencies, MPI-hybrid outperforms MPI-only by as much as $11\%$ [S1, S2]. At higher concurrencies, the trend flips, and MPI-only outperforms MPI-hybrid by $10\%$ [S1, S2].
- **Ideal Scaling:** Identical scaling to MPI-only is expected if an eight-core system with a $2 \times 2 \times 2$ aggregation factor were used [S1].
## Subtopics

### [Hybrid Parallel Volume Rendering](21181-hybrid-parallel-volume-rendering.md)
A parallel programming model that combines distributed-memory parallelism (MPI) for inter-node communication with shared-memory parallelism (threads) for intra-node computation. It solves the problem of diminishing returns and high communication costs associated with extreme concurrency in pure MPI implementations by reducing the number of MPI participants. Unlike pure MPI approaches where raycasting runs serially on each task, this method multi-threads the raycasting step within each task, significantly improving performance, reducing memory footprint, and lowering communication bandwidth requirements.

## Operating characteristics
- **Time Complexity:** The raycasting phase scales nearly linearly because it involves no inter-processor communication [S2].
- **Memory Complexity:** Requires less exchange and storage of ghost data by roughly $40\%$ across all concurrencies compared to perfectly cubic distributed blocks [S2].
- **Measured Performance:** Linear scaling up to 216,000 cores for the raycasting phase with MPI-only [S1, S2]. At lower concurrencies, MPI-hybrid outperforms MPI-only by as much as $11\%$ [S1, S2]. At higher concurrencies, MPI-only outperforms MPI-hybrid by $10\%$ [S1, S2]. At 216,000 cores, raycasting is less than $20\%$ of the total runtime [S2]. MPI-hybrid is over $50\%$ faster than MPI-only at 216,000 cores due to gains in the compositing phase [S2].
- **Strengths:** Reduced ghost data storage and exchange, better performance at lower concurrencies, lower memory footprint [S1, S2].
- **Limitations:** Performance scaling limited by ray integration steps due to geometry/camera interaction, potential underperformance at high concurrencies compared to pure MPI [S1, S2].
- **When to Use:** When running on systems with moderate concurrency where communication overhead is significant, or when memory bandwidth for ghost data is a bottleneck [S2].
- **When Not to Use:** At very high concurrencies where pure MPI may outperform, or when the camera direction interacts poorly with the $1 \times 2 \times 3$ geometry [S1, S2].
## Background
- **Origin:** Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems [S1, S2].
- **History:** Developed to address the limitations of pure MPI volume rendering, specifically the high communication costs and diminishing returns at extreme concurrency [S1, S2]. The method leverages the hybrid memory decomposition strategy to optimize block geometry for raycasting efficiency [S1, S2].
- **Usage:** Used in large-scale scientific visualization on multi-core systems, particularly where distributed memory parallelism is combined with shared-memory threading for improved performance [S1, S2].
## Sources
[S1] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014417/?q=scientific volume visualization, fetched 2026-10-28
[S2] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014428/?q=scientific volume visualization, fetched 2026-10-28
