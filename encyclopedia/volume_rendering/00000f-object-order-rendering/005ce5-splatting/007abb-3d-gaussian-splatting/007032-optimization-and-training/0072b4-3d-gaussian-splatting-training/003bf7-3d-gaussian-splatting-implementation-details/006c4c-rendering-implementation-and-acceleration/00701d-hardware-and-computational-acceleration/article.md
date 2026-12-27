# Hardware and Computational Acceleration
## Overview
This family encompasses methods that optimize the rendering and training pipelines of 3D Gaussian Splatting (3DGS) to overcome hardware bottlenecks such as memory bandwidth, compute throughput, and GPU memory capacity [S1, unofficial][S4][S5, unofficial]. It addresses the problem of high computational cost and memory exhaustion in large-scale scenes by aligning software strategies with hardware characteristics, utilizing techniques like tiling, sorting, culling, and memory hierarchy management [S2, unofficial][S4]. It sets itself apart from generic optimization by explicitly targeting specific hardware constraints (e.g., Tensor Cores, CPU-GPU bandwidth) through architectural changes like roofline-based optimization, comparison-free sorting, distributed sharding, and lazy memory management [S1, unofficial][S4][S5, unofficial].

## Shared principles
All methods in this family operate on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. The core rendering operation involves projecting these 3D primitives to 2D screen space and performing alpha blending [G]. Acceleration relies on the shared mechanisms described in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G].

## Subtopics

### [RoofGS](9830-roofgs.md)
RoofGS is an end-to-end acceleration method for 3D Gaussian Splatting (3DGS) that optimizes the rendering pipeline by aligning software strategies with hardware bottlenecks identified via the Roofline model. It solves the problem of uncoordinated optimization where different stages of the pipeline are constrained by different resources (memory bandwidth vs. compute throughput). It sets itself apart from generic optimization by explicitly using the Roofline model to identify the "knee" point, applying memory-centric optimizations to bandwidth-limited stages and compute-centric optimizations to compute-intensive stages. See [RoofGS](9830-roofgs.md).

### [Tile-Based Comparison-Free Sorting](9991-tile-based-comparison-free-sorting.md)
Tile-Based Comparison-Free Sorting restricts depth sorting operations to individual tiles to avoid global synchronization, reduce hardware complexity, and achieve fixed latency per output. Unlike full-scene sorting which causes excess traffic and latency spikes, this method aligns with the front-to-back $\alpha$-blending requirement by using $\langle \text{tile-id}, \text{depth} \rangle$ as sorting keys. It is specifically designed for hardware accelerators where predictable scheduling and low power consumption are critical, such as in AR/VR applications. See [Tile-Based Comparison-Free Sorting](9991-tile-based-comparison-free-sorting.md).

### [Distributed Training and Sharding](15108-distributed-training-and-sharding.md)
Distributed Training and Sharding enables the training and rendering of 3D Gaussian Splatting (3DGS) models that exceed the memory capacity of a single GPU by partitioning Gaussian primitives, optimizer states, and rendering tasks across multiple GPUs. Unlike single-GPU methods, it solves the scalability bottleneck for city-scale or scientific datasets containing tens of millions of primitives. It sets itself apart from spatial block partitioning by using index-parity sharding to avoid cross-block visibility waste, redundant optimization, and final merge steps, while achieving near-linear scaling with minimal communication overhead. See [Distributed Training and Sharding](15108-distributed-training-and-sharding.md).

### [Cache-based Lazy Memory Management](17592-cache-based-lazy-memory-management.md)
Cache-based Lazy Memory Management (CLM) is a memory offloading system that enables 3D Gaussian Splatting (3DGS) training on single consumer-grade GPUs by exploiting the inherent sparsity of Gaussian access patterns. Unlike naive offloading strategies that load all Gaussians to the GPU or multi-GPU approaches that require specialized hardware, CLM keeps Gaussians in CPU memory and loads only the subset accessed by the current view, overlapping communication with computation to hide latency. See [Cache-based Lazy Memory Management](17592-cache-based-lazy-memory-management.md).

### [Cache-Less Memory (CLM)](17594-cache-less-memory-clm.md)
Cache-Less Memory (CLM) is a system design that enables the training and rendering of large or highly detailed 3D Gaussian Splatting scenes on a single consumer-grade GPU by offloading Gaussian parameters and optimizer computation to the CPU. It solves the problem of GPU memory exhaustion in large-scale scenes by leveraging sparsity and spatial locality to minimize GPU-CPU communication overhead. Unlike sibling methods that may rely on complex multi-GPU sharding or SSD-based tiering, CLM focuses on CPU-GPU data placement and microbatch pipelining to hide latency. See [Cache-Less Memory (CLM)](17594-cache-less-memory-clm.md).

### Optimization Strategy
- **step**: Optimize static Gaussians for the initial 3000 iterations as a warm-up phase. Jointly optimize both the Gaussians and the deformation field after the warm-up phase [S1, unofficial].
- **formula**: Total loss $L = L_{\text{color}} + \lambda_1 \cdot L_{\text{scales}}$, where $L_{\text{color}}$ is the color loss and $\lambda_1$ is a weighting factor [S1, unofficial].
- **parameter**: $\lambda_1$: Weight for the scale loss, set to 0.1. $\lambda_v$: Weight for another loss term (value 0.2), though its specific definition is not detailed in this excerpt [S1, unofficial].

### Background Color Optimization
- **definition**: Changing the default white background (RGB 1.0) to a gray value to improve training speed while maintaining rendering quality [S2, unofficial].
- **parameter**: Background value `bg`: The three same values for RGB background channels. Optimal range is $0.3 \le bg \le 0.5$ [S2, unofficial].
- **pitfall**: Changing the background must be balanced; while it improves speed, extreme values may negatively impact learning rate, training loss, and PSNR states [S2, unofficial].
- **number**: On the truck dataset with 500 training steps, setting $bg=0.4$ reduces pc time by approximately 21.85% compared to the default white background [S2, unofficial].

### Mobile-GS Rendering
- **definition**: A sorting-free rendering method that uses a transmittance proxy enriched with view-dependent modulation [S3, unofficial].
- **formula**: Pixel color $C = (1 - T) \sum_{i=1}^N \frac{c_i \alpha_i + T c_i b_g}{\sum_{i=1}^N \alpha_i w_i} + T c_i b_g$. Weight $w_i = \phi_i^2 + \frac{\phi_i}{d_i^2} + \exp\left(\frac{x_{max}}{d_i}\right)$. $T$ is transmittance, $c_i$ is color, $\alpha_i$ is opacity, $b_g$ is background color, $d_i$ is depth, $\phi_i$ is auxiliary feature from MLP, $x_{max}$ is a constant [S3, unofficial].
- **comparison**: Unlike SortFreeGS which uses Gaussian depth but not scale, Mobile-GS exploits both depth and scale attributes to compute importance weight, reflecting that farther Gaussians have lower contribution and larger Gaussians provide more meaningful evidence. Unlike GES which uses a two-stage rendering pipeline (depth image then filtering), Mobile-GS is single-stage and better suited for mobile deployment [S3, unofficial].

### GEMM-GS
- **definition**: An acceleration approach for 3D Gaussian Splatting that utilizes Tensor Cores on GPUs by reformulating the blending process into a GEMM-compatible form [S4].
- **step**: Transform the conventional 3DGS blending process into a GEMM-style formulation equivalently to leverage Tensor Cores. Develop a CUDA kernel implementing the transformed blending process, designed as a three-stage double-buffered pipeline with asynchronous memory copy to overlap computation and memory access [S4].
- **parameter**: Tile size: The 2D screen is divided into tiles, with $16 \times 16$ pixels mentioned as an example. Thread block size: Rendering a $16 \times 16$ tile is assigned to a thread block of 256 threads [S4].
- **layout**: Gaussian features computed in preprocessing include depth $d$ and RGB color $c$ [S4].
- **number**: GEMM-GS achieves an average 1.42× speedup over vanilla 3DGS implementation. GEMM-GS provides an additional 1.47× speedup when combined with existing acceleration approaches [S4].
- **comparison**: GEMM-GS is orthogonal to existing acceleration methods (compression-based or preprocessing-based), allowing it to provide additional speedup when combined with them [S4].

### Data Placement at Scale
- **definition**: Strategies to manage training storage of Gaussian parameters, gradients, optimizer arrays, and rasterization intermediates, especially when exceeding GPU capacity [S5, unofficial].
- **comparison**: gsplat reduces memory use through its CUDA and PyTorch implementation [S5, unofficial].

### Mixed Parallelism for 3DGS
- **step**: Distribute Gaussian transformation forward computations Gaussian-wise. Distribute Render Backward and Loss Backward computations pixel-wise, similar to Render Forward. Save independent states (transformed states, gradients, optimizer states, parameters) for each Gaussian on the GPU that contains their parameters. Manage activation states (significant Z-buffers, auxiliary buffers for sorting, loss intermediate activations) pixel-wise along with the image distribution. Perform densification (clone, split, prune) locally on the GPU that stores the Gaussians, as it is based on their independent variance [S6].

## Background
The Roofline model has been applied to identify specific hardware constraints, leading to targeted optimizations like [RoofGS](9830-roofgs.md). Sorting algorithms have been adapted for hardware efficiency, with comparison-free sorting proposed for low-latency applications [Tile-Based Comparison-Free Sorting](9991-tile-based-comparison-free-sorting.md). Distributed training methods like Grendel and sharding techniques address the scalability limits of single-GPU setups [S5, unofficial]. Memory management strategies, including [Cache-based Lazy Memory Management](17592-cache-based-lazy-memory-management.md) and [Cache-Less Memory (CLM)](17594-cache-less-memory-clm.md), have been developed to enable training on consumer-grade hardware by leveraging CPU-GPU communication overlap and spatial locality. Tensor Core utilization via GEMM-GS represents a shift towards leveraging modern GPU compute units [S4]. Mobile-GS targets edge devices with sorting-free rendering [S3, unofficial]. Background color optimization and mixed parallelism further refine training efficiency and scalability [S2, unofficial][S6].

## Sources
[S1] Alias-free 4D Gaussian Splatting, https://arxiv.org/abs/2511.18367v1, fetched 2026-10-26 (unofficial)
[S2] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)
[S3] Mobile-GS: Real-time Gaussian Splatting for Mobile Devices, https://doi.org/10.48550/arXiv.2603.11531, fetched 2026-10-29 (unofficial)
[S4] GEMM-GS: Accelerating 3D Gaussian Splatting on Tensor Cores with GEMM-Compatible Blending, https://doi.org/10.1145/3770743.3803899, fetched 2026-10-28
[S5] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S6] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
