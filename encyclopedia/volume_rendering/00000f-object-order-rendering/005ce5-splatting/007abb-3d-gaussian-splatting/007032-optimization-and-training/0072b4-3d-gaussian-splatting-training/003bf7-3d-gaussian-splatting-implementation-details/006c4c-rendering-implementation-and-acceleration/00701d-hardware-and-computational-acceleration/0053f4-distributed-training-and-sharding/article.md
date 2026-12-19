# Distributed Training and Sharding

Also called: Distributed 3D Gaussian Splatting, Multi-GPU 3DGS, Sharded Gaussian Optimization

## Overview
Distributed Training and Sharding addresses the single-GPU memory and compute bottlenecks that prevent the reconstruction of large-scale 3D Gaussian Splatting (3DGS) models, such as city-scale scenes or high-resolution scientific volumes, which exceed the capacity of a single accelerator [S1][S2, unofficial]. It solves this by partitioning the global set of $N$ 3D Gaussians and/or the rendering workload across multiple GPUs, enabling scalable optimization and rendering [S1][S2, unofficial]. What sets this family apart from its siblings is the specific strategy for managing data distribution and communication: while [RoofGS](9830-roofgs.md) focuses on roof-based acceleration and [Tile-Based Comparison-Free Sorting](9991-tile-based-comparison-free-sorting.md) optimizes the sorting step, distributed methods fundamentally restructure the training loop and data storage to fit within multi-GPU memory constraints, often requiring complex synchronization or communication patterns like all-to-all exchanges [S1][S2, unofficial].

## Shared principles
All methods in this family operate on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. The core rendering operation involves projecting these 3D primitives to 2D screen space and performing alpha blending [G]. Acceleration relies on the shared mechanisms described in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G].

## Subtopics

### [BlitzGS](15088-blitzgs.md)
BlitzGS is a distributed 3D Gaussian Splatting framework that accelerates city-scale reconstruction by reducing the active Gaussian workload at system, model, and view levels. It achieves near-order-of-magnitude training speedups over baselines like Momen.GS and CityGS-X while maintaining high reconstruction quality. Unlike spatial block partitioning, BlitzGS uses index parity sharding to avoid cross-block redundancy and imbalanced shards without requiring a final merge step.

### [GS-Cache Inference Framework](15588-gs-cache-inference-framework.md)
GS-Cache is a holistic rendering framework designed to support real-time rendering of large-scale 3D Gaussian Splatting (3DGS) models, specifically targeting city-level scenes. It achieves an average frame rate exceeding 72 FPS at binocular 2K resolution by employing a cache-centric de-redundancy pipeline and elastic parallel scheduling. Unlike native 3DGS or unstructured methods, GS-Cache specifically targets "Structured Gaussian derivation methods" (such as Scaffold-GS and Octree-GS) that use anchors to derive neural Gaussians, addressing the computational bottleneck of the Gaussian Derivation Stage. It sets itself apart by caching decoded Gaussian parameters across frames to eliminate inter-frame redundancy in the derivation stage, while leaving the rasterization stage uncached to preserve visual quality against occlusion changes.

### [Distributed 3D Gaussian Splatting](16979-distributed-3d-gaussian-splatting.md)
Distributed 3D Gaussian Splatting is a multi-GPU extension of the 3D Gaussian Splatting (3D-GS) pipeline designed for scientific visualization. It solves the problem of single-GPU memory limits that prevent the reconstruction of large-scale scientific datasets (e.g., >11.2M Gaussians) by distributing optimization across multiple GPUs. Unlike single-GPU methods, it shards the global point cloud and Gaussian parameters across workers, enabling scalable processing of high-resolution data that exceeds the capacity of a single accelerator.

### [Distributed Batched Rendering Loop](18495-distributed-batched-rendering-loop.md)
A distributed rendering pipeline that processes camera views in batches, divides workload across multiple GPUs, preprocesses 3D Gaussian Splatting data, performs all-to-all communication, renders, and aggregates results across ranks. It sets itself apart from single-GPU rendering by enabling high-resolution and large-scale 3D reconstruction tasks that exceed single GPU memory capacity, and from non-batched distributed systems by supporting batched training using multiple views to improve GPU utilization.

### [Online Image Rendering Placement](19195-online-image-rendering-placement.md)
Online Image Rendering Placement is a per-iteration optimization step in distributed 3D Gaussian Splatting training that assigns image patches to GPUs to minimize inter-node communication and balance computational load. Unlike offline graph partitioning which clusters both points and images for the entire dataset, this method dynamically determines rendering assignments for a small batch of images at each training iteration, adapting to the random selection of training views. It distinguishes itself from sibling methods by operating on image patches rather than whole images, enabling finer-grained load balancing and reduced communication overhead in large-scale distributed setups.

### [Grendel](19770-grendel.md)
Grendel is a distributed training system for 3D Gaussian Splatting that partitions parameters and parallelizes computation across multiple GPUs to overcome single-GPU memory constraints in high-resolution and large-scale reconstruction. It distinguishes itself by exploiting mixed parallelism (Gaussian-wise and pixel-wise) and spatial locality to handle dynamic, unbalanced workloads, while supporting batched training with multiple camera views to improve GPU utilization. Unlike systems that rely on dense weight sharding or divide-and-conquer cell partitioning, Grendel uses sparse all-to-all communication to transfer only relevant Gaussians and employs dynamic load balancing to maintain efficiency.

### LS-Gaussian Accelerator Architecture
- **Definition**: A hardware architecture co-designed with the LS-Gaussian algorithm to support workload-aware mapping, featuring a streaming pipeline that allows continuous processing across hardware modules without requiring global synchronization [S1].
- **Step**: The accelerator predicts the workload for each tile based on viewpoint transformation to enable more balanced parallel computation [S1].
- **Comparison**: Unlike naive assignment of tiles to rendering blocks which fails to achieve balanced load distribution, this architecture uses workload prediction to mitigate inter-block idling and intra-block bubbles [S1].

### Spatial Block Partitioning
- **Definition**: Divides the scene into fixed world-space spatial blocks (e.g., uniform grid). Each GPU is bound to a specific block and trains its Gaussians independently [S2, unofficial].
- **Step**: Construct a uniform grid (e.g., 4×5 or 5×6). Assign each block a boundary halo of neighboring Gaussians for cross-block consistency [S2, unofficial]. Train blocks independently across GPUs. During rendering, cameras near block boundaries trigger cross-block visibility overlap and boundary reassignment [S2, unofficial]. Spatial block partitioning requires a final single-GPU merge to assemble the full scene [S2, unofficial].
- **Pitfall**: Overlapping blocks re-optimize the same surfaces, wasting computation. In a 20-block split, 23.5M Gaussians are optimized but only 5.37M survive merge (77% discarded) [S2, unofficial]. Finer partitions increase redundancy and training time with negligible quality gain (<0.2 dB) [S2, unofficial].
- **Number**: On Building (1,920 cameras, 4 GPUs), 86.8% of cameras fall in ≥2 blocks for 20-block partition, and 95.5% for 30-block partition [S2, unofficial]. Wall-clock time for split/make-span/merge reaches 115.6–169.8 min vs 39 min for sharding [S2, unofficial].

### Primitive Sharding (Index-Parity Sharding)
- **Definition**: Distributes a single global Gaussian model across multiple GPUs by assigning Gaussians to ranks based on index parity [S2, unofficial]. Each GPU holds a balanced, scene-wide slice of the model [S2, unofficial].
- **Step**: Assign each Gaussian primitive to a GPU rank using index parity. During rendering, distribute each step through balanced tile allocation across GPUs [S2, unofficial]. Route projected Gaussians to tile owners via all-to-all communication [S2, unofficial]. Train using a single global camera stream [S2, unofficial]. Each camera enters training once per iteration with no cross-block duplication [S2, unofficial]. Only distributed cost is the all-to-all exchange inside each render step [S2, unofficial].
- **Number**: On a 4-GPU setup (Building scene, 1,920 cameras), communication cost for routing projected Gaussians to tile owners is 3–5 ms per iteration, staying under 7% of total iteration time [S2, unofficial].
- **Comparison**: Unlike spatial block partitioning, it eliminates boundary reassignment, cross-block visibility overlap, and the final single-GPU merge step [S2, unofficial]. Storage and per-step rendering remain evenly distributed as GPU count grows [S2, unofficial].

### Naive Offloading
- **Definition**: A CPU offloading strategy for 3DGS training that transfers all Gaussian attributes to CPU memory before rendering, using pinned memory and CPU Adam [S3].
- **Step**: Adopts pre-rendering frustum culling for efficient kernel computation. Trains each batch one image at a time with gradient accumulation to reduce activation memory usage [S3].

## Background
The need for distributed training in 3D Gaussian Splatting arises from the rapid growth of scene complexity in applications like autonomous driving and AR/VR, where single-GPU memory limits are insufficient [S1][S2, unofficial]. Early attempts like Spatial Block Partitioning suffered from significant redundancy due to boundary overlaps and merge costs [S2, unofficial]. Modern approaches like BlitzGS introduce more efficient sharding strategies (index-parity) and dynamic load balancing to scale to city-level scenes [S2, unofficial]. Inference-focused methods like [GS-Cache Inference Framework](15588-gs-cache-inference-framework.md) address the computational bottlenecks of structured Gaussian derivation in large-scale settings.

## Sources
[S1] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
[S2] BlitzGS: City-Scale Gaussian Splatting at Lightning Speed, https://doi.org/10.48550/arXiv.2605.13794, fetched 2026-10-29 (unofficial)
[S3] CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting, https://doi.org/10.1145/3779212.3790140, fetched 2026-10-31
