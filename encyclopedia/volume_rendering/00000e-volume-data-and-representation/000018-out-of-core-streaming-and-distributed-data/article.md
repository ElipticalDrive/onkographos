# Out-of-core, streaming and distributed data


## Overview
This family addresses the rendering of volumetric datasets that exceed the capacity of a single machine's memory or computational resources by partitioning data across storage hierarchies, networked clusters, or time [S1, unofficial]. It solves the bottleneck where static in-core representations fail for massive scientific or medical volumes, enabling interactive visualization of data ranging from gigabytes to petabytes [S2, 5624-distributed-computing-and-load-balancing.md, unofficial]. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which optimizes fit within available RAM, or [Compression](4-compression.md) which reduces size but often requires full loading, these methods manage data residency dynamically, streaming only the necessary subsets to the renderer [S1, 8806-kiln-out-of-core-volume-rendering.md, unofficial].

## Shared principles
All methods in this family share the mechanism of **Data Partitioning** and **Residency Management**. The continuous or discrete volume domain is divided into atomic units (bricks, sections, chunks, or tiles) that fit within a specific memory tier (VRAM, RAM, or disk) [S1, unofficial]. The system maintains a **Cache Hierarchy** where data is moved between tiers based on access patterns, typically using a **Replacement Policy** such as Least Recently Used (LRU) to evict unused pages [S1, unofficial]. To maintain performance, **Asynchronous I/O** is employed to hide latency during data fetching, and **Speculative Prefetching** may be used to anticipate user view changes [S1, unofficial]. For distributed variants, **Global State Consistency** is maintained across nodes to track data residency and avoid redundant network transfers [S1, unofficial]. [G]

## Subtopics

### [Sectioning](1636-sectioning.md)
Hardware-oriented technique for real-time ray-casting on single-chip architectures (e.g., VolumePro) by partitioning the volume into sequential sections to reduce on-chip FIFO buffer requirements. It trades memory bandwidth for reduced silicon area, re-reading boundary voxels to maintain interpolation continuity.

### [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md)
Divides volumes into fixed-size or adaptive subdomains (chunks/bricks) to enable out-of-core storage and parallel processing. It establishes a static spatial grid as the atomic unit for I/O and caching, distinct from view-dependent sectioning or network-focused distributed computing.

### [Distributed computing and load balancing](5624-distributed-computing-and-load-balancing.md)
Partitions data and workload across a cluster of processors to handle datasets exceeding single-node capacity. It focuses on network communication overhead, dynamic workload redistribution, and coordinating independent nodes to produce a globally consistent image.

### [Kiln Out-of-Core Volume Rendering](8806-kiln-out-of-core-volume-rendering.md)
A WebGPU-native system for streaming multi-gigabyte OME-Zarr datasets in the browser. It uses a bounded GPU residency cache with virtual-texture indirection to manage VRAM, allowing rendering of datasets larger than GPU memory without explicit user-side tiling.

### [Query-Driven Visualization](13743-query-driven-visualization.md)
Integrates database technologies to reduce data subsets via user-specified selection queries. It focuses on semantic reduction, loading only regions of interest identified by the query, rather than managing memory hierarchy alone.

### [Distributed Hierarchical Cache System](17162-distributed-hierarchical-cache-system.md)
A software-based Distributed Shared Memory (DSM) mechanism for out-of-core roaming on clusters. It implements a global cache spanning graphics memory, RAM, network, and disk, using fully dynamic memory states to allow volumes limited only by disk space.

### [Priority-Based Volume Dataset Rearrangement](18494-priority-based-volume-dataset-rearrangement.md)
Rearranges volume data from storage to enable progressive loading based on semantic importance. It decouples physical storage from logical priority, ensuring high-priority data (e.g., surfaces) loads first while background data loads in the background.

### [Streaming](20554-streaming.md)
Processes volume data as it becomes available, allowing visualization before the full dataset is loaded. It supports pull (request-driven) and push (event-driven) models to circumvent latency and memory bottlenecks of massive datasets.

### [Out-of-Core Sampling](22717-out-of-core-sampling.md)
A technique for training neural volume representations on datasets exceeding RAM. It maintains a buffer of randomly selected 3D blocks in RAM, asynchronously streaming data to support random access without page swapping, maximizing I/O bandwidth on random-access storage.

### Out-of-Core Array (OOCArray)
A templated class that manages large arrays by buffering data in memory and paging it to a temporary file, enabling out-of-core storage for datasets exceeding RAM [G]. It extends the backing file by seeking to `sizeof(Data) * sz` using `_fseeki64` (Windows) or `fseek` (Unix) [G]. Template parameters include `Data` (element type) and `BufferSize` (default 64) [G]. Pitfalls include lack of thread safety and potential race conditions or portability issues with `mktemp`/`_mktemp` and file path separators [G].

### Subvolume Updates
A technique allowing transfer of any subvolume (from single voxel to full volume) between host memory and Voxel Memory, enabling dynamic updates and partial loading [S4, unofficial]. Subvolumes can be updated in-between frames to achieve 4D animation effects or load sections of a larger supervolume piece-wise [S4, unofficial]. Subvolumes can have as little as one voxel on each edge [S4, unofficial].

### Generic Data Producer Model
A producer/consumer architecture where a generic data producer provides a request interface to obtain volumetric data based on position, size, and resolution, outputting to a specified memory zone [S5, unofficial]. Scene coordinates are defined between 0.0 and 1.0 on each axis [S5, unofficial]. The output memory zone can be a standard memory zone or an OpenGL buffer object for direct GPU transfer [S5, unofficial].

### Out-of-core Region Growing
An out-of-core region growing algorithm used to find a mask volume for segmentation of massive volumes (one or more orders of magnitude larger than free memory) [S6, unofficial]. It uses slab-projection slices and out-of-core bricking to create bricks of volumetric data along with a directed acyclic graph (DAG) of relative distance [S6, unofficial].

### 2D Sub-Tile Fetching
An index structure to quickly find all 2D image tiles comprising a z-slice in the final volume in $O(\log_2 N)$, reducing the problem of finding intersecting sub-tiles to a 2D problem [S7]. It computes 2D coordinates per sub-tile, traverses them in Morton order (z-order), and performs run-length encoding on the indices to exploit spatial coherence [S7]. Memory consumption is $O(\sqrt{k})$ for $k$ sub-tiles per tile [S7].

### In-Situ Visualization
Visualization that runs simultaneously to the ongoing simulation (e.g., on the same supercomputer or cluster) to reduce the amount of data that needs to be transferred and stored on disk [S8]. In-transit visualization accesses only "staging" nodes to hide disk storage latency from the main simulation [S8].

## Background
Out-of-core techniques originated from the need to render volumes larger than the available texture memory of graphics hardware [S1, unofficial]. Early implementations, such as those on the VolumePro ASIC, introduced hardware-oriented sectioning to fit within fixed silicon areas by off-loading intermediate compositing values to external memory [S1, S2, unofficial]. The concept evolved to include software-based distributed shared memory systems for clusters, allowing volumes limited only by disk space [S1, unofficial]. With the rise of massive scientific datasets (e.g., electron microscopy), streaming and query-driven methods were developed to handle data that cannot be fully loaded or indexed in memory [S1, unofficial]. Recent advancements include WebGPU-native systems like Kiln, which bring out-of-core rendering to the browser using virtual textures [S1, unofficial], and neural representation training methods that decouple spatial locality from sampling order [S1, unofficial].

## Sources
[S1] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S2] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S3] mkazhdan/IsoSurfaceExtraction, https://github.com/mkazhdan/IsoSurfaceExtraction, fetched 2026-10-27 (unofficial)
[S4] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S5] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S6] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S7] Interactive Volume Exploration of Petascale Microscopy Data Streams, https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
[S8] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
