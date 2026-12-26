# NanoMap GPU-Accelerated Occupancy Mapping

Also called: GPU-Accelerated OpenVDB-Based Mapping, NanoMap, NanoMap GPU-Accelerated Mapping

## Overview
NanoMap is a probabilistic mapping solution that encodes dense point clouds into OpenVDB data structures by off-loading computationally expensive filtering and ray-casting operations to a CUDA-compatible GPU [S1]. It solves the bottleneck of processing tens to hundreds of thousands of points on CPUs, which lack sufficient thread counts for meaningful acceleration [S1]. Unlike CPU-based predecessors, NanoMap leverages the parallel compute strength of GPUs and the sparse, steep-branching nature of OpenVDB to provide significant speed advantages for real-time updates in dynamic environments [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A point cloud (set of 3D points), an agent/sensor pose, and sensor metadata (used for GPU memory allocation) [S1].
*   **Outputs:** An OpenVDB occupancy grid where cells traversed by rays are marked empty and end-points are marked occupied [S1].

**Data Structures:**
The core data structure is the OpenVDB grid, described as a configurable tree structure similar to B+ Trees [S1]. Key characteristics include:
*   **Steep Branching Factor:** Unlike octrees which have 8 children per node, OpenVDB uses a steep branching factor, limiting the maximum number of steps for lookup/insertion [S1].
*   **User-Programmable Depth:** The depth of the tree is configurable [S1].
*   **Caching:** The structure implements caching for spatially coherent lookups and insertions, allowing subsequent operations to reference the cache and find target locations in memory immediately [S1].
*   **GPU Variant:** The GPU implementation uses NanoVDB, a module developed to enable improved rendering and simulation of OpenVDB structures on CUDA GPUs [S1].
*   **Leaf Node Layout:** Leaf nodes default to 8 voxels on each side, resulting in 512 voxels per leaf node [S1].

**Numbered Steps:**
1.  **Initialization:** Allocate necessary memory for GPU interaction using the user-supplied sensor information [S1].
2.  **Loop:** While there exists an unprocessed point cloud, copy the cloud to GPU memory [S1].
3.  **Offset Calculation:** Calculate sensor offset from the current occupied leaf node and the offset of that leaf node from the origin of the grid [S1].
4.  **Leaf-Level Ray Casting:** Ray-cast the cloud in parallel on the GPU, noting each node a ray passes through [S1].
5.  **Node Indexing:** Index each active node (nodes with rays passing through) from 0 to the number of active leaf nodes and store its relative position to the origin in a buffer [S1].
6.  **Voxel Array Management:** Check if the size of voxel arrays is sufficient for the active nodes. If not, re-allocate voxel level arrays and zero them. If sufficient, zero the existing voxel arrays [S1].
7.  **Voxel-Level Ray Casting:** Ray-cast at the voxel level on the GPU, populating the voxel array according to sensor properties [S1].
8.  **Float-to-Byte Reduction:** Reduce the voxel array from a float (4 Byte) array to a single byte array [S1].
9.  **CPU Transfer:** Copy the voxel byte array and the leaf index array to CPU memory [S1].
10. **Grid Update:** Using the leaf index array and voxel byte array, update the occupancy grid on the CPU [S1].

**Formulas:**
*   **Float-to-Byte Scaling:** $v_{byte} = \text{clamp}(\text{round}(v_{float} \times 100), -128, 127)$ [S1].
*   **Update Range:** Each update is limited to $[-1.28, 1.27]$ per step [S1].
*   **Grid Capping:** Final occupancy grid values are capped between $-0.87$ and $1.5$ [S1].

**Parameters:**
*   **Leaf Node Size:** 8 voxels on each side, resulting in 512 voxels per leaf node [S1].
*   **Occupancy Grid Value Capping:** Values are capped between $-0.87$ and $1.5$ [S1].
*   **Filter Modes:** Four modes are available with varying CUDA architecture requirements, memory usage, precision, and data types [S1].

**Edge Cases and Pitfalls:**
*   **CPU Parallelism Limitation:** CPUs lack sufficient thread counts to meaningfully accelerate processing of dense point clouds with tens to hundreds of thousands of points [S1].
*   **High-Resolution Grids:** While octrees reduce memory usage, their 8-child node structure causes tree layers to grow large at high resolutions, making insertion and lookup costly [S1]. OpenVDB mitigates this with its steep branching factor [S1].
*   **Voxelisation Filter Memory Usage:** The optional voxelisation filter requires pre-allocation of an array encompassing the entirety of the information space of a given sensor, making it potentially unusable for long-range LIDAR sensors [S1].
*   **LIDAR Compatibility:** NanoMap currently only provides CPU-based processing for laser/LIDAR sensors because their sparseness and lower resolution cause performance gains from parallel processing to be lost due to overhead [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atomic_add(arr, idx, val):
    arr[idx] += val  # Represents CUDA atomic_add for parallel accuracy [S1]

def nano_map_update(point_cloud, sensor_pose, sensor_metadata):
    # Initialize: Allocate GPU and CPU memory based on sensor metadata [S1]
    gpu_context = allocate_gpu_context(sensor_metadata)
    cpu_context = allocate_cpu_context()
    leaf_voxels_per_side = 8  # Default configuration [S1]
    voxels_per_leaf = leaf_voxels_per_side ** 3  # 512 [S1]

    while point_cloud:
        # Copy cloud to GPU memory [S1]
        gpu_cloud = copy_to_gpu(point_cloud)

        # Calculate sensor offset from current occupied leaf node and leaf node offset from grid origin [S1]
        sensor_offset = calculate_sensor_offset(sensor_pose)
        leaf_origin_offset = calculate_leaf_origin_offset()

        # Ray-cast cloud in parallel on GPU, noting each node a ray passes through [S1]
        active_leaf_nodes = ray_cast_leaf_level(gpu_cloud, sensor_offset, leaf_origin_offset)

        # Index each active node from 0 to N and store relative position to origin in a buffer [S1]
        node_indices = [i for i, _ in enumerate(active_leaf_nodes)]
        node_relative_positions = [node.origin - grid_origin for node in active_leaf_nodes]

        # Check if voxel array size is sufficient for active nodes [S1]
        required_size = len(node_indices) * voxels_per_leaf
        if not has_voxel_array(required_size):
            voxel_buffer = allocate_float_array(required_size)
        else:
            voxel_buffer = get_existing_voxel_array()
        zero_array(voxel_buffer)

        # Ray-cast at voxel level on GPU, populating voxel array according to sensor properties [S1]
        for i, node in enumerate(active_leaf_nodes):
            node_idx = node_indices[i]
            node_offset = node_relative_positions[i]
            for ray in gpu_cloud:
                # Determine voxels traversed within this node [S1]
                for voxel in ray.traversed_voxels_in(node):
                    buffer_idx = node_idx * voxels_per_leaf + voxel.local_index
                    if ray.terminates_in(voxel):
                        update_value = sensor_metadata.log_odds_hit
                    else:
                        update_value = sensor_metadata.log_odds_miss
                    # Use CUDA atomic add for parallel accuracy [S1]
                    atomic_add(voxel_buffer, buffer_idx, update_value)

        # Reduce the voxel array from a float (4 Byte) array to a single byte array [S1]
        # Multiply float values by 100 to preserve two decimal places, then cap at -128 and 127 [S1]
        byte_buffer = []
        for val in voxel_buffer:
            scaled = val * 100
            capped = max(-128, min(127, int(scaled)))
            byte_buffer.append(capped)

        # Copy the voxel byte array and the leaf index array to CPU memory [S1]
        cpu_byte_buffer = copy_to_cpu(byte_buffer)
        cpu_node_indices = copy_to_cpu(node_indices)

        # Using the leaf index array and voxel byte array, update the occupancy grid on the CPU [S1]
        update_occupancy_grid_cpu(cpu_node_indices, cpu_byte_buffer, leaf_voxels_per_side)

        point_cloud = get_remaining_points(point_cloud)

    return vdb_grid

def update_occupancy_grid_cpu(node_indices, byte_buffer, leaf_voxels_per_side):
    # CPU-side voxel approach: Iterate over the input buffer and update the occupancy grid when encountering any non-zero values [S1]
    # CPU-side node approach: Probe the existing map at the leaf-node location. If no leaf node exists, insert the new node. If a node exists, replace its values with the new processed node values. Use Intel's Threaded Building Blocks for parallel population [S1]
    # Note: Full implementation details for CPU-side updates are not provided in the sources.
    pass
```

**Voxelisation Filter Modes:**
NanoMap provides a GPU-accelerated voxelisation filter that maps all points to their corresponding terminal voxel before ray-casting, then ray-casts only once per active voxel [S1]. Four modes are available:
*   **Mode 0:** CUDA Arch >2.x, Memory Usage 100%, Type Precise, Data Type `float`. Tracks average offset for all rays terminating within a voxel [S1].
*   **Mode 1:** CUDA Arch >6.x, Memory Usage 50%, Type Precise, Data Type `half2`. Tracks average offset for all rays terminating within a voxel [S1].
*   **Mode 2:** CUDA Arch >2.x, Memory Usage 25%, Type Simple, Data Type `int`. Counts number of rays terminating within a voxel and uses voxel center as termination point [S1].
*   **Mode 3:** CUDA Arch >2.x, Memory Usage 6.25%, Type Simple, Data Type `uint8_t`. Counts number of rays terminating within a voxel and uses voxel center as termination point [S1].

## Operating characteristics
*   **Performance:** Provides significant speed advantages compared to CPU-based solutions, leveraging the parallel compute strength of GPUs [S1]. Benchmarks were provided for both a laptop and a low-power single-board computer with an onboard GPU [S1].
*   **Hardware Requirements:** Requires a CUDA-compatible GPU [S1].
*   **Scalability:** Designed for dense sensors (Frustum Sensors) and real-time updates in dynamic environments where onboard computational bandwidth is limited [S1].
*   **Strengths:** Memory efficiency via sparse grid structure; fast CPU-side operations via OpenVDB; high parallel throughput on GPU; optimized for sensors with frustum view shapes like RGB-D and Stereo cameras [S1].
*   **Limitations:** Dependent on CUDA hardware availability; requires accurate pose estimation; voxelisation filter memory pre-allocation limits long-range sensor use; LIDAR sensors currently only supported via CPU processing due to sparseness overhead [S1].
*   **Time and Memory Complexity:** Not given in the sources.

## Background
NanoMap was proposed by Violet Walker, Fernando Vanegas, and Felipe Gonzalez from the Queensland University of Technology [S1]. It was published in *Remote Sensing* in 2022 [S1]. The project leverages OpenVDB, originally developed by Dreamworks Animation for improved performance during simulation and renders of particle systems [S1]. The GPU acceleration component utilizes NanoVDB and Nvidia’s CUDA architecture [S1]. It is used in the NanoMap library for robotic agents [S1].

## Sources
[S1] NanoMap: A GPU-Accelerated OpenVDB-Based Mapping and Simulation Package for Robotic Agents, https://doi.org/10.3390/rs14215463, fetched 2026-10-26
