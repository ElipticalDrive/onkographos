# GPU-based Ray Shooting for Volumetric Mapping

Also called: GPU-Accelerated Ray Shooting for Probabilistic Volumetric Mapping, GPU-based ray shooting, RTX-based ray shooting

## Overview
This method accelerates the ray-shooting bottleneck in Probabilistic Volumetric Mapping (PVM) by mapping leaf-level octree voxels to Axis-Aligned Bounding Boxes (AABBs) and performing massively parallel ray shooting on an RTX GPU using the DirectX Raytracing (DXR) API [S1]. It replaces the CPU-based DDA ray-shooting procedure used in standard Octomap, which typically consumes about 90% of processing time [S1].

## How it works
**Inputs:**
*   `sensorOrigin`: 3D vector representing the camera/sensor position [S1].
*   `point_cloud`: Array of 3D points defining ray endpoints [S1].
*   `octree`: The current probabilistic volumetric map on the CPU, containing leaf-level voxels labeled as occupied, free, or unknown [S1].

**Outputs:**
*   `intersected_voxels`: A list of finest-resolution voxels labeled as occupied or free, which are read back to the CPU to update the octree [S1].

**Data Structures:**
1.  **AABB Set:** Each leaf-level voxel in the octree is converted to an individual AABB [S1]. The AABB geometry (position and size) matches the voxel exactly [S1].
    *   **Unknown Voxels:** Voxels labeled "unknown" are also converted to AABBs [S1]. This ensures the AABBs fill the entire 3D workspace, preventing rays from passing through unrepresented space without intersection [S1].
2.  **BVH (Bounding Volume Hierarchy):** Built on the GPU from the AABB set [S1].
    *   **Bottom Level Acceleration Structure (BLAS):** Contains the geometric primitives (the AABBs) [S1].
    *   **Top Level Acceleration Structure (TLAS):** Contains transformation matrices and rendering materials (standard DXR requirement, though materials are unused in this specific logic) [S1].

**Parameters:**
*   **Finest Resolution Subdivision:** When an AABB larger than the finest resolution is intersected, it is subdivided into typically 16 finest-resolution voxels using DDA [S1].
*   **Ray Count:** Proportional to the point cloud size [S1]. In benchmarks, 320×240 rays (76,800 rays) were used per view [S1].
*   **Octree Depth:** Maximum depth of 16 in benchmarks, corresponding to 25K–34K leaf-level voxels [S1].

**Algorithm Steps:**
1.  **Preprocessing (CPU):** Scan the environment to generate a point cloud [S1]. Convert all leaf-level voxels (occupied, free, unknown) from the octree into individual AABBs [S1].
2.  **Upload and Build (GPU):** Upload the set of AABBs to the GPU [S1]. The RTX GPU builds the BVH of these AABBs [S1].
3.  **Ray Generation (GPU):** In the Ray Generation Shader, set up rays [S1]. Each ray starts at `sensorOrigin` and ends at a point in the point cloud [S1]. The ray length is set to the distance from the sensor origin to the point cloud point [S1].
4.  **Ray Shooting (GPU):** Execute massively parallel ray shooting [S1]. Rays traverse the BVH [S1]. If a ray hits an AABB within its extent, the Intersection Shader is executed [S1]. If the intersected AABB size is greater than the finest resolution voxel size, subdivide the subspace traversed by the ray into finest resolution voxels (typically 16) using DDA [S1]. For all newly generated finest resolution voxels: if the voxel includes the ray's end point, set it as **occupied** [S1]; else if the ray passed through the voxel, set it as **free** [S1]. If ray-AABB intersection no longer occurs, the Miss Shader is executed to terminate the ray shooting (the Closest Hit Shader is not used) [S1].
5.  **Readback (GPU to CPU):** Read back the intersected voxel data from the GPU to the CPU [S1].
6.  **Update (CPU):** Update the octree with the new occupancy information [S1]. Merge leaf-level nodes with the same occupancy and promote them to higher-level nodes using Octomap [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
OCCUPIED = 1
FREE = 0

# Helper: Standard DXR BLAS/TLAS build (conceptual)
def build_blas(aabb_list):
    # Constructs bottom-level acceleration structure from AABB primitives
    return {"type": "BLAS", "primitives": aabb_list}

def build_tlas(blas, transforms):
    # Constructs top-level acceleration structure with instance transforms
    return {"type": "TLAS", "blas": blas, "transforms": transforms}

# Helper: BVH traversal (conceptual DXR ray query)
def traverse_bvh(origin, direction, max_t, tlas):
    # Returns hit AABB and distance t, or None if miss
    # Standard BVH traversal logic abstracted for DXR
    pass

# Helper: DDA subdivision
def subdivide_aabb_dda(aabb, origin, direction, max_t):
    # Generates finest-resolution voxels along ray path within aabb
    # DDA implementation details not provided in sources [G]
    voxels = []
    # Standard DDA step through grid cells
    return voxels

def gpu_ray_shooting(sensorOrigin, point_cloud, aabb_list, finest_resolution_size):
    # 1. Build acceleration structures on GPU
    blas = build_blas(aabb_list)
    tlas = build_tlas(blas, [None] * len(aabb_list)) # Identity transforms assumed

    intersected_voxels = []

    # 2. Ray Generation & Shooting (massively parallel)
    for point in point_cloud:
        ray_origin = sensorOrigin
        ray_direction = (point - ray_origin) / length(point - ray_origin)
        ray_length = length(point - ray_origin)
        ray_end_point = ray_origin + ray_direction * ray_length

        # 3. BVH Traversal
        hit = traverse_bvh(ray_origin, ray_direction, ray_length, tlas)

        if hit is not None:
            hit_aabb, hit_t = hit
            # 4. Intersection Shader Logic
            if hit_aabb.size > finest_resolution_size:
                # Subdivide into finest resolution voxels using DDA
                finest_voxels = subdivide_aabb_dda(hit_aabb, ray_origin, ray_direction, ray_length)
                for voxel in finest_voxels:
                    if voxel.contains(ray_end_point):
                        voxel.label = OCCUPIED
                    else:
                        voxel.label = FREE
                intersected_voxels.extend(finest_voxels)
            else:
                # AABB is already at finest resolution
                if hit_aabb.contains(ray_end_point):
                    hit_aabb.label = OCCUPIED
                else:
                    hit_aabb.label = FREE
                intersected_voxels.append(hit_aabb)
        # Miss Shader: No intersection -> ray terminates, no action needed

    return intersected_voxels
```

**Edge Cases and Pitfalls:**
*   **Unknown Space Handling:** Rays can pass anywhere in the space [S1]. If unknown voxels are not converted to AABBs, rays may pass through unrepresented subspace without being labeled [S1]. Including unknown voxels as AABBs ensures all traversed subspace is labeled [S1].
*   **Readback Bottleneck:** Reading back voxel data from GPU to CPU takes significantly longer than the ray shooting itself (e.g., 14.19 ms readback vs 1.42 ms shooting in View a) [S1]. This creates a bottleneck [S1]. The described implementation performs the octree update on the CPU after readback, though GPU-based maintenance is noted as a future possibility [S1].

## Operating characteristics
*   **Time Complexity:** The ray shooting performance is more than three orders of magnitude faster than the state-of-the-art Octomap CPU implementation [S1].
*   **Memory Complexity:** Requires storing the BVH (BLAS and TLAS) on the GPU [S1]. The size depends on the number of leaf-level voxels (25K–34K in benchmarks) [S1].
*   **Measured Performance:**
    *   **Hardware:** AMD Ryzen 7 3700X CPU, NVIDIA RTX 2080 GPU, 16GB RAM, Windows 10, DirectX DXR [S1].
    *   **Benchmark:** 77K points, 25K–34K adaptive voxel grids [S1].
    *   **View (a) Stats:** 25,515 voxels.
        *   CPU Ray Shooting: 886.83 ms [S1].
        *   GPU Ray Shooting: 1.42 ms [S1].
        *   BVH Build: 0.59 ms [S1].
        *   Readback: 14.19 ms [S1].
    *   With readback included, the GPU method is still two orders of magnitude faster than the CPU version [S1].
*   **Strengths:** Drastic improvement in ray shooting speed, enabling real-time or near-real-time PVM for autonomous robotics [S1].
*   **Limitations:** The octree is not maintained on the GPU; readback from GPU to CPU is a significant bottleneck (10x the shooting time) [S1].
*   **When to use:** Autonomous robotic navigational tasks requiring Probabilistic Volumetric Mapping where ray shooting is the bottleneck [S1].

## Background
Probabilistic Volumetric Mapping (PVM) represents a 3D environmental map for autonomous robotic navigational tasks [S1]. Octomap is a popular implementation using an octree structure [S1]. The main bottleneck in Octomap is the massive ray-shooting required to determine voxel occupancy, which takes up about 90% of processing time [S1]. This method was proposed by Heajung Min, Kyung Min Han, and Young J. Kim to leverage RTX GPUs and the DXR API to accelerate this process [S1]. The work was presented at ICRA 2021 [S1].

## Sources
[S1] Accelerating Probabilistic Volumetric Mapping using Ray-Tracing Graphics Hardware, https://doi.org/10.1109/icra48506.2021.9561068, fetched 2026-10-24
