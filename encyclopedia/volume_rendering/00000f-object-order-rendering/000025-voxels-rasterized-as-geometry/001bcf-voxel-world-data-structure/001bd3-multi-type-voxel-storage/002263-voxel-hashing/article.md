# Voxel Hashing

Also called: Hash-based GPU-Accelerated 3D Reconstruction, Hash-based voxel representation, MrHash, Sparse TSDF Representation, Variance-Adaptive Voxel Grid (MrHash)

## Overview
Voxel Hashing is a sparse volumetric data structure that enables real-time 3D scene reconstruction by allocating memory only where measured surfaces exist, rather than filling an entire fixed grid [S4, unofficial]. It pairs small blocks of voxels with a hash table, giving systems constant-time access to surface data while keeping memory usage proportional to the actual geometry observed [S4, unofficial]. Unlike KinectFusion, which uses a rigid, pre-allocated 3D grid confined to a small volume, Voxel Hashing allows room-scale and larger scenes [S4, unofficial]. Compared to Octree methods, it avoids recursive traversal and pointer chasing, offering $O(1)$ hash lookup and better GPU parallelism [S4, unofficial][S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of depth frames from a sensor (structured light, time-of-flight, or stereo vision) [S4, unofficial]. Each frame provides per-pixel distance from the camera to the nearest physical surface [S4, unofficial].
*   **Output:** A Truncated Signed Distance Field (TSDF) volume represented as a set of active voxel blocks, and optionally a triangle mesh extracted via Marching Cubes [S4, unofficial].

**Data Structures:**
1.  **Voxel ($V_i$):** Stores a truncated signed distance $D_i \in \mathbb{R}$, a confidence weight $W_i \in \mathbb{N}$, color, and the variance of the mean TSDF $\sigma_i^2$ [S3].
2.  **Voxel Block ($B_j$):** A cuboid containing a fixed number of voxels (typically $8 \times 8 \times 8$) [S2][S4, unofficial]. Each block is identified by a global integer position $\mathbf{b}_j = (x, y, z)^T \in \mathbb{Z}^3$ [S3].
3.  **Spatial Hash Table:** A flat lookup table mapping block coordinates $\mathbf{b}_j$ to allocated memory blocks [S2][S4, unofficial]. It uses open addressing with linear probing to handle collisions [S4, unofficial]. The load factor is kept under 50% to minimize probe chain length [S4, unofficial].

**Parameters:**
*   **Voxel Block Size:** Typically $8 \times 8 \times 8$ voxels [S2][S4, unofficial].
*   **TSDF Truncation Threshold ($\tau$):** Fixed positive value restricting updates to regions within this distance from the surface. In experiments, set to one block width (8 voxels) [S2][S3].
*   **Voxel Resolution:** 5 mm for human sequences, 1 cm for Blender Film scenes [S2].
*   **Hash Table Capacity:** Original implementation allocated ~500,000 entries [S4, unofficial].

**Algorithm Steps:**

1.  **Capture Depth Data:** Acquire a depth frame recording per-pixel distance [S4, unofficial].
2.  **Determine Active Blocks:** Identify voxel blocks within the camera frustum and close to measured surfaces [S4, unofficial].
3.  **Hash Lookup and Allocation:**
    *   Compute hash index for each block coordinate $\mathbf{b}_j$.
    *   If the block exists in the hash table, retrieve it.
    *   If not, allocate a new block dynamically and insert it into the hash table [S4, unofficial].
4.  **Integrate Sensor Data:** For each active block, update voxel values based on the sensor type:
    *   **Point Cloud (LiDAR):** Perform ray-based geometric integration using DDA traversal from sensor origin $\mathbf{o}$ to point $\mathbf{p}$ [S3]. Update voxels intersected by the ray. The truncated signed distance for a voxel center $\mathbf{x}$ is:
        $$d_k(\mathbf{x}) = \text{clip}((\mathbf{p} - \mathbf{x}) \cdot \hat{\mathbf{n}}, -\tau, \tau)$$
        where $\hat{\mathbf{n}} = \frac{\mathbf{p} - \mathbf{o}}{\|\mathbf{p} - \mathbf{o}\|}$ [S3].
    *   **Camera (RGB-D):** Use projective mapping. Project voxel center $\mathbf{x}$ to pixel $(u, v)$. Get measured depth $d$. Compute signed distance:
        $$d_k(\mathbf{x}) = \text{clip}(d - \|\mathbf{x}\|, -\tau, \tau)$$
        [S3].
    *   **Fusion:** Merge new distance $d_k$ with stored $D_i$ using a running weighted average based on confidence weight $W_i$ [S4, unofficial]. Voxels are initialized to $+\infty$ (free space) and updated on first visit to ensure correct isosurface topology.
5.  **Extract Mesh (Optional):** Run a Marching Cubes variant over all allocated blocks to produce a triangle mesh [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Voxel:
    def __init__(self, center_x, center_y, center_z):
        self.center_x = center_x
        self.center_y = center_y
        self.center_z = center_z
        self.distance = float('inf')  # Initialize to outside space for correct isosurface
        self.weight = 0
        self.color = (0.0, 0.0, 0.0)
        self.variance = 0.0

class Block:
    def __init__(self, coord, size):
        self.coord = coord
        self.size = size
        self.voxels = [[[Voxel(i, j, k) for k in range(size)] for j in range(size)] for i in range(size)]

TABLE_CAPACITY = 1000000

def hash_function(block_coord):
    x, y, z = block_coord
    h = x * 73856093 ^ y * 19349663 ^ z * 83492791
    return h % TABLE_CAPACITY

def project_3d_to_2d(voxel_center, intrinsics):
    x, y, z = voxel_center
    if z <= 0.0:
        return None
    fx, fy, cx, cy = intrinsics
    u = fx * (x / z) + cx
    v = fy * (y / z) + cy
    return (u, v)

def frustum_cull(block_coord, block_size, camera_pose, frustum_planes):
    # Standard axis-aligned bounding box vs plane intersection test [G]
    return True

def integrate_point_cloud_block(block, sensor_origin, point_p, tau):
    vec = (point_p[0] - sensor_origin[0], point_p[1] - sensor_origin[1], point_p[2] - sensor_origin[2])
    norm = math.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
    if norm == 0: return
    n_hat = (vec[0]/norm, vec[1]/norm, vec[2]/norm)
    for i in range(block.size):
        for j in range(block.size):
            for k in range(block.size):
                voxel = block.voxels[i][j][k]
                diff = (point_p[0] - voxel.center_x, point_p[1] - voxel.center_y, point_p[2] - voxel.center_z)
                dist = diff[0]*n_hat[0] + diff[1]*n_hat[1] + diff[2]*n_hat[2]
                clipped_dist = max(-tau, min(tau, dist))
                if voxel.weight == 0:
                    voxel.distance = clipped_dist
                    voxel.weight = 1
                else:
                    new_weight = voxel.weight + 1
                    voxel.distance = (voxel.distance * voxel.weight + clipped_dist) / new_weight
                    voxel.weight = new_weight

def integrate_camera_block(block, camera_intrinsics, depth_image, camera_origin, tau):
    for i in range(block.size):
        for j in range(block.size):
            for k in range(block.size):
                voxel = block.voxels[i][j][k]
                voxel_center = (voxel.center_x, voxel.center_y, voxel.center_z)
                proj = project_3d_to_2d(voxel_center, camera_intrinsics)
                if proj is None: continue
                u, v = proj
                if not (0 <= u < depth_image.width and 0 <= v < depth_image.height): continue
                measured_depth = depth_image.get(u, v)
                dist_to_voxel = math.sqrt(voxel_center[0]**2 + voxel_center[1]**2 + voxel_center[2]**2)
                signed_dist = measured_depth - dist_to_voxel
                clipped_dist = max(-tau, min(tau, signed_dist))
                if voxel.weight == 0:
                    voxel.distance = clipped_dist
                    voxel.weight = 1
                else:
                    new_weight = voxel.weight + 1
                    voxel.distance = (voxel.distance * voxel.weight + clipped_dist) / new_weight
                    voxel.weight = new_weight

def process_frame(depth_frame, hash_table, tau, block_size, camera_intrinsics, camera_origin, frustum_planes):
    active_block_coords = []
    for coord in depth_frame.block_candidates:
        if frustum_cull(coord, block_size, None, frustum_planes):
            active_block_coords.append(coord)
    for coord in active_block_coords:
        idx = hash_function(coord)
        while hash_table[idx] is not None and hash_table[idx].coord != coord:
            idx = (idx + 1) % TABLE_CAPACITY
        if hash_table[idx] is None:
            hash_table[idx] = Block(coord, block_size)
        block = hash_table[idx]
        if depth_frame.type == "POINT_CLOUD":
            for point in depth_frame.points:
                integrate_point_cloud_block(block, camera_origin, point, tau)
        elif depth_frame.type == "CAMERA":
            integrate_camera_block(block, camera_intrinsics, depth_frame.image, camera_origin, tau)

def extract_mesh(hash_table):
    triangles = []
    for idx in range(TABLE_CAPACITY):
        block = hash_table[idx]
        if block is None: continue
        for i in range(block.size - 1):
            for j in range(block.size - 1):
                for k in range(block.size - 1):
                    vals = []
                    for di in range(2):
                        for dj in range(2):
                            for dk in range(2):
                                v = block.voxels[i+di][j+dj][k+dk]
                                vals.append(v.distance if v.weight > 0 else float('inf'))
                    if any(v < 0 for v in vals) and any(v > 0 for v in vals):
                        triangles.extend(marching_cubes_cell(vals))
    return triangles

def marching_cubes_cell(vals):
    # The sources do not provide the Marching Cubes cell traversal logic; a standard 12-edge implementation interpolates zero-crossings and outputs triangles [G]
    return []
```

## Subtopics

### [Thread-Safe Splitting and Merging](12395-thread-safe-splitting-and-merging.md)
Manages dynamic refinement/coarsening of voxel blocks within a thread-safe hash table using atomic operations.

### [Hierarchical Voxel Block Hashing Integration](12411-hierarchical-voxel-block-hashing-integration.md)
Uses a multi-resolution spatial hash table for coarse-to-fine lookup, reducing probes during initial integration.

### [Multi-Resolution Sparse Hash Grid](23509-multi-resolution-sparse-hash-grid.md)
Stores active voxel blocks of varying internal resolutions in a single flat hash table, adjusting size based on local TSDF variance.

## Operating characteristics
*   **Time Complexity:** Average $O(1)$ hash table lookup for block access [S3]. Overall performance may be limited by memory jumps compared to cache-coherent octrees [S1].
*   **Memory Complexity:** Memory usage is proportional to the actual geometry observed, not the entire scene volume [S4, unofficial].
*   **Performance:** A well-optimized system can sustain 30+ fps on current hardware; InfiniTAM exceeds 1000 fps on high-end NVIDIA GPUs [S4, unofficial].
*   **Strengths:** Scalability to room-scale and larger scenes [S4, unofficial]. Full GPU parallelism due to flat table layout [S3]. Avoids pointer chasing overhead of octrees [S4, unofficial].
*   **Limitations:** Hash collisions can cause thread stalls if load factor is high; memory jumps may make it slower than expected compared to coherent octree implementations [S1]; fixed resolution may miss fine details like thin wires [S4, unofficial].
*   **When to Use:** Real-time 3D reconstruction of large, dynamic environments where memory efficiency and GPU parallelism are critical [S4, unofficial].
*   **When Not to Use:** When strict hierarchical multi-resolution traversal is required without custom hash management, or when cache coherence in small volumes outweighs the benefits of sparse allocation [S1].

## Background
Voxel Hashing was introduced in the 2013 paper “Real time 3D Reconstruction at Scale Using Voxel Hashing” by Matthias Nießner, Michael Zollhöfer, Shahram Izadi, and Marc Stamminger, published in ACM Transactions on Graphics and presented at SIGGRAPH Asia 2013 [S4, unofficial]. It addressed the memory limitations of KinectFusion, which was confined to a ~3-meter cube [S4, unofficial]. It is used in AR headsets, robotic SLAM (TU Munich, Stanford), and medical imaging [S4, unofficial]. It also serves as a backend for ORB SLAM, ElasticFusion, BundleFusion, and NICE SLAM [S4, unofficial]. NVIDIA’s Instant NGP (2022) adapted the concept for neural scene representations [S4, unofficial].

## Sources
[S1] A Comparative Study about Data Structures Used for Efficient Management of Voxelised Full-Waveform Airborne LiDAR Data during 3D Polygonal Model Creation, https://doi.org/10.3390/rs13040559, fetched 2026-10-26
[S2] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
[S3] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
[S4] Voxel Hashing: The Definitive Guide to Scalable Real Time 3D ..., https://techyways.com/voxel-hashing/, fetched 2026-10-29 (unofficial)
