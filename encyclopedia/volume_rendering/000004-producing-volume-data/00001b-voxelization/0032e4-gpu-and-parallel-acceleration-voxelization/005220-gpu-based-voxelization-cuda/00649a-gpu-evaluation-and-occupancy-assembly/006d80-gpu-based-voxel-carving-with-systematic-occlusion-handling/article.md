# GPU-Based Voxel Carving with Systematic Occlusion Handling

Also called: Direct Voxel Carving, GPU-based Voxel Carving, Visual Hull Carving with Occlusion Maps, Voxel Carving Kernel with Systematic Occlusion Handling, Voxel Carving with Systematic Occlusion Handling

## Overview
This method computes the minimal visual hull of multiple people in real-time within multi-camera environments containing static occlusions [S1]. It solves the problem of incorrect voxel removal (carving) when foreground subjects are partially hidden by static background objects (e.g., tables) by integrating depth-based occlusion maps into the silhouette projection process [S1]. Unlike standard voxel carving which removes any voxel outside a silhouette, this method preserves voxels that are occluded by known foreground/occluder geometry, ensuring the resulting hull is both correct and minimal [S1]. It builds on [GPU Evaluation and Occupancy Assembly](19172-gpu-evaluation-and-occupancy-assembly.md) by providing the specific kernel logic for occlusion-aware carving [S1].

## How it works
**Inputs:**
*   A 3D voxel grid $V$ defined by a cubic grid with $k$ entries along each axis, resulting in $k^3$ voxels [S1].
*   $N$ camera views. For each view $j$, the following data is required:
    *   Camera projection parameters (stored in constant memory) [S1].
    *   A binary silhouette image $S_j$ (stored in texture memory) [S1].
    *   An occlusion map $O_j$ (stored in texture memory), a 2D array with the same dimensions as the camera image, storing the distance to the nearest occluding object for each pixel (or infinity if no occlusion) [S1].

**Outputs:**
*   A visual hull array containing the IDs of voxels that remain uncarved (i.e., voxels that are part of the visual hull) [S1].

**Data Structures:**
*   **Voxel Grid:** Defined as $V = \{(x, y, z) \in \mathbb{R}^3 \mid \exists k_1,k_2,k_3 x = k_1 c \land y = k_2 c \land z = k_3 c\}$, where voxels are cubes with side length $c \in \mathbb{R}$ [S1].
*   **Occlusion Map:** $O_j(x, y)$ stores the distance $d_j(y)$ to the closest occluder $y$ at pixel $(x,y)$ in view $j$ [S1].
*   **Visual Hull Array:** A dynamic array on the GPU used to store voxel IDs. Access is managed via atomic operations to avoid race conditions [S1].

**Definitions:**
*   Let $p_j: V \to \mathbb{N}_0 \times \mathbb{N}_0$ be the projection function from voxel space to the image plane of camera $j$ [S1].
*   Let $d_j(x)$ be the Euclidean distance from voxel $x$ to the camera center of view $j$ [S1].
*   The set of occluded voxels for camera $j$ is $M_j = \{x \in V \mid \exists y \in O : p_j(x) = p_j(y) \land d_j(y) < d_j(x)\}$, where $O$ is the set of 3D points occupied by occluders [S1].
*   The modified visual hull is defined as $H = \{x \in V \mid \forall j : (p_j(x) \in S_j \lor \exists y \in M_j : x = y)\} \setminus O$ [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize a visual hull array on the host and transfer it to the GPU [S1].
2.  **Kernel Launch:** Launch a CUDA kernel where each thread block processes a subset of voxels [S1].
3.  **Voxel Identification:** Each thread identifies a unique voxel ID [S1].
4.  **Iteration over Views:** For the current voxel $x$, iterate through all camera views $j = 1 \dots N$:
    a.  **Projection:** Project the voxel center to 2D coordinates $(u, v)$ in image $j$ using camera parameters [S1].
    b.  **Distance Calculation:** Calculate $d_j(x)$, the distance from voxel $x$ to camera $j$ [S1].
    c.  **Silhouette Check:** Check if $(u, v)$ is inside the silhouette $S_j$ (i.e., $p_j(x) \in S_j$) [S1].
    d.  **Occlusion Check:** If the voxel is *not* in the silhouette, retrieve the occlusion depth $d_{occ} = O_j(u, v)$ from the occlusion map [S1].
    e.  **Carving Decision:**
        *   If the voxel is inside the silhouette ($p_j(x) \in S_j$), it passes this view [S1].
        *   If the voxel is outside the silhouette AND $d_j(x) > d_{occ}$ (voxel is further than the occluder), the voxel is considered occluded by a foreground object and passes this view [S1].
        *   If the voxel is outside the silhouette AND $d_j(x) \le d_{occ}$ (voxel is in free space or behind background), the voxel is carved [S1].
5.  **Result Storage:** If the voxel passes all camera views (i.e., it was never carved), it is added to the visual hull array [S1].
    *   **Atomic Insertion:** Use an atomic add operation to increment the global index and insert the voxel ID into the visual hull array to handle concurrent writes from multiple threads [S1].
6.  **Optimization - True Silhouette Hit:** To prevent reconstructing large areas that are occluded in *every* view, require at least one view $j$ where the voxel is inside the silhouette ($p_j(x) \in S_j$) to consider it part of the visual hull [S1]. If no such "true silhouette hit" occurs, the voxel is discarded even if it passed all occlusion checks [S1].
7.  **Optimization - Batching:** To reduce atomic operation bottlenecks, threads can check multiple voxels and insert uncarved voxels in batches into the visual hull vector [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelCarvingKernel():
    # Thread identifies unique voxel ID from block and thread indices
    voxel_id = blockIdx.x * blockDim.x + threadIdx.x
    x, y, z = voxel_id_to_coords(voxel_id)
    
    has_true_silhouette_hit = False
    
    for j in range(num_cameras):
        # Project voxel center to 2D image coordinates (u, v)
        proj = camera_params[j] @ [x, y, z, 1]
        u = int(proj[0] / proj[2])
        v = int(proj[1] / proj[2])
        
        # Calculate distance from voxel to camera center
        voxel_dist = sqrt((x - camera_params[j].origin.x)**2 + 
                          (y - camera_params[j].origin.y)**2 + 
                          (z - camera_params[j].origin.z)**2)
        
        # Check if voxel is inside the silhouette
        is_silhouette_hit = silhouettes[j][v, u] == 1
        
        if is_silhouette_hit:
            has_true_silhouette_hit = True
            continue
        else:
            # Voxel is outside silhouette. Check occlusion map.
            occluder_dist = occlusion_maps[j][v, u]
            
            if voxel_dist > occluder_dist:
                # Voxel is occluded by a foreground object. Passes this view.
                continue
            else:
                # Voxel is not in silhouette and not occluded. Carve it.
                return

    # If we reached here, the voxel passed all views.
    if has_true_silhouette_hit:
        # GPU atomic add to avoid race conditions
        idx = hull_index
        hull_index += 1
        visual_hull_array[idx] = voxel_id

def voxel_id_to_coords(voxel_id):
    # Standard 3D grid coordinate mapping
    z = voxel_id // (grid_size * grid_size)
    remainder = voxel_id % (grid_size * grid_size)
    y = remainder // grid_size
    x = remainder % grid_size
    return x, y, z
```

**Parameters:**
*   **Grid Resolution:** $k^3$ voxels. Typical values: $64^3$ for Middlebury dataset, $256^3$ for multi-camera environment [S1].
*   **Voxel Size:** $c^3$. Typical value: $1.8 \text{ cm}^3$ in multi-camera setup [S1].
*   **Kernel Configuration:** 512 threads per block [S1].
    *   Middlebury evaluation: Each thread checked 64 voxels [S1].
    *   Multi-camera environment: One thread per voxel [S1].
*   **Occlusion Map:** Distance buffer per camera view [S1].

**Edge Cases and Pitfalls:**
*   **Atomic Bottleneck:** Large numbers of threads accessing the result array simultaneously cause contention due to `atomicAdd` operations [S1].
*   **Incorrect Carving without Occlusion:** Without occlusion handling, voxels under static occluders (e.g., a table) are incorrectly carved because they appear outside the silhouette in occluded views [S1].
*   **Hollow Occluded Volumes:** Without the "true silhouette hit" optimization, large areas occluded in every view are reconstructed as solid blocks [S1].
*   **Precision:** The method projects voxel centers. For coarser resolutions where volumetric nature must be maintained, corners should be projected and integral images used for silhouette lookups [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels $|V|$ and the number of camera views $N$ [S1].
*   **Memory Complexity:** $O(|V|)$ for the voxel grid and result array. $O(N \cdot W \cdot H)$ for silhouette and occlusion maps, where $W, H$ are image dimensions [S1].
*   **Performance:** Up to 50 fps for multiple people on off-the-shelf hardware [S1].
    *   **Hardware:** Tested on NVIDIA GTX280 (30 multiprocessors) and NVIDIA NVS290 (2 multiprocessors) [S1].
    *   **Middlebury Dataset:** Grid resolution $64^3$ [S1].
    *   **Multi-camera Environment:** 4 AXIS 210 cameras, 640x480px RGB, 30fps [S1].
*   **Scaling:** The algorithm scales well with future graphic chips without additional modifications [S1].
*   **Strengths:** Real-time performance, robustness to static occlusions, minimal visual hull generation [S1].
*   **Limitations:** Concavities are not reconstructed due to the nature of voxel carving [S1].

## Background
*   **Origin:** The method was presented by Alexander Schick, Volker Blanz, and Rainer Stiefelhagen from Fraunhofer IITB Karlsruhe and Universität Karlsruhe (TH) [S1].
*   **Paper:** "Real-Time GPU-Based Voxel Carving with Systematic Occlusion Handling" [S1].
*   **Context:** Developed for analyzing people interacting in multi-camera environments like smart rooms. It addresses the limitation of standard foreground segmentation which fails to account for static objects that are part of the background but occlude foreground subjects [S1].
*   **Comparison:** Compared to Ladikos et al. [6], which used 4 PCs with NVIDIA 8800 GTX, this algorithm runs on one PC with GTX280 and is faster than their direct algorithm (GPU2) and comparable to their octree-based approach (GPU2 OT) [S1].

## Sources
[S1] Real-Time GPU-Based Voxel Carving with Systematic Occlusion Handling, https://doi.org/10.1007/978-3-642-03798-6_38, fetched 2026-10-26
