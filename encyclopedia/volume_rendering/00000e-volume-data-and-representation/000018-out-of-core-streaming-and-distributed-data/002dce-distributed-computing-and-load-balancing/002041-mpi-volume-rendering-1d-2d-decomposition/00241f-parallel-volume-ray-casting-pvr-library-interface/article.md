# Parallel Volume Ray Casting (PVR) Library Interface

Also called: Direct Volume Rendering for Parallel CFD, PVR library API, Parallel Volume Rendering (PVR) Algorithm

## Overview
The Parallel Volume Ray Casting (PVR) Library Interface is a software design for distributed-memory systems that enables in-place rendering of rectilinear grid data without transferring large datasets to a host computer [S1, unofficial]. It separates the rendering pipeline into local resampling (ray casting) and global compositing, allowing interactive monitoring of parallel CFD simulations [S1, unofficial]. Unlike sibling methods that may rely on binary-swap compositing or require regular data partitioning, this interface selects direct compositing to remain independent of the specific data partitioning scheme, prioritizing generic applicability over peak compositing performance [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
1. **Subvolume Pointer:** A pointer to the local chunk of the 3D scalar dataset assigned to the current process [S1, unofficial].
2. **Geometry Record:** A data structure describing the spatial extent and dimensions of the local subvolume [S1, unofficial].
3. **Rendering Specifications:** Parameters including viewing and lighting parameters, image resolution, rendering rate, and transfer functions [S1, unofficial].

**Outputs:**
1. **Partial Image Pixels:** The rendered color and opacity values for the subset of image pixels assigned to the current process [S1, unofficial].
2. **Final Composite Image:** The complete image formed after global compositing (typically handled by a host or dedicated node) [S1, unofficial].

### Data Structures
The library interface expects the following structures to be passed from the application program to the renderer [S1, unofficial]:
1. **Subvolume Data:** A contiguous array of voxel values. The size depends on the data resolution (1 to 12 bytes per voxel) [S1, unofficial].
2. **Geometry Record:** Contains the spatial offset `(min_x, min_y, min_z)` and dimensions `(D_x, D_y, D_z)` of the local block, defining absolute bounds `[min, min + D)` [S1, unofficial].
3. **Rendering Spec:** Contains camera position, view direction, image plane resolution `(N_x, N_y)`, and transfer function mappings [S1, unofficial].

### Algorithm Steps
1. **Initialization and Broadcast:** The host program reads the model and rendering specifications and broadcasts them to every node processor [S1, unofficial]. The application program passes the renderer the subvolume pointer, geometry record, and rendering specifications [S1, unofficial].
2. **Data Distribution (Pre-processing):** The 3D domain is decomposed into blocks (preferred over slabs) to ensure sizes in all dimensions are as close as possible [S1, unofficial]. This reduces communication costs for the underlying CFD simulation and makes rendering less view-dependent [S1, unofficial]. Each data subset must contain spatially consecutive voxels [S1, unofficial].
3. **Boundary Replication:** Voxels at the boundaries of the distributed data blocks are replicated to handle interpolation near edges [S1, unofficial]. This is required because most CFD codes use a finite-difference formulation, which inherently requires neighbor data [S1, unofficial].
4. **Local Resampling:** On each processor, rays are cast from the eye through the image plane into the local data volume [S1, unofficial]. Sampling rate is one to two samples per voxel [S1, unofficial]. Color and opacity are computed by interpolating from data values using trilinear interpolation for parallelepiped elements (8 vertices) [S1, unofficial]. No communication is required during this phase [S1, unofficial].
5. **Local Compositing:** The color and opacity of samples along each ray segment within the local block are composited front-to-back [S1, unofficial]. The compositing operation is associative, allowing independent processing of segments [S1, unofficial].
6. **Global Compositing (Direct Method):** The image plane is subdivided, and subsets of image pixels are assigned to each node [S1, unofficial]. Each node sends its rendered partial image pixels directly to the node assigned that specific portion of the image plane [S1, unofficial]. Nodes accumulate these incoming partial image pixels in an array [S1, unofficial]. After all rendering is complete, they composite them in proper depth order to form the final image [S1, unofficial]. Direct compositing is selected over binary-swap compositing because binary-swap requires regular data partitioning and special data structures, making it less desirable for a generic library design [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pvr_library_interface(subvolume_ptr, geometry, rendering_specs):
    # 1. Local Resampling
    img_w = rendering_specs.image_resolution[0]
    img_h = rendering_specs.image_resolution[1]
    cam_pos = rendering_specs.camera_position
    cam_dir = rendering_specs.camera_direction
    sample_rate = rendering_specs.sample_rate  # 1.0 to 2.0 samples per voxel
    step = 1.0 / sample_rate  # Distance per sample (assuming unit voxels)
    transfer_func = rendering_specs.transfer_function
    
    # Direct compositing: assign a row-based subset of pixels to this process
    assigned_pixels = [(x, y) for y in range(0, img_h, 2)]  # Simplified partition [G]
    local_partial_image = []

    for px, py in assigned_pixels:
        # Ray through pixel center [G]
        ray_origin = [cam_pos[0], cam_pos[1], cam_pos[2]]
        ray_dir = [cam_dir[0], cam_dir[1], cam_dir[2]]
        norm = (ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)**0.5
        ray_dir = [d / norm for d in ray_dir]
        
        comp_color = [0.0, 0.0, 0.0]
        comp_opacity = 0.0
        t = 0.0

        while True:
            pos = [ray_origin[i] + ray_dir[i] * t for i in range(3)]
            if not is_within_volume(pos, geometry):
                break

            value = trilinear_interpolate(subvolume_ptr, geometry, pos)
            color, opacity = apply_transfer_function(value, transfer_func)

            alpha_s = opacity
            if alpha_s > 0:
                comp_color = [comp_color[i] + (1.0 - comp_opacity) * alpha_s * color[i] for i in range(3)]
                comp_opacity = comp_opacity + (1.0 - comp_opacity) * alpha_s

            t += step
            if comp_opacity >= 0.99:
                break

        local_partial_image.append({'pixel': (px, py), 'color': comp_color, 'opacity': comp_opacity})

    # 2. Global Compositing (Direct Method)
    target_node = get_node_for_pixel_subset(assigned_pixels)
    send_pixels_to_node(target_node, local_partial_image)
    incoming_pixels = receive_pixels_from_other_nodes()
    all_pixels = local_partial_image + incoming_pixels
    final_image_for_this_node = composite_final_image(all_pixels)
    return final_image_for_this_node

def is_within_volume(pos, geometry):
    # Check if position is within absolute bounds [G]
    return (geometry.min[0] <= pos[0] < geometry.max[0] and
            geometry.min[1] <= pos[1] < geometry.max[1] and
            geometry.min[2] <= pos[2] < geometry.max[2])

def trilinear_interpolate(data_ptr, geometry, pos):
    # Map to local coordinates
    lx = pos[0] - geometry.min[0]
    ly = pos[1] - geometry.min[1]
    lz = pos[2] - geometry.min[2]

    # Clamp to valid range (boundary replication handles edges) [G]
    lx = max(0.0, min(lx, geometry.dim[0] - 1.0))
    ly = max(0.0, min(ly, geometry.dim[1] - 1.0))
    lz = max(0.0, min(lz, geometry.dim[2] - 1.0))

    # Grid indices
    ix, iy, iz = int(lx), int(ly), int(lz)
    fx, fy, fz = lx - ix, ly - iy, lz - iz

    # Fetch 8 vertices (boundary replication ensures neighbors exist) [G]
    v000 = data_ptr[ix, iy, iz]
    v100 = data_ptr[ix+1, iy, iz]
    v010 = data_ptr[ix, iy+1, iz]
    v110 = data_ptr[ix+1, iy+1, iz]
    v001 = data_ptr[ix, iy, iz+1]
    v101 = data_ptr[ix+1, iy, iz+1]
    v011 = data_ptr[ix, iy+1, iz+1]
    v111 = data_ptr[ix+1, iy+1, iz+1]

    # Trilinear interpolation
    c1 = v000 * (1-fx) + v100 * fx
    c2 = v010 * (1-fx) + v110 * fx
    c3 = v001 * (1-fx) + v101 * fx
    c4 = v011 * (1-fx) + v111 * fx
    r1 = c1 * (1-fy) + c2 * fy
    r2 = c3 * (1-fy) + c4 * fy
    return r1 * (1-fz) + r2 * fz

def apply_transfer_function(value, transfer_func):
    # Standard mapping from scalar value to RGBA [G]
    return transfer_func.map(value)

def get_node_for_pixel_subset(pixels):
    # Determines target node for direct compositing [S1, unofficial]
    return 0  # Routing logic [G]

def send_pixels_to_node(node_id, pixels):
    # Sends pixel data to target node via message passing [S1, unofficial]
    pass

def receive_pixels_from_other_nodes():
    # Receives pixel data from other nodes [S1, unofficial]
    return []

def composite_final_image(pixels):
    # Combines pixels from different blocks in proper depth order [S1, unofficial]
    # Sort by pixel coordinates and merge overlapping segments [G]
    pixels.sort(key=lambda p: (p['pixel'][1], p['pixel'][0]))
    return pixels
```

### Parameters
* **Sample Rate:** 1 to 2 samples per voxel [S1, unofficial].
* **Interpolation:** Trilinear interpolation for parallelepiped elements [S1, unofficial].
* **Data Type:** Voxels can take 1 to 12 bytes depending on resolution and algorithm [S1, unofficial].

### Edge Cases and Pitfalls
* **Load Imbalance:** Imbalanced load can degrade overall performance by 20-40% [S1, unofficial]. Dynamic load balancing is challenging in runtime visualization because simulation and visualization steps are separated, making static preprocessing impractical [S1, unofficial].
* **Boundary Interpolation:** Without boundary replication, trilinear interpolation near block edges will fail or produce artifacts. Replication is required for finite-difference CFD codes [S1, unofficial].
* **Memory Constraints:** The renderer requires additional memory for data, parameters, and partial images. The memory space is dominated by the volume data size, final sub-image size, and partial image size [S1, unofficial].
* **Display Bottleneck:** If a host processor collects and combines subimages, the serial data stream limits display rates [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
* **Memory Space:** The memory space for the renderer is calculated as:
  $$ \text{Memory} = n_{voxel} + 4 \times \left(\frac{n}{p} + \frac{n}{p^{1/2}}\right) \text{ bytes} $$
  Where:
  * $n_{voxel}$ is the total number of voxels [S1, unofficial].
  * $p$ is the number of processors [S1, unofficial].
  * $n$ is the number of pixels in the final image [S1, unofficial].
  * The term $4 \times ((n/p) + (n/p^{1/2}))$ accounts for the final sub-image size and partial image size [S1, unofficial].
  * Each voxel can take from 1 to 12 bytes [S1, unofficial].

* **Communication Cost:** For parallel compositing on a bidirectional torus, the communication cost is:
  $$ C_1 \times p \times n \times t_{trans} + C_2 \times t_{overhead} $$
  Where:
  * $C_1, C_2$ are positive constants smaller than 1 [S1, unofficial].
  * $t_{trans}$ is the per-pixel transfer cost [S1, unofficial].
  * $t_{overhead}$ is the per-message overhead [S1, unofficial].
  * The analysis shows that communication cost decreases as the number of processors ($p$) increases, making the direct compositing method scalable [S1, unofficial].

### Performance and Scaling
* **Scalability:** The rendering phase (resampling) has no communication and scales well. The compositing phase involves inter-processor communication but scales acceptably due to decreasing communication cost with more processors [S1, unofficial].
* **Performance Degradation:** Imbalanced load degrades performance by 20-40%. Efficient dynamic load balancing could remove at least 50% of this degradation [S1, unofficial].
* **Hardware:** Tested on Intel Paragon XP/S using 8 to 216 processors [S1, unofficial]. The implementation uses C/C++ with a message-passing communication library [S1, unofficial].

### Strengths and Limitations
* **Strengths:**
  * Allows in-place rendering without transferring large datasets to a host [S1, unofficial].
  * Direct compositing is independent of data partitioning, making it generic [S1, unofficial].
  * Interactive visual response is helpful for monitoring CFD simulations [S1, unofficial].
* **Limitations:**
  * Dynamic load balancing is non-trivial and not fully implemented in the base design [S1, unofficial].
  * Display rates can be limited by serial data streams if a host processor handles final combination [S1, unofficial].

## Background

### Origin and History
The Parallel Volume Ray Casting (PVR) Library Interface was designed for distributed memory message passing environments to support runtime visualization of parallel CFD simulations [S1, unofficial]. It was developed to allow interactive monitoring of simulations, such as a three-dimensional Navier-Stokes solver, without the overhead of transferring data to a host computer [S1, unofficial].

### Development
The library was tested on the Intel Paragon XP/S system with 8 to 216 processors [S1, unofficial]. The implementation uses C/C++ and a message-passing communication library [S1, unofficial]. The design focuses on a simple API where the application passes a pointer to the subvolume, a geometry record, and rendering specifications [S1, unofficial].

### Usage
It is primarily used in scientific visualization for parallel CFD, specifically for visualizing flowfields from Navier-Stokes solvers [S1, unofficial]. The library is designed for rectilinear grids, which are widely used in CFD [S1, unofficial].

## Sources

[S1] DTIC ADA302573: Runtime Volume Visualization for Parallel CFD., https://archive.org/details/DTIC_ADA302573, fetched 2026-10-26 (unofficial)
