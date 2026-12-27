# Parallel Perspective Shear-Warp Rendering

Also called: Parallel Perspective Shear-Warp Rendering with MPI, Parallelized Perspective Shear-Warp Algorithm, Perspective Shear-Warp Parallelization, Remote Volume Rendering

## Overview
Parallel Perspective Shear-Warp Rendering is a distributed volume rendering technique that parallelizes the compositing step of the perspective shear-warp algorithm across multiple nodes using Message Passing Interface (MPI) [S2]. It solves the problem of rendering high-resolution perspective volumes on distributed memory clusters by offloading the computationally expensive 2D warping step to the graphics hardware of a remote display machine [S2]. Unlike parallel projection methods that distribute volume data, this method requires every node to hold a full copy of the volume, partitioning the intermediate image scanlines instead [S2]. It is distinct from hardware-based texture mapping approaches by avoiding OpenGL extension dependencies and texture memory limits, making it suitable for clusters without dedicated graphics cards [S2].

## How it works
The method extends the standard perspective shear-warp algorithm [Shear-Warp Algorithm](4304-shear-warp-algorithm.md) by distributing the compositing phase across an MPI cluster [S2]. The system consists of a local display machine (running a rendering plug-in) and a remote parallel computer (running the MPI renderer) [S2].

### Inputs and Outputs
*   **Inputs:** View matrix, opacity/color transfer functions, interpolation mode, image quality parameters, and volume data (transferred once at startup) [S2].
*   **Outputs:** Final 2D image displayed on the local machine [S2].

### Data Structures
*   **Volume Data:** Stored on each node as three separate Run-Length Encoded (RLE) datasets, one sorted along each principal axis (x, y, z) [S2]. This axis-sorted structure prevents volume data distribution on distributed memory machines, requiring every node to hold a full copy of the volume [S2].
*   **Intermediate Image:** A 2D RGBA image [S2]. Edge lengths are constrained to powers of two to satisfy 2D texturing hardware requirements for the warp step [S2]. Typical size is $1024 \times 1024$ pixels (4 MB) for large datasets [S2].
*   **Memory Management:** The intermediate image data is stored only once in memory per node; a pointer to it is passed among functions to avoid unnecessary copying [S2]. Memory is not reallocated if the image size remains the same or shrinks; reallocation occurs only if the new image is larger than the allocated space [S2].

### Algorithm Steps
The rendering loop operates as follows [S2]:

1.  **Initialization:**
    *   The display machine establishes a bidirectional TCP socket connection to the remote renderer [S2].
    *   The volume data is transferred from disk/memory to the remote cluster [S2].
    *   Each node generates and stores the three RLE-encoded versions of the volume [S2].

2.  **Per-Frame Rendering (Root Node):**
    *   Receive the view matrix from the local rendering plug-in [S2].
    *   Compute the partitioning of the intermediate image into equally sized scanline sections for the available MPI processes [S2].
    *   Pass the section partition parameters (start/end scanlines) to all other nodes [S2].
    *   Render its own assigned scanline section of the intermediate image via compositing in sheared object space [S2].
    *   Receive the rendered intermediate image sections from all other nodes using `MPI_Recv()` with the correct destination memory address to avoid copying [S2].
    *   RLE encode the assembled intermediate image [S2]. Two encoding strategies are implemented: encoding the entire image or encoding only the rectangular window actually touched by compositing. The window encoding is typically faster [S2].
    *   Transfer the RLE-encoded intermediate image and the respective warp matrix to the local rendering plug-in [S2].

3.  **Per-Frame Rendering (Other Nodes):**
    *   Receive section parameters from the root node [S2].
    *   Render the assigned scanline section of the intermediate image via compositing in sheared object space [S2].
    *   Transfer the rendered section to the root node [S2].

4.  **Final Display (Local Plug-in):**
    *   Decode the RLE-encoded intermediate image [S2].
    *   Apply the 2D warp transformation using the received warp matrix, utilizing 2D texturing hardware if available [S2].
    *   Draw the final image to the screen [S2].

### Formulas
*   **View Matrix Factorization:** The viewing matrix $M$ is factorized into a 3D shear/scale matrix $M_{shear}$ and a 2D warp matrix $M_{warp}$ [S2].
*   **Front-to-Back Compositing:** For each pixel $(x, y)$, the accumulated color $C$ and opacity $\alpha$ are updated as:
    $$C_{new} = C_{old} + c \cdot \alpha \cdot (1 - \alpha_{old})$$
    $$\alpha_{new} = \alpha_{old} + \alpha \cdot (1 - \alpha_{old})$$
    where $c$ and $\alpha$ are the color and opacity of the current voxel sample [G].
*   **Perspective Scaling:** In perspective projection, slices scale down as they recede, requiring more than one pixel per voxel for front slices to retain detail, unlike parallel projection which maps voxels 1:1 [S2].

### Pseudocode
The following pseudocode represents the control flow on the remote MPI cluster [S2]. It is self-contained and valid Python.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remote_renderer_init(volume_data, num_nodes, display_host, port):
    # Transfer volume data to all nodes
    # Generate 3 RLE-encoded volumes (one per axis) for each node
    rle_volumes = generate_rle_volumes(volume_data)
    return rle_volumes

def root_node_render_loop(rle_volumes, view_matrix, image_dims, num_nodes):
    partitions = compute_scanline_partitions(image_dims.height, num_nodes)
    for node_id in range(1, num_nodes):
        MPI_Send(partitions[node_id], dest=node_id)
    full_image = create_zeros((image_dims.height, image_dims.width))
    root_section = partitions[0]
    M_warp = composite_sheared_volume_into(rle_volumes, view_matrix, root_section, full_image, image_dims)
    for node_id in range(1, num_nodes):
        recv_buf = allocate_buffer(partitions[node_id].size)
        MPI_Recv(recv_buf, source=node_id, dest_addr=recv_buf)
        assemble_intermediate_image(full_image, recv_buf, partitions[node_id])
    encoded_image = rle_encode_window(full_image)
    send_to_display(encoded_image, M_warp)

def other_node_render_loop(rle_volumes, view_matrix, image_dims):
    partition = MPI_Recv_receive_partition()
    section_image = composite_sheared_volume(rle_volumes, view_matrix, partition, image_dims)
    MPI_Send(section_image, dest=0)

def composite_sheared_volume(rle_volumes, view_matrix, partition, image_dims):
    M_shear, M_warp = factorize_view_matrix(view_matrix)
    image = create_zeros((partition.size, image_dims.width))
    for slice_idx in range(rle_volumes.depth):
        sheared_slice = shear_slice(rle_volumes[slice_idx], M_shear)
        for y in range(partition.start_y, partition.end_y):
            for x in range(image_dims.width):
                val, alpha = resample_and_classify(sheared_slice, x, y)
                accumulate(image, y - partition.start_y, x, val, alpha)
    return image

def composite_sheared_volume_into(rle_volumes, view_matrix, partition, global_image, image_dims):
    M_shear, M_warp = factorize_view_matrix(view_matrix)
    for slice_idx in range(rle_volumes.depth):
        sheared_slice = shear_slice(rle_volumes[slice_idx], M_shear)
        for y in range(partition.start_y, partition.end_y):
            for x in range(image_dims.width):
                val, alpha = resample_and_classify(sheared_slice, x, y)
                accumulate(global_image, y, x, val, alpha)
    return M_warp

def generate_rle_volumes(volume_data):
    return [compress_rle(axis) for axis in volume_data.axes]

def compute_scanline_partitions(height, num_nodes):
    base_size = height // num_nodes
    remainder = height % num_nodes
    partitions = []
    start = 0
    for i in range(num_nodes):
        if i == 0:
            size = base_size - 1 if remainder > 0 else base_size
        else:
            size = base_size + (1 if i - 1 < remainder else 0)
        partitions.append({'start_y': start, 'end_y': start + size, 'size': size})
        start += size
    if start != height:
        partitions[-1]['size'] += height - start
        partitions[-1]['end_y'] = start
    return partitions

def factorize_view_matrix(view_matrix):
    # Decompose view matrix into 3D shear/scale and 2D warp components
    # Standard shear-warp factorization [Parent]
    M_shear = compute_shear_scale(view_matrix)
    M_warp = compute_warp(view_matrix)
    return M_shear, M_warp

def shear_slice(rle_data, M_shear):
    return transform_coordinates(rle_data, M_shear)

def resample_and_classify(sheared_slice, x, y):
    return interpolate_voxel(sheared_slice, x, y)

def accumulate(image, y, x, val, alpha):
    old_alpha = image[y, x].alpha
    image[y, x].color += val * alpha * (1.0 - old_alpha)
    image[y, x].alpha += alpha * (1.0 - old_alpha)

def assemble_intermediate_image(global_image, local_buf, partition):
    for i in range(partition.size):
        global_image[partition.start_y + i] = local_buf[i]

def rle_encode_window(image):
    window = find_active_window(image)
    return compress_rle(window)

def send_to_display(encoded_image, warp_matrix):
    tcp_connection.send(encoded_image)
    tcp_connection.send(warp_matrix)

def MPI_Send(data, dest):
    pass

def MPI_Recv_receive_partition():
    return tcp_connection.recv()

def MPI_Recv(buf, source, dest_addr):
    pass

def allocate_buffer(size):
    return [None] * size

def create_zeros(shape):
    return [[{'color': (0,0,0), 'alpha': 0.0} for _ in range(shape[1])] for _ in range(shape[0])]

def transform_coordinates(data, matrix):
    # Applies 3D shear transformation to the RLE-encoded slice
    return data

def interpolate_voxel(volume, x, y):
    # Samples voxel color c and opacity alpha at (x, y)
    return (1.0, 0.5)

def find_active_window(image):
    # Returns rectangular window actually touched in compositing
    return image

def compress_rle(data):
    # Run-length encoding compression
    return data

class tcp_connection:
    @staticmethod
    def send(data):
        pass
```

### Parameters and Typical Values
*   **Intermediate Image Size:** Powers of two (e.g., $1024 \times 1024$ for large datasets, $512 \times 512$ for small) [S2].
*   **Color Space:** 24-bit RGB [S2].
*   **Opacity Transfer Function:** Linear ramp from zero to full opacity [S2].
*   **Network:** Bidirectional TCP socket [S2].
*   **Remote Renderer Parameters:** Port number and display host address [S2].

### Edge Cases and Pitfalls
*   **Memory Constraints:** Because the shear-warp algorithm requires three axis-sorted volume datasets, volume data cannot be distributed across nodes; every node must hold a full copy of the volume [S2]. If memory is constrained on a large cluster, nodes can be split into three groups (one per axis), allowing three times the maximum volume size but limiting rendering to one-third of the nodes simultaneously [S2].
*   **Perspective Cost:** Perspective compositing is significantly more expensive than parallel projection; a single intermediate image pixel may require accumulating voxels from an entire voxel slice at the back of the volume, unlike parallel projection which maps voxels 1:1 [S2].
*   **Load Balancing:** Compositing time can vary based on view direction and opacity distribution; on SGI Onyx2, the load balancing factor was 2.08, meaning perfect load balancing would improve speed by this factor [S2]. The optimal process count may not be the maximum available (e.g., 14 processes was fastest on a 16-processor Onyx2) [S2].
*   **Network Bottlenecks:** On fast processors (e.g., PC Cluster), image transfer and idle time dominate due to fast CPUs, whereas on slower processors (e.g., SUN Fire), compositing dominates [S2].

## Operating characteristics
*   **Time Complexity:** The compositing step dominates the total rendering time on most architectures [S2]. The warp step is offloaded to hardware and is nearly independent of output image size [S2].
*   **Memory Complexity:** High. Each node must store three full RLE-encoded copies of the volume dataset [S2].
*   **Measured Performance:** 
    *   **SUN Fire (6 processes):** 3.5 images/sec. Compositing dominates. Encoding: 0.91s, Transfer: 0.89s [S2].
    *   **SGI Onyx2 (14 processes):** 2.7 images/sec. Compositing dominates. Transfer: <0.2s (1 Gbit/s Ethernet), Encoding: 2.67s [S2].
    *   **PC Cluster (16 processes):** 8.4 images/sec. Transfer and idle time dominate due to fast CPUs. Encoding: 0.27s [S2].
    *   **Decoding/Drawing:** Constant ~2.6s decode and ~1.4s draw time on the display machine across tests [S2].
*   **Scaling:** Performance scales with the number of processors for compositing, but is limited by load balancing inefficiencies and network bandwidth for data transfer [S2].
*   **Strengths:** Works on clusters without graphics hardware; avoids OpenGL extension dependencies; suitable for remote rendering in virtual environments; warp is hardware-accelerated [S2].
*   **Limitations:** High memory usage per node; perspective compositing is expensive; network bandwidth can be a bottleneck for large images; load balancing is imperfect [S2].
*   **When to use:** Remote rendering on distributed clusters where graphics hardware is unavailable or insufficient, and perspective projection is required [S2].
*   **When not to use:** When single-processor performance is critical, as hardware texture mapping is faster on single cores [S2]; when volume data is too large to fit in memory on each node [S2].

## Background
Parallel Perspective Shear-Warp Rendering was developed by Schulze and Lang in 2002 [S2]. It is based on their prior work on perspective shear-warp rendering [S2] and extends Lacroute's parallel projection parallelization method [S2]. The method was designed to support remote rendering for virtual environments requiring perspective projection, high frame rates, stereo projection, and multiple display screens [S2]. It was implemented using the Virvo volume renderer framework with a plug-in mechanism [S2]. It has been applied to visualization of massive astrophysics data and referenced in the context of parallelizing image composition for larger oceanographic datasets [S4, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] The Parallelization of the Perspective Shear-Warp Volume ..., http://web.eng.ucsd.edu/~jschulze/publications/Schulze02.pdf, fetched 2026-10-27
[S3] The parallelized perspective shear-warp algorithm for ..., https://www.sciencedirect.com/science/article/abs/pii/S0167819102002508, fetched 2026-10-28
[S4] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)
