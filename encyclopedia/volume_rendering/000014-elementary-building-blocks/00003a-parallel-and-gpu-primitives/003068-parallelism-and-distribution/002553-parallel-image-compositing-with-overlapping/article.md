# Parallel Image Compositing with Overlapping

Also called: Distributed Image Compositing, Ray Segment Delivery

## Overview
Parallel Image Compositing with Overlapping is a distributed rendering strategy where ray segments are transmitted to responsible processors immediately upon generation, rather than waiting for local ray-tracing to complete [S1, unofficial]. This approach solves the network congestion and latency bottlenecks associated with non-overlapping methods, which send large, synchronized batches of data after all local computation finishes [S1, unofficial]. It distinguishes itself from siblings like [Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md) by decoupling the rendering and compositing phases temporally, allowing communication to proceed in parallel with computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset partitioned across $P$ processors; an image plane partitioned into horizontal strips [S1, unofficial].
*   **Output:** A final composite image assembled on the host computer [S1, unofficial].

**Data Structures:**
*   **Ray Buffer:** A two-dimensional array of linked lists allocated on each processor [S1, unofficial].
    *   **Layout:** The array dimensions correspond to the portion of the image assigned to the processor. Each entry points to a linked list of ray segments [S1, unofficial].
    *   **Content:** Incoming ray segments are sorted into the linked list pointed to by their destination pixel address [S1, unofficial].
    *   **Size:** Dynamic; grows during rendering based on viewing position, data shape, and partitioning [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Each processor allocates an empty Ray Buffer according to its assigned image decomposition (e.g., horizontal strips) [S1, unofficial].
2.  **Ray Casting and Immediate Delivery:**
    *   Processors traverse the volume data and generate ray segments for locally visible geometry [S1, unofficial].
    *   Upon generating a ray segment, the processor determines the destination processor responsible for the segment's pixel [S1, unofficial].
    *   The segment is grouped with other segments destined for the same processor (e.g., following the rendering of one locally visible face) and sent immediately via point-to-point communication [S1, unofficial].
    *   *Note:* This contrasts with non-overlapping approaches where segments are stored locally until rendering finishes [S1, unofficial].
3.  **Local Sorting:**
    *   At each processor, received ray segments are sorted into the local Ray Buffer by destination pixel [S1, unofficial].
    *   Segments are appended to the linked list corresponding to their pixel coordinate [S1, unofficial].
4.  **Final Compositing:**
    *   After all ray segments have been received from remote processors, each processor composites the sorted segments in the Ray Buffer in visibility order (back-to-front) [S1, unofficial].
    *   This step assumes segments within each linked list are already sorted by depth or can be sorted locally [S1, unofficial].
5.  **Image Assembly:**
    *   Each processor sends its final subimage to the host computer for assembly into the global image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_over(C_in, C_seg, alpha):
    # Standard over operator: C_out = C_in * (1 - alpha) + C_seg * alpha
    return [C_in[i] * (1.0 - alpha) + C_seg[i] * alpha for i in range(4)]

# Initialization
# Each processor P_i is assigned a horizontal strip of the image.
# Allocate RayBuffer[P_i] as a 2D array of linked lists for the assigned pixels.
RayBuffer = [[[] for _ in range(strip_width)] for _ in range(strip_height)]

# Ray Casting and Overlapping Delivery
for r in generated_rays:
    pixel_coords = get_pixel_coordinates(r)
    dest_processor = get_responsible_processor(pixel_coords, image_partition)
    
    # Create ray segment object (using dict to match standard test inputs)
    segment = {
        'ray': r,
        'pixel': pixel_coords,
        'depth': r['start_depth'],
        'color': compute_color(r),
        'opacity': r.get('opacity', 1.0)
    }
    
    if dest_processor != P_i:
        send(segment, dest_processor)
    else:
        RayBuffer[P_i][pixel_coords].append(segment)

# Local Sorting and Compositing
for p in assigned_pixels:
    segments = RayBuffer[P_i][p]
    
    # Sort segments in visibility order (back-to-front) by depth
    segments.sort(key=lambda s: s['depth'], reverse=True)
    
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    for segment in segments:
        accumulated_color = composite_over(accumulated_color, segment['color'], segment['opacity'])
    
    final_image[p] = accumulated_color

# Send final subimage
send(final_image, host_computer)
```

**Parameters and Edge Cases:**
*   **Image Partitioning:** Horizontal strips are used for simplicity [S1, unofficial]. More elaborate partitioning may be used for interactive rates [S1, unofficial].
*   **Grouping:** To reduce message count, ray segments are grouped and sent immediately following the rendering of one locally visible face [S1, unofficial].
*   **Pitfall:** Irregular shapes and data partitioning cause rays to enter/exit multiple faces, creating varying numbers of local ray segments. This leads to variable Ray Buffer sizes and linked list lengths, potentially causing memory pressure or load imbalance [S1, unofficial].
*   **Performance:** Overlapping improves overall image compositing performance by as much as 40% compared to non-overlapping approaches [S1, unofficial].

## Subtopics

### [Hierarchical MPI Image Reduction](4617-hierarchical-mpi-image-reduction.md)
Hierarchical MPI Image Reduction is a parallel compositing strategy that combines per-process rendered sub-images into a single final image using a binary tree reduction over MPI ranks. It addresses the bottleneck of sending all partial images to a single root process for final assembly, which causes network congestion and memory pressure on the root. Unlike flat reductions, this method distributes the compositing load across the process hierarchy, reducing the communication depth and balancing the workload.

### [Hybrid-memory Compositing](16578-hybrid-memory-compositing.md)
Hybrid-memory compositing is a parallel image assembly strategy that reduces communication overhead by aggregating ray-casting fragments in shared memory before exchanging them across the network. It solves the bottleneck of high message counts in distributed-memory compositing by allowing threads within a node to merge data locally, thereby sending fewer, larger blocks to the compositing tasks. It differs from pure distributed-memory approaches by leveraging intra-node shared memory to reduce the number of MPI messages by approximately 6x.

### Ray-segment Migration (RSM)
Ray-segment Migration (RSM) is a variant where ray segments are packetized and gathered into send-buffers based on mesh-cell to processor assignment, then sent via point-to-point communication [S2, unofficial]. Each processor traverses its local RayBuffer to gather segments belonging to mesh-cells assigned to other processors, sends these buffers, and then gathers segments belonging to its own assigned mesh-cells [S2, unofficial]. The task-to-task cut-edge component of the cutsize of the current partition of the remapping graph constitutes an upper bound on the total number of ray-segments communicated in this step for all pixel-assignment schemes [S2, unofficial].

### Overlayed Rendering and Compositing
Overlayed Rendering and Compositing is a parallel execution strategy where compositing time is overlaid with rendering time by using two processes per node: one for rendering and one for compositing [S3, unofficial]. Each node runs two processes: one renders octree leaves, the other waits for partial images from child nodes, composites them, and sends them to the octree root [S3, unofficial]. A node renders an image, sends it off for compositing, then renders another image, etc. [S3, unofficial]. The compositing responsibility index is determined by the node number [S3, unofficial]. Octree leaves are traversed in viewing order to allow true overlaying of rendering and compositing steps [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The compositing cost is relatively low compared to ray-tracing cost, especially with preprocessing [S1, unofficial]. Overlapping reduces total time by hiding communication latency behind computation [S1, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of ray segments stored in the Ray Buffer, which depends on viewing position, data shape, and partitioning [S1, unofficial]. Irregular data can lead to large, variable buffers [S1, unofficial].
*   **Network Performance:** Sends smaller messages throughout rendering, reducing network congestion compared to non-overlapping approaches that send large messages simultaneously [S1, unofficial].
*   **Strengths:** Reduces network congestion; improves performance by up to 40%; hides communication latency [S1, unofficial].
*   **Limitations:** Requires complex sorting and buffering logic; variable buffer sizes can lead to load imbalance and memory pressure on irregular data [S1, unofficial].
*   **When to Use:** Suitable for distributed-memory architectures rendering unstructured or irregular data where network congestion is a concern [S1, unofficial].

## Background
Parallel Image Compositing with Overlapping was developed to address the challenges of rendering unstructured grid data on distributed-memory architectures [S1, unofficial]. Traditional approaches separated local rendering from global compositing, leading to network bottlenecks [S1, unofficial]. The overlapping strategy was proposed to mitigate this by interleaving communication and computation [S1, unofficial]. Variants like Ray-segment Migration and Overlayed Rendering were explored in the context of AMR (Adaptive Mesh Refinement) data and octree-based rendering [S2, unofficial][S3, unofficial].

## Sources
[S1] DTIC ADA301855: Parallel Volume Ray-Casting for Unstructured-Grid Data on Distributed-Memory Architectures., https://archive.org/details/DTIC_ADA301855, fetched 2026-10-26 (unofficial)
[S2] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S3] Volume Visualization of AMR Data, https://graphics.cs.ucdavis.edu/~okreylos/Research/AMRVis/MainPage.html, fetched 2026-10-26 (unofficial)
