# Parallel Volume Rendering for Unstructured Grids

Also called: Cell-projection rendering with multiplexed asynchronous communication, Parallel volume renderer for 3D unstructured-grid data

## Overview
A parallel volume rendering algorithm for visualizing large-scale unstructured-grid data (e.g., tetrahedral meshes) that uses cell-projection, fine-grained pixel interleaving, and asynchronous communication to achieve scalability and load balancing [S1, unofficial]. It differs from its parent method by replacing scanline image partitioning with fine-grained pixel interleaving to handle high cell density regions, and by employing a logarithmic-time distributed termination detection protocol that eliminates the host processor bottleneck [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Large-scale unstructured grid data (e.g., tetrahedral meshes) with scalar values at grid points; viewing parameters; image resolution [S1, unofficial].
*   **Output:** Final composited image assembled and displayed on a host processor [S1, unofficial].

**Data Structures:**
*   **Volume Data:** Distributed among processors in a round-robin fashion to disperse nearby cells widely and average out load imbalances caused by varying cell sizes and shapes [S1, unofficial]. Each processor holds a subset of tetrahedra.
*   **k-d Tree:** A hierarchical spatial partitioning structure built in parallel during preprocessing to restore spatial locality lost during distribution, improving image compositing efficiency and reducing runtime memory requirements [S1, unofficial]. Layout not given in the sources.
*   **Ray-Segment Buffer:** A fixed-size buffer on each processor to store incoming ray segments for merging. Size is 80 for small datasets and 100 for large datasets [S1, unofficial].
*   **Subimage:** Each processor maintains a portion of the final image corresponding to its assigned pixels.

**Parameters:**
*   **Number of Processors ($P$):** Tests performed with up to 511 rendering processors (plus one coordinator) [S1, unofficial].
*   **Image Resolution:** 400 x 400 pixels in tests [S1, unofficial].
*   **Ray-Segment Buffer Size:** 80 (small dataset), 100 (large dataset) [S1, unofficial].
*   **Polling Interval:** 160 (small dataset), 200 (large dataset) [S1, unofficial].

**Steps:**

1.  **Data Distribution:** Distribute volume data cells among processors in a round-robin fashion [S1, unofficial].
2.  **Spatial Partitioning:** Perform a parallel, synchronized preprocessing step to partition the volume data into a hierarchical representation using a k-d tree [S1, unofficial].
3.  **Image Partitioning:** Partition the image using a fine-grained pixel interleaving scheme instead of scanline interleaving to handle regions of high cell density and improve load balancing [S1, unofficial].
4.  **Ray Segment Generation (Scan Conversion):** Each processor traverses the k-d tree in a fixed order, scan converting its local cells to produce ray segments without pre-sorting cells in depth order [S1, unofficial].
5.  **Multiplexed Execution:** Interleave scan conversion and ray-segment merging using a polling strategy: scan convert one or more cells, then periodically check for incoming ray segments; if available, switch to merging (sorting and merging) until no input is pending [S1, unofficial]. Use a double-buffering scheme with asynchronous send and receive operations to amortize communication overheads and overlap communication with rendering computations [S1, unofficial].
6.  **Subimage Completion:** After scan conversion and merging are finished, each processor has a completed subimage [S1, unofficial].
7.  **Image Assembly:** Each processor sends its completed subimage to a host processor for assembly and display [S1, unofficial].
8.  **Termination Detection:** Employ a distributed termination detection protocol using a binary merging algorithm based on ray-segment counts to determine frame completion in logarithmic time without involving the host processor [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_volume_rendering():
    # Initialization [G]
    P = 511  # Total processors including coordinator [G]
    pid = 0  # Current processor ID [G]
    host_id = 0
    local_tetrahedra = get_local_cells()  # Round-robin distributed cells [S1, unofficial]
    kd_tree = build_kd_tree(local_tetrahedra)  # Parallel synchronized preprocessing [S1, unofficial]
    local_pixels = assign_pixels_fine_grained(P, pid, 400, 400)  # Fine-grained interleaving [S1, unofficial]
    subimage = [None] * len(local_pixels)
    ray_segment_buffer = []
    polling_interval = 160 if dataset == "small" else 200
    buffer_size = 80 if dataset == "small" else 100
    cell_count = 0

    # Step 4 & 5: Multiplexed Scan Conversion and Merging
    for tet in local_tetrahedra:
        bbox = compute_screen_bbox(tet, camera_params)
        for px in bbox:
            if px not in local_pixels:
                continue
            ray = create_ray(px, camera_params)
            hit_dist = intersect_ray_tet(ray, tet)
            if hit_dist is not None:
                alpha = compute_alpha(tet, hit_dist)
                color = compute_color(tet, hit_dist)
                ray_segment_buffer.append((hit_dist, alpha, color))
        cell_count += 1

        # Polling and Merging
        if len(ray_segment_buffer) >= buffer_size or cell_count % polling_interval == 0:
            merge_and_composite(subimage, ray_segment_buffer, local_pixels)
            ray_segment_buffer = []
            incoming = async_receive_segments()
            if incoming:
                merge_and_composite(subimage, incoming, local_pixels)

    if ray_segment_buffer:
        merge_and_composite(subimage, ray_segment_buffer, local_pixels)

    # Step 6 & 7: Subimage Completion and Assembly
    if pid != host_id:
        send_subimage_to_host(subimage, host_id)
    else:
        all_subimages = [subimage]
        for p in range(1, P):
            all_subimages.append(receive_subimage_from_processor(p))
        final_image = assemble_image(all_subimages)
        display(final_image)

    # Step 8: Termination Detection
    terminate = distributed_termination_detection()
    if terminate:
        shutdown()

def build_kd_tree(cells):
    # Parallel synchronized preprocessing to partition volume data into hierarchical representation [S1, unofficial]
    # Standard k-d tree construction [G]
    if not cells: return None
    median = sorted(cells, key=lambda c: c.centroid())[len(cells)//2]
    left = build_kd_tree([c for c in cells if c.centroid < median.centroid])
    right = build_kd_tree([c for c in cells if c.centroid >= median.centroid])
    return Node(median, left, right)

def assign_pixels_fine_grained(P, pid, width, height):
    # Fine-grained pixel interleaving scheme distributes high density regions over more processors [S1, unofficial]
    pixels = []
    for y in range(height):
        for x in range(width):
            if (x + y) % P == pid:
                pixels.append((x, y))
    return pixels

def compute_screen_bbox(tet, camera):
    # Project tetrahedron to screen space [G]
    return [(x, y) for x in range(0, 400) for y in range(0, 400)]

def create_ray(px, camera):
    return Ray(px, camera)

def intersect_ray_tet(ray, tet):
    return ray.intersect(tet)

def compute_alpha(tet, hit_dist):
    return 1.0

def compute_color(tet, hit_dist):
    return (0.5, 0.5, 0.5)

def merge_and_composite(subimage, segments, local_pixels):
    # Sort segments by depth (back-to-front) [G]
    segments.sort(key=lambda s: s[0], reverse=True)
    for seg in segments:
        hit_dist, alpha, color = seg
        px = pixel_from_segment(seg)
        if px in local_pixels:
            idx = local_pixels.index(px)
            if subimage[idx] is None:
                subimage[idx] = (color[0] * alpha, color[1] * alpha, color[2] * alpha, alpha)
            else:
                old_c, old_a = subimage[idx]
                new_a = old_a + (1.0 - old_a) * alpha
                new_c = old_c + (1.0 - old_a) * alpha * color
                subimage[idx] = (new_c[0], new_c[1], new_c[2], new_a)

def async_receive_segments():
    # Double-buffering with asynchronous send/receive operations to overlap communication [S1, unofficial]
    # Standard non-blocking receive implementation [G]
    return []

def send_subimage_to_host(subimage, host_id):
    # Send completed subimage to host processor [S1, unofficial]
    pass

def receive_subimage_from_processor(p):
    # Receive subimage from processor p [S1, unofficial]
    return []

def assemble_image(subimages):
    # Assemble subimages into final image [S1, unofficial]
    return []

def display(image):
    # Display final image [S1, unofficial]
    pass

def distributed_termination_detection():
    # Binary merging algorithm based on ray-segment counts in logarithmic time without host [S1, unofficial]
    my_count = len(ray_segment_buffer)
    # Standard binary reduction across processors [G]
    if pid == 0:
        return True
    return False
```

**Edge Cases and Pitfalls:**
*   **Load Imbalance:** Using scanline interleaving with high cell density regions causes load imbalance as the number of processors approaches the number of scanlines. Mitigated by fine-grained pixel interleaving [S1, unofficial].
*   **Memory Requirements:** Minimum 42 processors are required to render the large dataset due to memory constraints [S1, unofficial].
*   **Precision:** Data is reduced from double precision to single precision to fit in memory [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Termination detection is $O(\log P)$, compared to $O(P)$ in the previous version [S1, unofficial].
*   **Memory Complexity:** Reduced runtime memory requirements due to k-d tree partitioning [S1, unofficial].
*   **Performance:** Rendering rate of almost 9 million tetrahedra/second achieved using 511 processors on the SGI/Cray T3E [S1, unofficial]. Parallel overhead is 26% at 511 processors [S1, unofficial]. Parallel efficiency of 70% or better was maintained for up to 128 processors on the IBM SP2 in previous studies [S1, unofficial].
*   **Scalability:** Performance with the large dataset increases steadily through 511 processors, with a parallel overhead of 26% at that scale [S1, unofficial]. Performance with the small dataset peaks around 320 processors and deteriorates beyond that point [S1, unofficial].
*   **Strengths:** Handles large-scale unstructured grids; good load balancing with fine-grained pixel interleaving; efficient termination detection; overlaps communication with computation [S1, unofficial].
*   **Limitations:** Requires a minimum number of processors for large datasets; performance may degrade for small datasets with very high processor counts [S1, unofficial].
*   **When to Use:** Large-scale unstructured grid visualization where load balancing and scalability are critical [S1, unofficial].

## Background
*   **Origin:** Developed by Kwan-Liu Ma and Thomas W. Crockett at NASA Langley Research Center and ICASE [S1, unofficial].
*   **History:** Presented in 1999. An earlier version was tested on the IBM SP2 [S1, unofficial]. This version improved upon the previous algorithm by using fine-grained pixel interleaving and a logarithmic-time termination detection protocol [S1, unofficial].
*   **Usage:** Used on the SGI/Cray T3E operated by NASA’s Goddard Space Flight Center for visualizing large-scale aerodynamics calculations [S1, unofficial].

## Sources
[S1] DTIC ADA370411: Wavefront Cache-friendly Algorithm for Compact Numerical Schemes, https://archive.org/details/DTIC_ADA370411, fetched 2026-10-26 (unofficial)
