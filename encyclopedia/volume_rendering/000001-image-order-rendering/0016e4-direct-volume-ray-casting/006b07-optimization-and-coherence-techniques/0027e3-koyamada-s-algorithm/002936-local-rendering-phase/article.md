# Local Rendering Phase

Also called: Local Rendering

## Overview
The Local Rendering Phase is the distributed rendering step in Koyamada's Algorithm where each processor renders its assigned screen region using ray casting through locally available volume clusters [S2, unofficial]. It solves the problem of redundant computation that arises when treating locally assigned clusters as independent subvolumes; by treating the set of local clusters on a processor as a single contiguous subvolume, it avoids generating redundant ray-segments for pseudo-boundary faces shared between those clusters [S1, unofficial]. It differs from independent cluster rendering by leveraging inter-cluster connectivity to traverse across cluster boundaries as if they were a single convex volume, thereby maintaining the coherence benefits of the parent algorithm [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of local clusters $C_p$ assigned to processor $P_i$, containing `CellArray` structures with cell geometry and neighbor connectivity information [S1, unofficial]. The processor also holds its assigned screen region (pixel coordinates) [S2, unofficial].
*   **Output:** A partial image (sub-region) containing composited color and opacity values for the assigned pixels, stored in a `RayBuffer` [S2, unofficial].

**Data Structures:**
*   **CellArray:** Stores cells belonging to local clusters. Each cell $c_i$ has fields for geometry and a neighbor map [S1, unofficial]. The neighbor map identifies adjacent cells through each face [S1, unofficial].
*   **RayBuffer:** A linked-list structure indexed by pixel location. Each entry stores a sorted list of ray-segments [S1, S2, unofficial]. Each ray-segment contains:
    *   Entry and exit $z$-coordinates (depth) [S1, S2, unofficial].
    *   Composited color ($C$) and opacity ($\alpha$) values for the segment [S1, S2, unofficial].
    *   Sorting key: Exit $z$-coordinate [S1, S2, unofficial].

**Steps:**

1.  **Identify Faces:** For each local cluster $C_p$ on processor $P_i$, traverse all cells $c_i$ in the `CellArray` [S1, unofficial]. For each cell, check each face $f$. Identify $f$ as an **external face** if cell $c_i$ has no neighbor cell through face $f$ [S1, unofficial]. Identify $f$ as a **boundary face** if cell $c_i$ has a neighbor cell $c_j$ through face $f$, but $c_j$ belongs to a cluster $C_q$ such that $C_q \neq C_p$ (i.e., $c_j$ is in a non-local cluster relative to $P_i$) [S1, unofficial].
2.  **Generate Ray-Segments:** Scan-convert each identified external and boundary face [S1, unofficial]. For each pixel covered by a face, generate a ray-segment [S1, unofficial]. Exclude pixels that fall outside the processor's assigned screen region [S2, unofficial].
3.  **Traverse Volume:** Follow each generated ray-segment through the local subvolume (the union of all local clusters $C_p$ on $P_i$) [S1, unofficial]. Use the connectivity information preserved in `ClusterData` structures to traverse cells even if successive cells belong to different local clusters [S1, unofficial]. Treat the collection of clusters as a single convex sub-volume for traversal purposes, ignoring internal cluster boundaries [S2, unofficial]. Continue traversal until the ray-segment exits the local subvolume through an external face or a boundary face [S1, unofficial].
4.  **Handle Non-Convexities:** If the volume geometry or the OS decomposition creates virtual non-convexities within the local subvolume, a single pixel may generate multiple ray-segments (e.g., entering and exiting the volume multiple times) [S1, unofficial].
5.  **Insert into RayBuffer:** When a ray-segment exits the local subvolume, compute its composited color and opacity values [S1, unofficial]. Insert these values into the linked-list of the respective pixel location in the `RayBuffer` [S1, unofficial]. Maintain sorted order based on the exit $z$-coordinate of the ray-segment [S1, S2, unofficial].
6.  **Composite Final Image:** After all ray-segments are traversed and inserted: Retrieve ray-segments from the `RayBuffer` for each pixel [S1, unofficial]. Composite the color and opacity values using standard volume rendering composition formulas (e.g., front-to-back or back-to-front accumulation, consistent with the parent algorithm) [S2, unofficial]. Store the final pixel values in the processor's local image buffer [S2, unofficial].
7.  **Final Assembly:** Perform an all-to-one communication step to send the partial images from all processors to a single processor, which generates the full final image [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class RaySegment:
    def __init__(self, entry_z, exit_z, color, opacity):
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.color = color
        self.opacity = opacity

def local_rendering_phase(processor_id, local_clusters, screen_region):
    ray_buffer = {pixel: [] for pixel in screen_region}
    ray_segments = []
    
    # Step 1 & 2: Identify faces and generate ray-segments
    for cluster in local_clusters:
        for cell in cluster.cells:
            for face in cell.faces:
                neighbor = cell.get_neighbor_through(face)
                if neighbor is None:
                    ray_segments.extend(scan_convert_face(face, screen_region))
                elif not is_local_cluster(neighbor.cluster_id, local_clusters):
                    ray_segments.extend(scan_convert_face(face, screen_region))
    
    # Step 3 & 4: Traverse and handle non-convexities
    for segment in ray_segments:
        current_pos = segment.entry_point
        current_dir = segment.direction
        acc_color = [0.0, 0.0, 0.0]
        acc_opacity = 0.0
        
        while not is_exited_local_subvolume(current_pos, local_clusters):
            cell = get_cell_at(current_pos, local_clusters)
            if cell is None:
                break
            sample = sample_volume(cell, current_pos)
            acc_color, acc_opacity = composite_color_opacity(acc_color, acc_opacity, sample.color, sample.opacity)
            current_pos = move_forward(current_pos, current_dir, cell)
        
        exit_z = current_pos.z
        ray_buffer[segment.pixel].append(RaySegment(segment.entry_z, exit_z, acc_color, acc_opacity))
    
    # Step 6: Composite final image for sub-region
    final_image = {}
    for pixel in screen_region:
        segments = sorted(ray_buffer[pixel], key=lambda s: s.exit_z)
        final_color = [0.0, 0.0, 0.0]
        final_opacity = 0.0
        for seg in segments:
            final_color, final_opacity = composite_color_opacity(final_color, final_opacity, seg.color, seg.opacity)
        final_image[pixel] = (final_color, final_opacity)
    return final_image

def is_local_cluster(cluster_id, local_clusters):
    return any(c.id == cluster_id for c in local_clusters)

def is_exited_local_subvolume(pos, local_clusters):
    return not any(c.contains(pos) for c in local_clusters)

def scan_convert_face(face, screen_region):
    segments = []
    for pixel in screen_region:
        if face.covered_by_pixel(pixel):
            entry_point = face.project_pixel(pixel)
            segments.append(RaySegment(entry_z=entry_point.z, exit_z=0.0, color=[0.0, 0.0, 0.0], opacity=0.0))
    return segments

def get_cell_at(pos, local_clusters):
    for c in local_clusters:
        if c.contains(pos):
            return c
    return None

def sample_volume(cell, pos):
    # Returns color and opacity at pos within cell [G]
    return {"color": [0.5, 0.5, 0.5], "opacity": 0.1}

def composite_color_opacity(acc_c, acc_a, new_c, new_a):
    # Standard front-to-back composition [G]
    out_a = acc_a + new_a * (1.0 - acc_a)
    out_c = [acc_c[i] * acc_a + new_c[i] * new_a * (1.0 - acc_a) for i in range(3)]
    return out_c, out_a

def move_forward(pos, dir, cell):
    # Advances pos along dir to next cell boundary or step [G]
    return pos + dir * 0.5
```

**Parameters:**
*   **Screen Region:** The subset of pixels assigned to the processor [S2, unofficial].
*   **Composition Formula:** Standard front-to-back or back-to-front accumulation [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Virtual Non-Convexities:** Object-space (OS) decomposition can create virtual non-convexities within a local subvolume, even if the original dataset is convex. This increases the number of ray-segments generated per pixel, making the `RayBuffer` structure crucial for correct handling [S1, unofficial].
*   **Pseudo-Boundary Faces:** Rendering local clusters independently would incur redundant computations for ray-segments on pseudo-boundary faces shared between local clusters. Treating them as a single subvolume avoids this [S1, unofficial].

## Subtopics

### RayBuffer
*   **What it is:** A data structure storing multiple ray-segments per pixel, sorted by exit depth.
*   **Differentiation:** Unlike simple per-pixel accumulation, it handles multiple disjoint ray segments caused by non-convexities or virtual non-convexities.
*   **When to choose:** Use when the volume or its decomposition results in non-convex local subvolumes, requiring multiple entries/exits per pixel.
*   **Link:** [RayBuffer](52-ray-buffer.md)

## Operating characteristics
*   **Time Complexity:** Proportional to the number of pixels in the assigned screen region and the average number of ray-segments per pixel. The traversal is efficient due to the use of connectivity information, avoiding redundant checks across cluster boundaries [S1, S2, unofficial].
*   **Memory Complexity:** Proportional to the number of pixels in the screen region times the average number of ray-segments per pixel (stored in `RayBuffer`). Virtual non-convexities can increase memory usage [S1, unofficial].
*   **Measured Performance:** Implemented on a Parsytec CC-24 system (24 nodes, 133 MHz PowerPC 604). Specific performance numbers are not given in the sources [S2, unofficial].
*   **Strengths:** Reduces redundant computation by treating local clusters as a single volume; leverages image-space coherence from the parent algorithm [S1, S2, unofficial].
*   **Limitations:** Virtual non-convexities from decomposition can increase the number of ray-segments, requiring more complex buffer management [S1, unofficial].
*   **When to use:** When using Koyamada's Algorithm with object-space decomposition on distributed memory systems [S1, S2, unofficial].
*   **When not:** When clusters are small and independent, or when the volume is strictly convex and decomposition does not introduce virtual non-convexities (though the method still applies) [S2, unofficial].

## Background
*   **Origin:** Developed as part of the implementation of Koyamada's Algorithm for parallel direct volume rendering of unstructured grids based on object-space decomposition [S1, S2, unofficial].
*   **History:** Described in theses by the authors of the cited papers, implemented on distributed memory MIMD architectures like the Parsytec CC-24 [S2, unofficial].
*   **Usage:** Used in parallel volume rendering systems that partition the volume using hypergraph partitioning and require efficient local rendering with minimal inter-processor communication during the ray-casting phase [S1, S2, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
