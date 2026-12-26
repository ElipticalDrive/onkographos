# Parallel Splatting

Also called: Local splatting, Splatting on nCUBE 2, Tsplat parallel projection

## Overview
Parallel Splatting is a volume rendering technique that distributes the projection of volumetric samples across multiple processors using a sort-last parallelization paradigm [S2, unofficial][S3, unofficial]. Each processor independently splats its assigned portion of the dataset into a local sub-image, which are then composited by a master node to produce the final image [S2, unofficial][S3, unofficial]. It is distinguished from parallel ray casting by eliminating inter-processor communication during the projection phase, as splats are self-contained geometric primitives that do not traverse processor boundaries [S2, unofficial]. However, this approach suffers from a sequential composition bottleneck that limits scalability as processor count increases [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset (e.g., structured grid of voxels), camera parameters (viewpoint, image plane), and a partitioning scheme (subvolumes, slices, or blocks) [S2, unofficial][S3, unofficial].
*   **Output:** A final 2D image composed of contributions from all processors [S2, unofficial][S3, unofficial].

**Data Structures:**
*   **Volume Data:** Stored in a striped or distributed format to allow multiple readers to access different segments simultaneously [S2, unofficial].
*   **Sub-image:** A local copy of the final image buffer held by each processor, initialized to transparent/black [S2, unofficial].
*   **Splat:** A sample point projected onto the image plane, associated with a footprint function and weight [S2, unofficial].

**Steps:**
1.  **Data Distribution:** The volumetric data is distributed to processing nodes, either by using multiple readers to distribute a striped data file and synchronizing, or by assigning specific subvolumes, slices (axis-aligned planes), or blocks to each processor [S2, unofficial][S3, unofficial].
2.  **Synchronization:** Processors synchronize and await the final location of the viewpoint and image plane from the host [S2, unofficial].
3.  **Parallel Splatting:** Each processor iterates over its assigned samples in parallel [S2, unofficial]. For each sample:
    *   Project the sample point onto the 2D image plane [S2, unofficial].
    *   Compute the bounding box of the splat's footprint [S1, unofficial].
    *   If the projection is valid, multiply the sample value by the footprint function weights and accumulate the result into the local sub-image pixels within the footprint [S2, unofficial].
    *   No inter-processor communication occurs during this phase [S2, unofficial].
4.  **Image Composition:** All processors send their local sub-images to a root processor [S2, unofficial][S3, unofficial].
    *   Optimization: Only non-empty parts of the partial images are passed to reduce communication overhead [S3, unofficial].
5.  **Final Compositing:** The root processor composites all received sub-images into the final image [S2, unofficial][S3, unofficial].
6.  **Display:** The root processor processes the final image and sends the pixels to the host for display [S2, unofficial].

**Formulas:**
The sequential splatting algorithm projects each sample point $i$ onto the image plane and sums the weighted contributions into pixels $p$ within the footprint $F_i$:
$$ I(p) = \sum_{i} V_i \cdot W_i(p) $$
Where $V_i$ is the sample value and $W_i(p)$ is the footprint function weight at pixel $p$ for sample $i$ [S2, unofficial].

**Parameters:**
*   **Image Sizes:** Tested at 100x100, 200x200, and 300x300 pixels [S2, unofficial].
*   **Dataset Sizes:** Tested at 10x10x10, 33x33x25, 66x66x50, and 128x128x109 [S2, unofficial].

**Pitfalls:**
*   **Sequential Bottleneck:** The image composition phase is sequential on a single root processor [S2, unofficial]. As processor count increases, image composition communication overhead dominates, causing total rendering time to degrade or converge to a minimum [S2, unofficial].
*   **Scalability Limits:** Rendering times may increase beyond 8-16 processors for smaller datasets due to communication overhead overwhelming computation time [S2, unofficial].
*   **Occlusion Ignorance:** Basic implementations splat all voxels regardless of emptiness or occlusion, leading to redundant computation [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parallel Splatting Implementation
# Assumes a distributed memory environment with a master node and worker nodes.
# Camera parameters: origin (3D), plane (3D), width (int), height (int)

def parallel_splatting(volume_data, camera_params, num_processors, processor_id):
    # 1. Data Distribution
    local_data = partition_volume(volume_data, num_processors, processor_id)

    # 2. Synchronization
    viewpoint = camera_params.origin
    image_plane = camera_params.plane

    # 3. Parallel Splatting (Local)
    local_sub_image = [0.0] * (camera_params.width * camera_params.height)

    for sample in local_data:
        projected_point = project(sample.position, viewpoint, image_plane)
        bbox = compute_footprint_bbox(projected_point, sample.footprint_radius)

        if is_valid_projection(bbox, camera_params.width, camera_params.height):
            for y in range(max(0, bbox[1]), min(camera_params.height, bbox[3])):
                for x in range(max(0, bbox[0]), min(camera_params.width, bbox[2])):
                    weight = evaluate_footprint(sample.footprint_function, projected_point, (x, y))
                    local_sub_image[y * camera_params.width + x] += sample.value * weight

    # 4. Image Composition & 5. Final Compositing & 6. Display
    if processor_id == 0:
        final_image = [0.0] * (camera_params.width * camera_params.height)
        final_image = local_sub_image
        for pid in range(1, num_processors):
            sub_image = receive_sub_image(pid)
            for i in range(len(final_image)):
                final_image[i] += sub_image[i]
        send_to_host(final_image)
    else:
        send_sub_image_to_root(local_sub_image)

def partition_volume(volume, num_procs, pid):
    chunk_size = len(volume) // num_procs
    start = pid * chunk_size
    end = start + chunk_size if pid < num_procs - 1 else len(volume)
    return volume[start:end]

def project(pos, viewpoint, plane):
    # Standard orthographic/perspective projection to 2D image plane
    direction = pos - viewpoint
    t = (plane.origin - viewpoint).dot(plane.normal) / direction.dot(plane.normal)
    proj_3d = viewpoint + direction * t
    return (proj_3d.x, proj_3d.y)

def compute_footprint_bbox(proj, radius):
    return (proj[0] - radius, proj[1] - radius, proj[0] + radius, proj[1] + radius)

def is_valid_projection(bbox, width, height):
    return bbox[0] < width and bbox[2] > 0 and bbox[1] < height and bbox[3] > 0

def evaluate_footprint(func, proj, pixel):
    dx = pixel[0] - proj[0]
    dy = pixel[1] - proj[1]
    return func.weight(dx, dy)

def receive_sub_image(pid):
    return get_data_from_processor(pid)

def send_sub_image_to_root(img):
    send_data_to_processor(0, img)

def send_to_host(img):
    display_buffer = img
```

## Subtopics

### [Parallel Projection Splatting with Bivariate Box Spline Footprint](23537-parallel-projection-splatting-with-bivariate-box-spline-foot.md)
Parallel Projection Splatting with Bivariate Box Spline Footprint is a volume rendering technique for parallel projections where splats have identical shapes, differing only in color intensity and scale factor. It projects $n$-dimensional voxels (modeled as constant transparency cubes) onto 2D image space, using the luminosity distribution of a bivariate box spline. Unlike general splatting methods that may require complex per-voxel footprint calculations or depth sorting, this method leverages the geometric properties of parallel projection to reuse a single standard splat shape, scaled and colored per voxel, without ordering voxels for occlusion.

### Parallel Splatting with Visibility/Occlusion
A parallel splatting algorithm that accounts for visibility and occlusion, which is more challenging for load-balancing [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Splatting Phase:** The splatting portion is very amenable to parallelization and scales well with the amount of work (dataset size and image resolution) [S2, unofficial]. The splatting time decreases substantially as more processors are used [S2, unofficial].
*   **Composition Phase:** Sequential on the root processor [S2, unofficial]. The composition time increases as the number of processors increases due to the sequential nature of the root processor receiving and compositing all sub-images [S2, unofficial].
*   **Total Time:** $T_{total} = T_{splat} + T_{composition} + T_{root\_processing}$ [S2, unofficial].

**Measured Performance:**
*   **Hardware:** nCUBE 2 hypercube [S2, unofficial].
*   **Dataset 66x66x50, 200x200 pixels, 64 processors:** Splat 6.99s, Composition 10.57s, Total 23.78s [S2, unofficial].
*   **Dataset 128x128x109, 200x200 pixels, 64 processors:** Splat 15.79s, Composition 9.69s, Total 31.70s [S2, unofficial].
*   **Dataset 10x10x10, 200x200 pixels, 64 processors:** Splat 0.002s, Composition 4.05s, Total 4.05s [S2, unofficial].

**Scaling:**
*   Splatting portion scales well and becomes more efficient with more work (larger datasets/images) [S2, unofficial].
*   Total rendering performance is limited by sequential composition [S2, unofficial]. Rendering times converge to a minimum and can increase beyond 8-16 processors for smaller datasets [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** No inter-processor communication during the splatting phase, even when the viewer's location changes [S2, unofficial]. This is in contrast to parallel ray casting, which typically requires passing rays to neighboring processors [S2, unofficial].
*   **Limitations:** Sequential composition bottleneck [S2, unofficial]. Poor scalability for arbitrary processor counts on arbitrary datasets [S2, unofficial]. Splits all voxels regardless of emptiness or occlusion in basic implementations [S3, unofficial].

**When to Use:**
*   Suitable for large datasets where splatting time dominates and communication overhead is manageable [S2, unofficial].
*   Not suitable for interactive exploration with small datasets or high processor counts due to composition bottleneck [S2, unofficial].

## Background
Parallel Splatting was investigated on the nCUBE 2 hypercube architecture [S2, unofficial]. The technique parallels the implementation of the marching cubes algorithm, distributing data to processors and performing local computations before a final composition step [S2, unofficial]. It is a sort-last parallel rendering method [S3, unofficial].

## Sources
[S1] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
