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
1.  **Data Distribution:** The volumetric data is distributed to processing nodes [S2, unofficial]. This can be done by distributing striped data files using multiple readers and synchronizing, or by assigning specific subvolumes, slices (axis-aligned planes), or blocks to each processor [S2, unofficial][S3, unofficial].
2.  **Synchronization:** Processors synchronize and await the final location of the viewpoint and image plane from the host [S2, unofficial].
3.  **Parallel Splatting:** Each processor iterates over its assigned samples (voxels) in parallel [S2, unofficial]. For each sample:
    *   Project the sample point onto the 2D image plane [S2, unofficial].
    *   Compute the bounding box of the splat's footprint [S1, unofficial].
    *   If the projection is valid, multiply the sample value by the footprint function weights and accumulate the result into the local sub-image pixels within the footprint [S2, unofficial].
    *   No inter-processor communication occurs during this phase [S2, unofficial].
4.  **Image Composition:** All processors send their local sub-images to a root (master) processor [S2, unofficial][S3, unofficial].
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
*   **Sequential Bottleneck:** The image composition phase is sequential on a single root processor [S2, unofficial]. As processor count increases, communication overhead dominates, causing total rendering time to degrade or converge to a minimum [S2, unofficial].
*   **Scalability Limits:** Rendering times may increase beyond 8-16 processors for smaller datasets due to communication overhead overwhelming computation time [S2, unofficial].
*   **Occlusion Ignorance:** Basic implementations splat all voxels regardless of emptiness or occlusion, leading to redundant computation [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parallel Splatting Implementation
# Assumes a distributed memory environment with a master node and worker nodes.

def parallel_splatting(volume_data, camera_params, num_processors, processor_id):
    # 1. Data Distribution
    # Assign subvolumes, slices, or blocks to each processor.
    # Example: Assign a contiguous sub-cube of data to each processor.
    local_data = partition_volume(volume_data, num_processors, processor_id)
    
    # 2. Synchronization
    # Broadcast viewpoint and image plane from host to all processors.
    viewpoint = broadcast_viewpoint()
    image_plane = compute_image_plane(viewpoint, camera_params)
    
    # 3. Parallel Splatting (Local)
    # Each processor splats its local data into a local sub-image.
    local_sub_image = initialize_sub_image(camera_params)
    
    for sample in local_data:
        # Project sample onto image plane
        projected_point = project(sample.position, viewpoint, image_plane)
        
        # Compute footprint bounding box
        bbox = compute_footprint_bbox(projected_point, sample.footprint_radius)
        
        # Accumulate into local sub-image
        if is_valid_projection(projected_point, bbox, local_sub_image.dimensions):
            for pixel in pixels_in_bbox(bbox, local_sub_image):
                weight = evaluate_footprint(sample.footprint_function, projected_point, pixel)
                local_sub_image[pixel] += sample.value * weight
                
    # 4. Image Composition
    # Send local sub-image to root processor.
    # Optimization: Only send non-empty parts.
    send_sub_image_to_root(local_sub_image)
    
    # 5. Final Compositing (Root Only)
    if is_root_processor(processor_id):
        final_image = initialize_final_image(camera_params)
        received_sub_images = receive_all_sub_images()
        
        for sub_image in received_sub_images:
            composite_images(final_image, sub_image)
            
        # 6. Display
        send_to_host(final_image)

# Helper functions (standard operations or source-defined steps)
def partition_volume(volume, num_procs, pid):
    # Split volume into equal blocks or slices based on pid
    return volume[pid * len(volume) // num_procs : (pid + 1) * len(volume) // num_procs]

def broadcast_viewpoint():
    # Standard MPI/IPC broadcast of camera origin
    return get_host_viewpoint()

def compute_image_plane(viewpoint, params):
    # Standard view frustum calculation
    return params.image_plane

def initialize_sub_image(params):
    # Allocate image buffer filled with zero/transparent
    return [0.0] * (params.width * params.height)

def project(pos, viewpoint, plane):
    # Standard perspective/orthographic projection to 2D
    return plane.transform(pos - viewpoint)

def compute_footprint_bbox(proj, radius):
    # Axis-aligned bounding box around projected center
    return (proj.x - radius, proj.y - radius, proj.x + radius, proj.y + radius)

def is_valid_projection(proj, bbox, dims):
    # Check if bbox overlaps image bounds
    return bbox[0] < dims.width and bbox[2] > 0 and bbox[1] < dims.height and bbox[3] > 0

def pixels_in_bbox(bbox, img):
    # Yield pixel coordinates within bbox and image bounds
    for y in range(max(0, bbox[1]), min(img.height, bbox[3])):
        for x in range(max(0, bbox[0]), min(img.width, bbox[2])):
            yield (x, y)

def evaluate_footprint(func, proj, pixel):
    # Evaluate footprint function at pixel distance from projection center
    return func.distance_weight(proj, pixel)

def send_sub_image_to_root(img):
    # Send image data to root processor
    if is_root_processor():
        pass # Root collects via receive
    else:
        root.send(img)

def is_root_processor(pid):
    return pid == 0

def receive_all_sub_images():
    # Collect images from all workers
    images = []
    for i in range(num_processors - 1):
        images.append(worker[i].recv())
    return images

def composite_images(target, source):
    # Alpha blend or add source into target
    for p in range(len(target)):
        target[p] += source[p]

def send_to_host(img):
    # Send final image to display host
    host.receive(img)
```

## Subtopics

### [Parallel Projection Splatting with Bivariate Box Spline Footprint](23537-parallel-projection-splatting-with-bivariate-box-spline-foot.md)
Parallel Projection Splatting with Bivariate Box Spline Footprint is a volume rendering technique for parallel projections where splats have identical shapes, differing only in color intensity and scale factor. It projects $n$-dimensional voxels (modeled as constant transparency cubes) onto 2D image space, using the luminosity distribution of a bivariate box spline. Unlike general splatting methods that may require complex per-voxel footprint calculations or depth sorting, this method leverages the geometric properties of parallel projection to reuse a single standard splat shape, scaled and colored per voxel, without ordering voxels for occlusion.

### Parallel Splatting with Visibility/Occlusion
A parallel splatting algorithm that accounts for visibility and occlusion, which is more challenging for load-balancing [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Splatting Phase:** Scales well with the number of processors and dataset size [S2, unofficial]. The splatting time decreases substantially as more processors are used [S2, unofficial].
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
