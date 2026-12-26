# Slice-by-Slice Ray Tracing

Also called: Data-driven ray tracing, Slab-based processing

## Overview
Slice-by-slice ray tracing is an object-order volume rendering algorithm that inverts the standard ray-tracing loop to be driven by data locality rather than ray traversal [S1]. It solves the memory bottleneck of random-access ray casting by loading only the necessary volume slices (slabs) into memory at any given time, making it suitable for large datasets that exceed available RAM [S1].

## How it works
**Inputs:** Volume dataset (scalar field), camera parameters (eye position, projection), and ray spacing (resolution) [G].
**Outputs:** 2D image with color and opacity per pixel [G].

**Data Structures:**
1. **Ray State:** A structure storing per-ray state with a total size of 36 bytes per ray [S1]. It contains the current sample point, the difference vector between sample points, a color accumulator, an opacity accumulator, the current sample number, and the maximum sample number within the volume [S1]. The exact bit-packing or data types for individual fields are not specified beyond the total size, though the text notes that the current sample point can be omitted to save space by deriving it from the eye point, sample number, and difference vector [S1].
2. **Slab Queue:** A linked list of pointers to Ray State structures, maintained as a queue where objects are added and removed from the front [S1]. One queue exists per slab [S1].

**Algorithm Steps:**
1. **Initialization:** For each ray, trace to the first sample point in the volume grid, find the slab index containing this point, and place the ray on the appropriate slab queue [S1].
2. **Processing Loop:** While rays remain in any slab queue, choose a slab to load into memory, then for each ray on the queue for that slab: compute sample value, compute location of next sample point, and repeat until the next sample lies outside the current slab [S1]. If the next sample is still inside the volume boundary, place the ray on the queue for the new slab's index [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Ray state: {current_sample_point, difference_vector, color, opacity, current_sample_num, max_sample_num}
# slab_queues: list of lists, one per slab index

def initialize(rays, volume_bounds, slab_thickness):
    slab_queues = [[] for _ in range(num_slabs)]
    for ray in rays:
        # Trace ray to first sample point in volume grid [S1]
        ray.current_sample_point = trace_to_volume(ray, volume_bounds)
        ray.current_sample_num = 0
        # Find slab which contains this sample point [S1]
        slab_idx = int(ray.current_sample_point.z / slab_thickness)
        # Place ray on the appropriate queue [S1]
        slab_queues[slab_idx].append(ray)
    return slab_queues

def process(rays, slab_queues, slab_thickness, volume_bounds):
    while any(slab_queues):
        # Choose a slab to load into memory [S1]
        slab_idx = select_slab(slab_queues)
        slab_data = load_slab(slab_idx)

        current_rays = slab_queues[slab_idx]
        slab_queues[slab_idx] = []
        for ray in current_rays:
            while True:
                # Compute sample value [S1]
                sample_val = interpolate_trilinear(ray.current_sample_point, slab_data)
                # Update accumulators [G]
                ray.color = ray.color * (1.0 - sample_val.opacity) + sample_val.color * sample_val.opacity
                ray.opacity = ray.opacity + sample_val.opacity * (1.0 - ray.opacity)

                # Compute location of next sample point [S1]
                next_point = ray.current_sample_point + ray.difference_vector

                # While sample point is still in slab [S1]
                if int(next_point.z / slab_thickness) == slab_idx:
                    ray.current_sample_point = next_point
                    ray.current_sample_num += 1
                else:
                    # If sample point is still inside the volume boundary [S1]
                    if is_inside_volume(next_point, volume_bounds):
                        new_slab_idx = int(next_point.z / slab_thickness)
                        slab_queues[new_slab_idx].append(ray)
                    break

# Helper definitions (self-contained)
def trace_to_volume(ray, bounds):
    # Compute t_min for ray-box intersection, return eye + direction * t_min [G]
    return ray.eye + ray.direction * ray.t_min

def select_slab(queues):
    # Return index of first non-empty queue in processing order [S1]
    for i, q in enumerate(queues):
        if q: return i
    return -1

def load_slab(idx):
    # Read two adjacent slices for slab idx from storage into memory [S1]
    return storage.read(idx)

def interpolate_trilinear(point, data):
    # Trilinear interpolation using data (two adjacent slices) at point [S1]
    return data.interpolate(point)

def is_inside_volume(point, bounds):
    # Check if point lies within volume bounding box [G]
    return bounds.min.x <= point.x <= bounds.max.x and bounds.min.y <= point.y <= bounds.max.y and bounds.min.z <= point.z <= bounds.max.z
```

**Parameters:**
*   **Memory Storage:** The method requires $36m^2 + 8n^2$ bytes, where $m$ is the screen resolution (number of rays) and $n$ is the data resolution (side length of the volume grid) [S1].
*   **Comparison:** Storing the entire dataset requires $8n^3$ bytes [S1]. The method is more memory efficient than storing the full volume when $n > 6$ (assuming screen resolution equals data resolution, i.e., $m=n$) [S1].

**Edge Cases and Pitfalls:**
*   **Slab Order:** Perspective rays diverge, requiring a processing order such that each slab is loaded only once [S1]. Front-to-back processing requires loading slabs in increasing depth order, while back-to-front requires decreasing depth order [S1].
*   **Deriving Position:** To save memory, the `current_sample_point` can be omitted from the Ray State and computed from the eye point, sample number, and difference vector, reducing the per-ray storage [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the average number of samples per ray [S1]. The overhead of queue management is negligible, requiring only two pointer reassignments per enqueue or dequeue operation [S1].
*   **Memory Complexity:** $O(m^2 + n^2)$, where $m$ is the screen resolution and $n$ is the data resolution [S1]. This is significantly lower than the $O(n^3)$ required for full volume storage [S1].
*   **Performance:** Efficient for large volumes where $n$ is large, as it avoids loading the entire dataset into RAM [S1]. Performance is limited by memory bandwidth for loading slabs and cache efficiency for ray state access [G].
*   **Strengths:** Memory efficiency for large datasets; precise control over ray marching and compositing; no need for complex geometry generation or rasterization overhead [S1].
*   **Limitations:** Requires explicit ray traversal logic; less hardware-accelerated than texture slicing methods; cache misses may occur if ray states are scattered in memory [G].

## Background
The method was introduced by Levoy in 1990 in "An efficient method for volume rendering using perspective projection" [S1]. It was developed to address the memory limitations of early volume rendering systems, which required storing the entire volume dataset in RAM for random access [S1]. By inverting the ray-tracing loop to be data-driven, the algorithm enabled the rendering of large datasets on hardware with limited memory [S1].

## Sources
[S1] An efficient method for volume rendering using perspective projection, https://doi.org/10.1145/99308.99329, fetched 2026-10-26
