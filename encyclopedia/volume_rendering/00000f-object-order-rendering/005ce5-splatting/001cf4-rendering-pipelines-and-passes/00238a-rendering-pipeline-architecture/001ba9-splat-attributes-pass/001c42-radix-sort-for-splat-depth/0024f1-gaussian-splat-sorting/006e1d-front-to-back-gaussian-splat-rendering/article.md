# Front-to-Back Gaussian Splat Rendering

Also called: Gaussian Splat Sorting and Rendering

## Overview
Renders semi-transparent Gaussian splats in correct depth order to enable accurate alpha blending [S1, unofficial]. It differs from instanced rendering by using a CPU-side loop to issue sequential draw calls, ensuring the GPU processes splats in a specific sorted order rather than in parallel [S1, unofficial].

## How it works
**Inputs:** Centroids of all splats, covariance matrices (or 2D basis parameters), model-view and projection matrices, and the number of actual splats ($N$) plus padded splats [S1, unofficial].
**Outputs:** Rendered image with correct front-to-back alpha blending [S1, unofficial].
**Data Structures:** `centroid` (array of `vec3<f32>`), `covariance` (array of `vec3<f32>`), `basis` (array of `vec4<f32>`), `distance` (array of `u32`), and `id` (array of `u32` storing original indices) [S1, unofficial].
**Steps:**
1. **Compute Distances and Basis:** For each splat $i$, compute the projected 2D basis and the distance to the camera in a compute shader [S1, unofficial]. The distance is calculated as a monotonic proxy for depth and converted to an integer in the range $[0, 0xFFFFFFFF \gg 8]$ (24-bit precision) to serve as the sort key [S1, unofficial]. Padded splats are assigned the maximum distance value ($0xFFFFFFFF$) so they sort to the end of the array [S1, unofficial].
2. **GPU Radix Sort:** Sort the `distance` and `id` arrays in ascending order using a GPU radix sort algorithm [S1, unofficial]. The sort shifts associated data to maintain correspondence with the distance keys [S1, unofficial].
3. **Sequential Rendering Loop:** Iterate through the sorted splats and issue individual draw calls sequentially from the CPU [S1, unofficial]. The source implementation iterates from `actualSplatSize - 1` down to `0` [S1, unofficial]. Although the source labels this loop as "front-to-back rendering", iterating backwards through an ascending-sorted array draws farthest splats first [S1, unofficial]. Instanced rendering cannot be used because it does not guarantee instance rendering order, which is required for correct alpha blending of semi-transparent splats [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gaussian_splats(centroids, covariances, actual_splat_size):
    num_splats = len(centroids)
    basis = [None] * num_splats
    distance = [0] * num_splats
    id = list(range(num_splats))

    # 1. Compute distances and basis in a compute shader [S1, unofficial]
    for i in range(num_splats):
        basis[i] = project_basis(centroids[i], covariances[i]) # Standard 2D projection math [G]
        if i >= actual_splat_size:
            distance[i] = 0xFFFFFFFF
        else:
            # Convert depth to monotonic 24-bit integer [S1, unofficial]
            distance[i] = int(depth_to_clip_space(centroids[i]) * (0xFFFFFFFF >> 8)) & 0xFFFFFF
            id[i] = i

    # 2. GPU radix sort [S1, unofficial]
    # Sort distance and id arrays in ascending order, shifting associated data [S1, unofficial]
    sorted_pairs = sorted(zip(distance, id), key=lambda x: x[0])
    distance = [p[0] for p in sorted_pairs]
    id = [p[1] for p in sorted_pairs]

    # 3. Sequential rendering loop [S1, unofficial]
    # Set pipeline and bind groups once before the loop [S1, unofficial]
    bind_render_pipeline()
    bind_uniform_group(0, uniform_data_0)
    bind_uniform_group(1, uniform_data_1)
    bind_vertex_buffer(0, position_data)
    bind_vertex_buffer(1, id_data)

    for i in range(actual_splat_size - 1, -1, -1):
        draw_primitives(vertex_count=4, instance_count=1, first_vertex=0, first_instance=i)
```
**Parameters:** Distance precision is 24-bit ($[0, 0xFFFFFF]$) and padded splats use distance $0xFFFFFFFF$ [S1, unofficial].
**Edge Cases:** Padded splats must use the maximum distance value to ensure they sort last and are excluded from rendering [S1, unofficial]. The integer distance conversion must remain monotonic with actual depth to guarantee correct sorting [S1, unofficial].

## Operating characteristics
Time complexity is dominated by the GPU radix sort and $N$ sequential draw calls [G]. Memory complexity is $O(N)$ for distances, IDs, and bases [G]. Strengths include correct alpha blending for semi-transparent splats [S1, unofficial]. Limitations involve high CPU overhead from sequential draw calls, making instanced rendering unviable [S1, unofficial]. Use when depth ordering is critical and draw call overhead is acceptable [G].

## Background
Originated in WebGPU implementations of 2D Gaussian Splatting, leveraging existing GPU radix sort algorithms to reorder splats by camera distance for front-to-back rendering [S1, unofficial].

## Sources
[S1] WebGPU Unleashed: A Practical Tutorial, https://shi-yan.github.io/webgpuunleashed/Advanced/gaussian_splatting.html, fetched 2026-10-29 (unofficial)
