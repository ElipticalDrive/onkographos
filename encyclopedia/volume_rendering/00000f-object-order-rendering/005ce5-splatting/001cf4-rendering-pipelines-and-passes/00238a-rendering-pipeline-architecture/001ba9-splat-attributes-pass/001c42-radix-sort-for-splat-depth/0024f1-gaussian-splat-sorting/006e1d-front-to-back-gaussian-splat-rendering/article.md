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
2. **GPU Radix Sort:** Sort the `distance`, `id`, and `basis` arrays in ascending order using a GPU radix sort algorithm [S1, unofficial]. The sort key is the integer distance, and the sort is stable to preserve relative order for splats at identical depths [G].
3. **Sequential Rendering Loop:** Iterate through the sorted splats and issue individual draw calls sequentially from the CPU [S1, unofficial]. The source implementation iterates from `actualSplatSize - 1` down to `0` [S1, unofficial]. Although the source labels this loop as "front-to-back rendering", iterating backwards through an ascending-sorted array draws farthest splats first [S1, unofficial]. Instanced rendering cannot be used because it does not guarantee instance rendering order, which is required for correct alpha blending of semi-transparent splats [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# 1. Compute distances and basis in a compute shader [S1, unofficial]
for i in range(total_splats):
    basis[i] = compute_projected_basis(centroid[i], covariance[i], model_view, projection)
    if is_padded(i):
        distance[i] = 0xFFFFFFFF
    else:
        distance[i] = float_to_uint24(monotonic_depth(centroid[i]))
        id[i] = i

# 2. GPU radix sort [S1, unofficial]
distance, id, basis = radix_sort(distance, id, basis)

# 3. Sequential rendering loop [S1, unofficial]
for i in range(actual_splat_size - 1, -1, -1):
    set_pipeline(splat_pipeline)
    set_bind_group(0, splat_uniform_bind_group_0)
    set_bind_group(1, splat_uniform_bind_group_1)
    set_vertex_buffer(0, splat_position_buffer)
    set_vertex_buffer(1, id_buffer)
    draw(vertex_count=4, instance_count=1, first_vertex=0, first_instance=i)
```
**Parameters:** Distance precision is 24-bit ($[0, 0xFFFFFF]$) and padded splats use distance $0xFFFFFFFF$ [S1, unofficial].
**Edge Cases:** Padded splats must use the maximum distance value to ensure they sort last and are excluded from rendering [S1, unofficial]. The integer distance conversion must remain monotonic with actual depth to guarantee correct sorting [S1, unofficial].

## Operating characteristics
Time complexity is dominated by the GPU radix sort and $N$ sequential draw calls [G]. Memory complexity is $O(N)$ for distances, IDs, and bases [G]. Strengths include correct alpha blending for semi-transparent splats [S1, unofficial]. Limitations involve high CPU overhead from sequential draw calls, making instanced rendering unviable [S1, unofficial]. Use when depth ordering is critical and draw call overhead is acceptable [G].

## Background
Originated in WebGPU implementations of 2D Gaussian Splatting, leveraging existing GPU radix sort algorithms to reorder splats by camera distance for front-to-back rendering [S1, unofficial].

## Sources
[S1] WebGPU Unleashed: A Practical Tutorial, https://shi-yan.github.io/webgpuunleashed/Advanced/gaussian_splatting.html, fetched 2026-10-29 (unofficial)
