# Gaussian Splat Sorting

Also called: Clip-space w depth sorting, Tile-based sorting using clip-space w

## Overview
Gaussian Splat Sorting sorts 3D Gaussian splats front-to-back within screen-space tiles to enable correct alpha blending [S1, unofficial]. It differs from its parent method, Radix Sort for Splat Depth, by using a monotonic projection of clip-space $w$ as a depth proxy rather than raw view-space depth, and by packing the tile ID directly into the sort key to facilitate tile-based processing [S1, unofficial].

## How it works
**Inputs:**
- Splat attributes: clip-space position $(x, y, z, w)$ and unique splat ID [G].
- Tile assignment for each splat [G].

**Outputs:**
- Sorted list of splat IDs per tile, ordered from nearest (smallest depth) to farthest [G].

**Data Structures:**
- `sort_keys`: Array of 32-bit unsigned integers. Each element is a 32-bit key [G].
- `sort_values`: Array of 32-bit unsigned integers. Each element stores the corresponding splat ID [G].
- Layout of `sort_keys`:
  - Bits 31–16: Tile ID (16 bits) [S1, unofficial].
  - Bits 15–0: Quantized depth (16 bits) [S1, unofficial].

**Steps:**
1. **Calculate View Depth:** Compute the view-space depth proxy using the clip-space $w$ component [S1, unofficial]:
   $$ d_{\text{view}} = \max(0.0, w) $$
2. **Normalize Depth:** Map the view depth to the range $[0, 1]$ using a rational function that maps $[0, \infty)$ to $[0, 1)$ [S1, unofficial]:
   $$ d_{01} = \frac{d_{\text{view}}}{1.0 + d_{\text{view}}} $$
3. **Quantize Depth:** Convert the normalized depth to a 16-bit unsigned integer [S1, unofficial]:
   $$ d_{16} = \left\lfloor d_{01} \times 65535.0 \right\rfloor \ \& \ 0\text{xFFFF} $$
4. **Create Sort Key:** Combine the tile ID and quantized depth into a single 32-bit key [S1, unofficial]:
   $$ \text{key} = (\text{tile\_id} \ll 16) \ | \ d_{16} $$
5. **Store for Sorting:** Store the key and the splat ID in the respective sort buffers at the current buffer offset [S1, unofficial]:
   $$ \text{sort\_keys}[\text{sort\_buffer\_offset}] = \text{key} $$
   $$ \text{sort\_values}[\text{sort\_buffer\_offset}] = \text{splat\_id} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sort_keys(splat_clip_positions, splat_ids, tile_ids, sort_keys, sort_values):
    sort_buffer_offset = 0
    for i in range(len(splat_ids)):
        clip_pos = splat_clip_positions[i]
        splat_id = splat_ids[i]
        tile_id = tile_ids[i]
        
        view_depth = max(0.0, clip_pos.w)
        depth01 = view_depth / (1.0 + view_depth)
        depth = int(depth01 * 65535.0) & 0xFFFF
        key = (tile_id << 16) | depth
        
        sort_keys[sort_buffer_offset] = key
        sort_values[sort_buffer_offset] = splat_id
        sort_buffer_offset += 1
```

**Parameters:**
- Tile ID size: 16 bits (supports up to 65,536 tiles) [S1, unofficial].
- Depth quantization: 16 bits [S1, unofficial].
- Depth normalization function: $f(x) = x / (1 + x)$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Reverse-Z:** The use of $\max(0.0, w)$ and the specific normalization function ensures that larger $w$ values are handled consistently as a distance proxy [S1, unofficial].
- **Precision:** Quantizing to 16 bits may cause depth collisions for splats at similar depths [G].
- **Tile ID Overflow:** If the number of tiles exceeds 65,536, the tile ID will overflow the 16-bit field [G].

## Subtopics

### [Tile-based Gaussian Sorting with Comparison-Free Sorter](9983-tile-based-gaussian-sorting-with-comparison-free-sorter.md)
A hardware sorting module that outputs the current maximum depth in a linear delay, tailored for alpha-blending consumption. It differs from pipelined heap designs by emitting `<tile-id, depth>` keys and consuming tiles front-to-back, yielding fixed per-output latency and avoiding $O(\log n)$ priority-queue operations.

### [Front-to-Back Gaussian Splat Rendering](21510-front-to-back-gaussian-splat-rendering.md)
Renders semi-transparent Gaussian splats in correct depth order to enable accurate alpha blending. It differs from instanced rendering by using a CPU-side loop to issue sequential draw calls, ensuring the GPU processes splats in a specific sorted order rather than in parallel.

## Operating characteristics
- **Time Complexity:** Sorting is $O(N \log N)$ or $O(N)$ depending on the underlying sort algorithm (e.g., radix sort) [G]. The key creation is $O(1)$ per splat [G].
- **Memory Complexity:** $O(N)$ for storing keys and values [G].
- **Strengths:** Simple to implement, uses standard integer sorting, handles reverse-z projection via $w$-based proxy [G].
- **Limitations:** 16-bit depth quantization may lead to sorting artifacts for closely spaced splats [G]. Tile ID limit of 65,536 [G].
- **When to use:** When correct alpha blending is required for semi-transparent splats and tile-based processing is used [G].
- **When not to use:** When high-precision depth sorting is critical and tile-based processing is not feasible [G].

## Background
Originated in the context of 3D Gaussian Splatting (3DGS) rendering, specifically in the Godot Gaussian Splatting implementation [S1, unofficial]. The method leverages the properties of clip-space $w$ to avoid expensive view-space depth calculations [S1, unofficial].

## Sources
[S1] ReconWorldLab/godot-gaussian-splatting, https://github.com/ReconWorldLab/godot-gaussian-splatting, fetched 2026-10-27 (unofficial)
