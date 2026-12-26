# CPU-Based Splat Sorting

Also called: Splat Sort, WebGL-based Rendering Framework with Decoupled Sorting, WebWorker Splat Sort

## Overview
CPU-Based Splat Sorting is a method for reordering 3D Gaussian splats by depth to enable correct front-to-back alpha blending, typically offloaded to a background thread (such as a WebWorker) to decouple sorting from the main rendering loop [S1, unofficial][S2, unofficial][S3]. It solves the non-commutative nature of alpha-compositing by ensuring splats are drawn in the correct visibility order, addressing the performance bottleneck of sorting millions of splats on the main thread [S1, unofficial][S3]. Unlike GPU-based alternatives like Bitonic Sort, it avoids the overhead of complex parallel sorting algorithms on the GPU, allowing the GPU to focus exclusively on rasterization [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `viewProj`: A 4x4 view-projection matrix ($glm::mat4$) [S2, unofficial].
  - `positions`: A pointer to an array of interleaved 3D coordinates ($const\ float*$) [S2, unofficial].
  - `vertexCount`: The number of splats ($uint32_t$) [S2, unofficial].
- **Outputs:**
  - `depthIndex`: A vector of indices ($std::vector<uint32_t>$ or equivalent) containing the original splat indices sorted by depth from front (smallest depth) to back (largest depth) [S2, unofficial].

**Data Structures:**
- **Splat Pair:** A structure or tuple storing `{depth, original_index}` [S2, unofficial]. The `depth` is a floating-point value representing the projected Z-depth [S2, unofficial]. The `original_index` is the integer index of the splat in the original input array [S2, unofficial].

**Steps:**
1. **Depth Calculation:** For each splat $i$ with 3D position $\mathbf{p}_i = (x_i, y_i, z_i)$:
   - Construct a homogeneous vector $\mathbf{v}_i = (x_i, y_i, z_i, 1.0)$ [S2, unofficial].
   - Transform using the view-projection matrix: $\mathbf{p}'_i = \mathbf{V}_{proj} \cdot \mathbf{v}_i$ [S2, unofficial].
   - Extract the projected depth $d_i$ using perspective division:
     $$ d_i = \frac{p'_i.z}{p'_i.w} $$
     [S2, unofficial]
2. **Pair Creation:** Create a list of pairs $L = [(d_0, 0), (d_1, 1), \dots, (d_{N-1}, N-1)]$, where $N$ is `vertexCount` [S2, unofficial].
3. **Sorting:** Sort the list $L$ in ascending order of $d_i$ using a comparison function:
   ```python
   def compare(a, b):
       return a.first < b.first
   ```
   This orders splats from nearest (front) to farthest (back) [S2, unofficial].
4. **Index Extraction:** Extract the `original_index` from each pair in the sorted list to form the output `depthIndex` vector [S2, unofficial].

**Parameters:**
- **Integer-Based Sort:** A boolean parameter (`integerBasedSort`) [S4, unofficial]. If `false`, forces a slower floating-point based splat sort [S4, unofficial]. Used to handle scenes with large dimensions or high splat density where integer sort fails [S4, unofficial].
- **Distance Map Precision:** A parameter (`splatSortDistanceMapPrecision`) that adjusts the precision for the distance map in splat sort [S4, unofficial]. Larger values reduce performance but alleviate visual artifacts from low precision [S4, unofficial].

**Edge Cases and Pitfalls:**
- **Rapid Camera Movement:** Rapid changes in camera orientation (e.g., jumping between opposite sides) cause momentary artifacts because the Z-order does not update fast enough relative to the render loop [S1, unofficial].
- **Large Dimensions:** Scenes with very large dimensions may crash with an "Index out of bounds" error from the splat sort [S4, unofficial]. Changing precision or integer-based sort settings usually does not help [S4, unofficial].
- **Latency:** The asynchronous nature means the sorting result may be stale if the camera moves significantly between the sort completion and the render frame [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cpu_splat_sort(view_proj_matrix, positions, vertex_count):
    """
    Sorts splats by depth on the CPU.
    
    Args:
        view_proj_matrix: 4x4 matrix stored in column-major order (list of lists)
        positions: List of [x, y, z] tuples
        vertex_count: Integer number of splats
        
    Returns:
        sorted_indices: List of integers representing original indices sorted by depth
    """
    depth_index_pairs = []
    
    for i in range(vertex_count):
        x, y, z = positions[i]
        
        # Homogeneous coordinate v = (x, y, z, 1.0)
        # Matrix multiplication p' = V * v (column-major layout: matrix[col][row])
        px = view_proj_matrix[0][0]*x + view_proj_matrix[1][0]*y + view_proj_matrix[2][0]*z + view_proj_matrix[3][0]
        py = view_proj_matrix[0][1]*x + view_proj_matrix[1][1]*y + view_proj_matrix[2][1]*z + view_proj_matrix[3][1]
        pz = view_proj_matrix[0][2]*x + view_proj_matrix[1][2]*y + view_proj_matrix[2][2]*z + view_proj_matrix[3][2]
        pw = view_proj_matrix[0][3]*x + view_proj_matrix[1][3]*y + view_proj_matrix[2][3]*z + view_proj_matrix[3][3]
        
        # Perspective division for depth
        depth = float('inf') if pw == 0.0 else pz / pw
            
        depth_index_pairs.append((depth, i))
        
    # Sort by depth (ascending)
    depth_index_pairs.sort(key=lambda pair: pair[0])
    
    # Extract indices
    sorted_indices = [pair[1] for pair in depth_index_pairs]
    
    return sorted_indices
```

## Subtopics

### [Splat Sorting Key Calculation](2106-splat-sorting-key-calculation.md)
This method calculates a scalar key for each 3D Gaussian splat to determine the rendering order, typically for front-to-back alpha blending. It combines the splat's projected size and opacity to prioritize "important" splats (large and opaque) to be drawn first, ensuring correct accumulation of color and alpha.

### [CPU Fallback Sort Path](5586-cpu-fallback-sort-path.md)
The CPU Fallback Sort Path is a rendering strategy that performs splat sorting on the CPU when GPU-based compute sorting is disabled or unavailable. It serves as a portable alternative to GPU sorting algorithms by offloading the sorting work to a background thread. It is distinct from the standard GPU sort path by utilizing shader-readable structured buffers rather than append/unordered access views (UAVs) for data transfer.

### WASM/SIMD CPU Splat Sorting
Sorting splats by distance from camera for correct alpha blending [S4, unofficial]. Implemented in C++ using WASM SIMD instructions for CPU, or using transform feedback for partial GPU acceleration [S4, unofficial].

## Operating characteristics
- **Time Complexity:** The sorting step is $O(N \log N)$ for comparison-based sorts (e.g., Quicksort/Mergesort) [S1, unofficial].
- **Performance:** Sorting ~1 million splats on a CPU takes approximately 150ms, resulting in a sorting throughput of roughly 4fps, while the main render loop runs at 60fps [S1, unofficial].
- **Memory Complexity:** Requires $O(N)$ memory to store the depth-index pairs and the sorted index array [S2, unofficial].
- **Strengths:** Decouples sorting from rendering, allowing the GPU to focus on rasterization [S1, unofficial]. It is cross-platform and does not require CUDA or specific GPU compute capabilities [S3]. It breaks through the 120 display FPS limit in the rendering loop by asynchronous execution [S3].
- **Limitations:** High latency (150ms) causes visual artifacts during rapid camera movement [S1, unofficial]. GPU alternatives like Bitonic Sort require complex parallel implementations and split GPU time between sorting and rendering [S1, unofficial]. Scenes with very large dimensions may crash [S4, unofficial].
- **When to use:** When GPU sorting is unavailable, too complex to implement, or when cross-platform browser-based rendering is required [S3].
- **When not to use:** When high-frequency camera movement is expected and low-latency sorting is critical, or when rendering millions of splats with strict real-time constraints on low-end hardware [S1, unofficial].

## Background
Originating from the need to render 3D Gaussian Splatting (3DGS) in web browsers without external dependencies, CPU-based splat sorting was adopted as a decoupled sorting strategy in frameworks like Flux-GS and antimatter15/splat [S1, unofficial][S3]. Traditional CUDA-dependent pipelines are not cross-platform, and standard alpha-compositing is non-commutative, requiring correct sorting [S3]. Early experiments with stochastic transparency and weighted blended order-independent transparency were discarded due to visual artifacts [S1, unofficial]. The method was popularized by implementations using WebWorkers to offload the sorting of millions of Gaussians to the CPU, enabling real-time rendering in WebGL [S3].

## Sources
[S1] antimatter15/splat, https://github.com/antimatter15/splat, fetched 2026-10-27 (unofficial)
[S2] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
[S3] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S4] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
