# Depth Rendering

Also called: Depth Map Rendering, Expected Depth

## Overview
Depth Rendering is a technique that visualizes the depth coordinate of the closest surface hit by a ray as grayscale intensity [S1, unofficial]. It solves the problem of generating a geometric representation of a scene from volumetric data by mapping the z-coordinate of the intersection point to pixel brightness [S1, unofficial]. Unlike [Iteration-Based Coloring](1244-iteration-based-coloring.md), which visualizes computational intensity (step count), Depth Rendering visualizes spatial position [S1, unofficial].

## How it works
**Inputs:**
- A voxel tree (e.g., Octree) containing `VoxelData` at leaf nodes [S1, unofficial].
- A `RenderContext` providing ray generation for each pixel $(x, y)$ [S1, unofficial].
- The tree's bounding box bounds `tree->min[2]` and `tree->max[2]` along the camera's z-axis [S1, unofficial].

**Outputs:**
- A texture array (RGBA) where each pixel stores a grayscale depth value [S1, unofficial].

**Data Structures:**
- `VoxelData`: Contains `morton` (uint64_t), `color` (vec3), and `normal` (vec3) [S1, unofficial].
- `TreeTraverser`: Manages ray traversal through the tree structure [S1, unofficial].

**Parameters:**
- `tree->max[2]`: Maximum z-bound of the voxel grid [S1, unofficial].
- `tree->min[2]`: Minimum z-bound of the voxel grid [S1, unofficial].

**Algorithm:**
1.  Initialize parallel execution threads using OpenMP [S1, unofficial].
2.  Iterate over all pixels $(x, y)$ in parallel [S1, unofficial].
3.  For each pixel, generate a ray using `rc.getRayForPixel(x, y)` [S1, unofficial].
4.  Initialize a `TreeTraverser` with the ray and the voxel tree [S1, unofficial].
5.  Traverse the tree:
    -   While the traverser is not terminated:
        -   If the current node is a leaf and contains data (`hasData()`), break the loop [S1, unofficial].
        -   Otherwise, step to the next node (`t.step()`) [S1, unofficial].
6.  Retrieve the hit position `pos` from the traverser (`t.getCurrentPosition()`) [S1, unofficial].
7.  Compute the depth factor `factor` by normalizing the absolute z-coordinate of the hit position against the tree's z-bounds [S1, unofficial]:
    $$ \text{factor} = \frac{|pos[2]|}{|tree \rightarrow \text{max}[2]| - |tree \rightarrow \text{min}[2]|} $$
8.  Compute grayscale color components $r, g, b$ using the factor [S1, unofficial]:
    $$ r = 255 - (255 \times \text{factor}) $$
    $$ g = 255 - (255 \times \text{factor}) $$
    $$ b = 255 - (255 \times \text{factor}) $$
9.  Write the color to the texture array at the pixel's index [S1, unofficial].
10. Set the alpha channel to 1 (opaque) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_depth(tree, rc, texture_array):
    # Initialize OpenMP threads [S1, unofficial]
    num_threads = omp_get_num_procs()
    omp_set_num_threads(num_threads)

    # Parallel pixel loop [S1, unofficial]
    for y in range(rc.n_y):
        for x in range(rc.n_y):
            index = y * (rc.n_y * 4) + x * 4
            
            # Initialize ray traverser [S1, unofficial]
            ray = rc.get_ray_for_pixel(x, y)
            t = TreeTraverser(tree, ray)
            
            # Traverse tree [S1, unofficial]
            while not t.is_terminated():
                current_node = t.get_current_node()
                if current_node.is_leaf() and current_node.has_data():
                    break
                t.step()
            
            # Get hit position [S1, unofficial]
            pos = t.get_current_position()
            
            # Compute depth factor [S1, unofficial]
            # Note: Source uses abs() on bounds and position [S1, unofficial]
            z_min = abs(tree.max[2])
            z_max = abs(tree.min[2])
            z_pos = abs(pos[2])
            
            denominator = z_max - z_min
            if denominator == 0:
                factor = 0.0
            else:
                factor = z_pos / denominator
            
            # Compute grayscale color [S1, unofficial]
            r = 255 - (255 * factor)
            g = 255 - (255 * factor)
            b = 255 - (255 * factor)
            
            # Write color [S1, unofficial]
            texture_array[index] = int(r)
            texture_array[index + 1] = int(g)
            texture_array[index + 2] = int(b)
            
            # Set alpha to 1 [S1, unofficial]
            texture_array[index + 3] = 1

# Helper classes assumed to be defined elsewhere [S1, unofficial]
class TreeTraverser:
    def __init__(self, tree, ray): pass
    def is_terminated(self): pass
    def get_current_node(self): pass
    def step(self): pass
    def get_current_position(self): pass

class RenderContext:
    def __init__(self, n_y): self.n_y = n_y
    def get_ray_for_pixel(self, x, y): pass

class VoxelTree:
    def __init__(self):
        self.max = [0.0, 0.0, 0.0]
        self.min = [0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
-   **Division by Zero:** If `tree->max[2]` equals `tree->min[2]`, the denominator in the depth factor calculation is zero. The implementation must handle this (e.g., default factor to 0) [S1, unofficial].
-   **Termination:** The loop relies on `t.isTerminated()` and leaf node checks. If the ray misses the volume entirely, the traverser must terminate correctly to avoid accessing invalid memory [S1, unofficial].
-   **Coordinate System:** The formula uses absolute values for z-coordinates. This assumes a specific camera orientation where depth is represented by the magnitude of the z-component [S1, unofficial].

## Subtopics

### Logarithmic Depth Rendering
A variant that normalizes the logarithmic distance traveled by the ray rather than linear depth [S3, unofficial]. It calculates the distance $d = |p_i - p_0|$ and applies $\log(d)$, normalizing the result to [0, 1] [S3, unofficial]. Brighter pixels indicate further travel distance [S3, unofficial]. This is useful for scenes with large depth ranges where linear mapping loses precision for distant objects [S3, unofficial].

### Expected Depth Rendering
A probabilistic formulation used in neural rendering contexts, calculating the expected depth along the camera axis [S2]. It weights samples by their ray-termination probability [S2]. The formula is:
$$ \hat{D}(r) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) t_i $$
where $\hat{D}(r)$ is the expected depth, $T_i$ is the transmittance, $\sigma_i$ is density, $\delta_i$ is step size, and $t_i$ is the depth of sample $i$ [S2]. This method provides a soft depth estimate suitable for differentiable rendering and training [S2].

## Operating characteristics
-   **Time Complexity:** $O(P \cdot S)$, where $P$ is the number of pixels and $S$ is the average number of steps per ray [S1, unofficial]. Parallelization reduces wall-clock time linearly with thread count [S1, unofficial].
-   **Memory Complexity:** $O(P)$ for the output texture array [S1, unofficial]. The tree structure memory is shared [S1, unofficial].
-   **Strengths:** Simple implementation; direct geometric visualization; parallelizable [S1, unofficial].
-   **Limitations:** Linear mapping may compress distant details; does not account for surface normals or lighting [S1, unofficial].
-   **When to use:** When a quick geometric overview or depth map for further processing is needed [S1, unofficial].
-   **When not to use:** When surface orientation or lighting effects are required (use [Depth Shading](11210-depth-shading.md) or standard shading) [S2].

## Background
Originating from CPU-based voxel raycasting implementations, Depth Rendering is a fundamental technique for visualizing volumetric data [S1, unofficial]. It is widely used in view synthesis and 3D representations as a source of geometric supervision, often compared with LiDAR depth or Structure from Motion point clouds [S2]. The expected depth formulation is particularly relevant in modern Neural Radiance Fields (NeRFs) for enforcing geometric consistency [S2].

## Sources
[S1] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S3] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
