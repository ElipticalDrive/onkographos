# Volume Occupancy Map Skip

Also called: Empty Voxel Skip, 空体素跳过技术

## Overview
Volume Occupancy Map Skip is a rendering optimization that accelerates ray traversal in sparse volumetric data by bypassing empty regions [S1, unofficial]. It builds on [Two-stage Ray Marching with Empty-Space Skipping](2985-two-stage-ray-marching-with-empty-space-skipping.md) by using a preprocessed occupancy map to jump directly from one non-empty voxel to the next, avoiding density evaluations in empty space [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Ray origins and directions, a preprocessed Volume Occupancy Map, and the volume bounding box [S1, unofficial].
*   Output: Traversal path or accumulated color/transmittance (integration is handled by the standard volume rendering pipeline) [G].

**Data Structures:**
*   **Volume Occupancy Map:** A 3D binary array aligned with the density grid, where `1` indicates an occupied voxel and `0` indicates an empty voxel [S2].

**Algorithm Steps:**
1.  **Preprocessing:** Analyze the volumetric dataset to determine voxel occupancy. Construct the occupancy map by marking voxels as occupied if their density exceeds a threshold, otherwise empty [S2]. For dynamic scenes, update the mask based on empty voxels determined from multiple static scenes [S2].
2.  **Ray-Box Intersection:** Compute the entry ($t_{min}$) and exit ($t_{max}$) distances of each ray against the volume bounding box [G].
3.  **Initialization:** Set current traversal distance $t = t_{min}$, accumulated color $C = 0$, and transmittance $T = 1.0$ [G].
4.  **Traversal Loop:** While $t < t_{max}$ and $T > \text{threshold}$:
    a. Compute current ray position $P = O + t \cdot D$ [G].
    b. Map $P$ to voxel coordinates $v = \lfloor P / \text{voxel\_size} \rfloor$ [G].
    c. Check occupancy: If $Map[v] == 0$, calculate the distance to the next voxel boundary along the ray direction and advance $t$ by that distance, skipping sampling [S1, unofficial].
    d. If $Map[v] == 1$, sample the density field and composite color/opacity using standard volume rendering integration [G]. Advance $t$ by the configured step size [S1, unofficial].
5.  **Termination:** Exit the loop when the ray leaves the bounding box or transmittance drops below the threshold [G].

**Formulas:**
*   Occupancy Check: $Occupancy(v) = 1$ if $\rho(v) > \epsilon$, else $0$, where $\rho(v)$ is the density at voxel $v$ and $\epsilon$ is a small threshold [G].
*   Skip Distance: $t_{skip} = \min_{i \in \{x,y,z\}, D_i \neq 0} \frac{B_i - P_i}{D_i}$, where $P_i$ is the current position component, $D_i$ is the direction component, and $B_i$ is the coordinate of the next grid plane along $D_i$ [G].

**Parameters:**
*   **Step Size:** Typically set to 0.5 voxel spacing to balance detail and performance in medical imaging [S1, unofficial].
*   **Threshold ($\epsilon$):** Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point comparisons for occupancy should use a small epsilon to avoid missing thin structures due to numerical noise [G].
*   **Boundaries:** Ensure the occupancy map covers the entire volume bounding box and handle rays exiting the box correctly via ray-box intersection [G].
*   **Dynamic Scenes:** For dynamic scenes, the occupancy map must be updated efficiently based on multiple static scenes [S2].
*   **Sparse Data:** If the data is extremely sparse, a flat occupancy map may consume significant memory, though the method is designed for sparse clouds and large volumes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_occupancy_map_skip(rays, occupancy_map, voxel_size=1.0, box_min=[0,0,0], box_max=[100,100,100]):
    # rays: list of (origin: vec3, direction: vec3)
    # occupancy_map: 3D binary array (1=occupied, 0=empty)
    # box_min, box_max: volume bounding box corners
    rendered = []
    for origin, direction in rays:
        # [G] Standard ray-box intersection
        t_min = -float('inf')
        t_max = float('inf')
        for i in range(3):
            if direction[i] == 0:
                if origin[i] < box_min[i] or origin[i] > box_max[i]:
                    t_min = 1.0; t_max = 0.0; break
            else:
                t1 = (box_min[i] - origin[i]) / direction[i]
                t2 = (box_max[i] - origin[i]) / direction[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        if t_max < t_min:
            rendered.append(0.0)
            continue

        t = t_min
        accumulated_color = [0.0, 0.0, 0.0]
        transmittance = 1.0
        threshold = 0.01
        while t < t_max and transmittance > threshold:
            pos = [origin[i] + t * direction[i] for i in range(3)]
            voxel = [int(pos[i] / voxel_size) for i in range(3)]
            if occupancy_map[voxel] == 0:
                # Skip empty: advance to next voxel boundary along ray
                dist = float('inf')
                for i in range(3):
                    if direction[i] != 0:
                        next_boundary = (voxel[i] + 1) * voxel_size if direction[i] > 0 else voxel[i] * voxel_size
                        d = (next_boundary - pos[i]) / direction[i]
                        if d > 0:
                            dist = min(dist, d)
                t += dist
            else:
                # [G] Sample density and composite using standard volume rendering integration
                density = 0.5 # Placeholder for density_field[voxel]
                alpha = 1.0 - exp(-density * voxel_size)
                color_sample = [0.8, 0.2, 0.1] # Placeholder for RGB sample
                accumulated_color = [accumulated_color[i] + color_sample[i] * transmittance * alpha for i in range(3)]
                transmittance *= (1.0 - alpha)
                t += voxel_size
        rendered.append(accumulated_color)
    return rendered
```

## Subtopics

### Voxel skipping
An efficiency optimization used in training neural radiance fields (e.g., ViSNeRF) to skip sampling at empty voxels along valid rays [S2]. It creates a binary mask volume after an initial training stage to record empty voxels, improving subsequent training efficiency [S2]. For dynamic scenes, the mask is updated based on empty voxels from multiple static scenes [S2].

## Operating characteristics
*   **Time Complexity:** The underlying 3D-DDA traversal has a time complexity of $O(n)$, where $n$ is the number of voxels traversed, compared to $O(N^3)$ for brute force traversal [S1, unofficial]. Skipping empty voxels reduces the effective $n$ for sparse data.
*   **Memory Complexity:** $O(V)$ where $V$ is the total number of voxels in the grid, required to store the occupancy map [S1, unofficial].
*   **Performance:** In a medical imaging project, this technique increased rendering frame rate by 3.2x [S1, unofficial].
*   **Strengths:** Simple to implement; effective for sparse data; reduces expensive density evaluations [S1, unofficial].
*   **Limitations:** Requires preprocessing; memory overhead for the occupancy map; less effective for dense data [S1, unofficial].
*   **When to use:** Sparse volumetric data (e.g., atmospheric clouds, medical CT with large empty regions) [S1, unofficial].
*   **When not to use:** Dense volumetric data where most voxels are occupied; memory-constrained environments [S1, unofficial].

## Background
The technique is described in the context of volume rendering optimizations, specifically for sparse data like atmospheric clouds or medical imaging [S1, unofficial]. It cites a medical imaging project where it improved frame rates [S1, unofficial]. A similar concept ("Voxel skipping") is applied in ViSNeRF for dynamic volumetric scenes, using a mask volume to skip empty voxels during training [S2]. The concept builds on earlier ray traversal algorithms like 3D-DDA [S1, unofficial].

## Sources
[S1] 体渲染中的体素遍历技术:从理论到实践-百度开发者中心, https://developer.baidu.com/article/detail.html?id=6975905, fetched 2026-10-25 (unofficial)
[S2] ViSNeRF: Efficient Multidimensional Neural Radiance Field Representation for Visualization Synthesis of Dynamic Volumetric Scenes, https://doi.org/10.1109/pacificvis64226.2025.00029, fetched 2026-10-26
