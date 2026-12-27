# Chebyshev Distance Map Empty Space Skipping

Also called: Chebychev distance maps for empty-space skipping, Chebyshev Distance ESS, Chebyshev Distance Empty Space Skipping, Isotropic Chebyshev Distance Map

## Overview
Chebyshev Distance Map Empty Space Skipping is a ray traversal acceleration technique that uses a pre-computed distance map to skip multiple empty blocks in a single step, addressing the limitation of standard occupancy map methods which typically skip only one block per sample [S2]. It differs from Block ESS by using the distance value $D$ to calculate a variable skip length, allowing the ray to jump over large empty regions efficiently [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** An occupancy map (boolean grid indicating occupied/empty voxels based on a transfer function threshold) [S1, S2].
*   **Output:** A Chebyshev distance map texture and a ray traversal step calculation that uses this map to determine skip lengths [S1, S2].

**Data Structures:**
*   **Occupancy Map:** A 3D grid where occupied voxels are set to 255 and empty voxels are 0 [S1].
*   **Distance Map:** A 3D texture with format `uimage3D` and channel type `r8ui` (unsigned 8-bit integer) [S1]. Distances are stored as unsigned 8-bit integers, limiting the maximum representable distance to 255 [S1].
*   **Swap Image:** A temporary 3D texture of the same dimensions and format as the distance map, used during the generation process to store intermediate results [S1].

**Algorithm: Distance Map Generation**
The distance map is generated from the occupancy map using a GPU-accelerated adaptation of the Saito and Toriwaki algorithm [S1, S2]. The process consists of three sequential 1D passes that are trivially parallelized [S1].

1.  **First Transformation (Rows/X-axis):**
    *   Initialize a distance variable $D_1$ from the occupancy map at the current position [S1].
    *   **Forward Pass:** Iterate $x$ from 1 to $\text{dim}.x - 1$ [S1]. Update $D = \min(D_1 + 1, \text{occupancy}(x))$ and store $D$ in the distance map [S1]. Update $D_1 = D$.
    *   **Backward Pass:** Iterate $x$ from $\text{dim}.x - 2$ down to 0 [S1]. Update $D = \min(D_1 + 1, \text{distance\_map}(x))$ and store $D$ in the distance map [S1]. Update $D_1 = D$.
    *   *Note:* The occupancy map can be overwritten by the distance map during this pass if bound as the same texture [S1].

2.  **Second Transformation (Columns/Y-axis):**
    *   For each voxel, perform a zig-zag search outwards along the y-axis to find the minimum distance [S1].
    *   Read the current distance $D$ from the output of the first transformation [S1].
    *   Iterate $n$ from 1 to $D-1$. Check neighbors at $y-n$ and $y+n$.
    *   Update $D = \min(D, \max(n, D_n))$, where $D_n$ is the distance value loaded from the neighbor at offset $n$ [S1].
    *   Store the result in the **swap image** [S1].

3.  **Third Transformation (Slices/Z-axis):**
    *   Similar to the second transformation but operates on the z-axis [S1].
    *   Read distances from the **swap image** [S1].
    *   Write the final Chebyshev distance to the **distance map** [S1].

**Algorithm: Ray Traversal with Distance Map**
During rendering, the ray sampler reads the Chebyshev distance $D$ from the distance map at the current block location [S2]. This $D$ represents the distance to the nearest occupied block [S1]. The number of steps $\Delta \mathbf{i}$ to skip is calculated using the vectorized formula [S1, S2]:

$$ \Delta \mathbf{i} = \lceil (\text{step}(-\Delta \mathbf{u}) + \text{sgn}(\Delta \mathbf{u}) \cdot D + \lfloor \mathbf{u} \rfloor - \mathbf{u}) / \Delta \mathbf{u} \rceil $$

Where:
*   $\mathbf{u}$ is the current ray position in block coordinates [S1].
*   $\Delta \mathbf{u}$ is the ray direction vector in block coordinates [S1].
*   $D$ is the Chebyshev distance value sampled from the map [S1, S2].
*   $\text{step}(x)$ is 0 if $x < 0$, else 1 [G].
*   $\text{sgn}(x)$ is -1, 0, or 1 [G].
*   $\lfloor \mathbf{u} \rfloor$ is the floor of $\mathbf{u}$ [G].

If $\Delta \mathbf{u}_j > 0$, the step for dimension $j$ is $\lceil (D + \lfloor \mathbf{u}_j \rfloor - \mathbf{u}_j) / \Delta \mathbf{u}_j \rceil$. Otherwise, it is $\lceil (1 - D + \lfloor \mathbf{u}_j \rfloor - \mathbf{u}_j) / \Delta \mathbf{u}_j \rceil$ [S1]. The final step count is clamped to be at least 1 [S2].

**Parameters and Edge Cases:**
*   **Max Distance:** Limited to 255 due to `r8ui` storage [S1].
*   **Transfer Function Dependency:** The distance map depends on the transfer function threshold used to generate the occupancy map and must be regenerated if the threshold changes [S3, unofficial].
*   **Memory Overhead:** Requires a swap image during generation, doubling memory requirements compared to a simple occupancy map approach [S1].

**Pseudocode: Distance Map Generation**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_chebyshev_distance_map(occupancy: uimage3D, distance_map: uimage3D, swap: uimage3D, dim: ivec3):
    # Pass 1: X-axis (rows)
    for y in range(dim.y):
        for z in range(dim.z):
            d1 = occupancy[0, y, z]
            distance_map[0, y, z] = d1
            for x in range(1, dim.x):
                d = min(d1 + 1, occupancy[x, y, z])
                distance_map[x, y, z] = d
                d1 = d
            d1 = distance_map[dim.x - 1, y, z]
            for x in range(dim.x - 2, -1, -1):
                d = min(d1 + 1, distance_map[x, y, z])
                distance_map[x, y, z] = d
                d1 = d

    # Pass 2: Y-axis (columns)
    for x in range(dim.x):
        for z in range(dim.z):
            for y in range(dim.y):
                d = distance_map[x, y, z]
                n = 1
                while n < d:
                    if y >= n:
                        d_n = distance_map[x, y - n, z]
                        d = min(d, max(n, d_n))
                    if y + n < dim.y and n < d:
                        d_n = distance_map[x, y + n, z]
                        d = min(d, max(n, d_n))
                    n += 1
                swap[x, y, z] = d

    # Pass 3: Z-axis (slices)
    for x in range(dim.x):
        for y in range(dim.y):
            for z in range(dim.z):
                d = swap[x, y, z]
                n = 1
                while n < d:
                    if z >= n:
                        d_n = swap[x, y, z - n]
                        d = min(d, max(n, d_n))
                    if z + n < dim.z and n < d:
                        d_n = swap[x, y, z + n]
                        d = min(d, max(n, d_n))
                    n += 1
                distance_map[x, y, z] = d
```

## Subtopics

### Anisotropic Chebyshev Distance Map
A variant that uses separate distance maps for each of the 8 directional octants (defined by the sign of x, y, z components) to optimize skipping when exiting occupied regions [S1]. It generates these maps by modifying the isotropic transformations to scan in single directions only, requiring a total of 24 transformations (2 for the first pass, 4 for the second, reusing intermediates) [S1]. During traversal, the octant index is computed once based on the fixed ray direction to index the correct texture [S1]. Compared to Extended Anisotropic Chebyshev Distance, it uses significantly less memory (24x less than the extended version) and was preferred due to marginal performance gains of the extended version being outweighed by higher bandwidth costs [S1].

## Operating characteristics
*   **Performance:** Achieves average speed-ups of 5.3 times the baseline frame rate [S3, unofficial].
*   **Complexity:** Generation is $O(N)$ where $N$ is the number of voxels, performed in three passes. Traversal is $O(1)$ per skip step, reducing the number of texture samples significantly in empty regions [S1, S2].
*   **Memory:** Requires $O(N)$ memory for the distance map plus an additional $O(N)$ for the swap image during generation [S1].
*   **Limitations:** The maximum skip distance is limited to 255 voxels by the 8-bit storage [S1]. The map must be regenerated for every transfer function change, which can be costly for interactive applications [S3, unofficial].

## Background
The method was introduced by Deakin and Knackstedt in 2019 [S2]. It adapts the distance map generation algorithm of Saito and Toriwaki (1994) [S1, S2] for integer Chebyshev distance and GPU acceleration. Previous work by Sramek and Kaufman (2000) used Chebyshev distances for CPU-based ray casting [S2]. Deakin and Knackstedt later improved the approach by allowing resumption of empty-space skipping after a single empty voxel instead of a fixed length [S3, unofficial].

## Sources
[S1] Efficient ray casting of volumetric images using distance maps for empty space skipping, https://doi.org/10.1007/s41095-019-0155-y, fetched 2026-10-24
[S2] Accelerated Volume Rendering with Chebyshev Distance Maps, https://doi.org/10.1145/3355088.3365164, fetched 2026-11-06
[S3] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S4] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
