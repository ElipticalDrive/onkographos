# 3D Binary Sphere Kernel Generation

Also called: Sphere Volume Generation for Marching Cubes

## Overview
This method procedurally generates a 3D binary scalar field (density texture) representing a sphere centered at the origin of a voxel grid, specifically designed as input for GPU-based Marching Cubes surface extraction [S2, unofficial]. Unlike static voxelization, this implementation features a time-varying radius that oscillates, creating a dynamic volume [S2, unofficial]. It differs from its parent [3D Filled Circle Kernel Generation](1520-3d-filled-circle-kernel-generation.md) by explicitly targeting the `DensityTexture` property of a Marching Cubes component and utilizing a specific oscillating radius formula rather than a static threshold [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `Resolution` (integer, dimension of the cubic grid), `Time.time` (float, current simulation time) [S2, unofficial].
*   **Output:** A 3D texture `densityTexture` of size `Resolution` $\times$ `Resolution` $\times$ `Resolution` with format `RFloat` (single-channel float), and a 1D array `colors` of size `Resolution^3` storing the density values in the red channel [S2, unofficial].

**Data Structures:**
*   `colors`: 1D array of size $N^3$ (where $N = \text{Resolution}$). Each element stores a color/vector with a red channel `r` holding the binary density (0 or 1) [S2, unofficial].
*   `densityTexture`: 3D texture, dimensions $N \times N \times N$, format `RFloat`, wrap mode `Clamp` [S2, unofficial].

**Parameters:**
*   `Resolution`: Grid dimension. Not given in the sources.
*   `Time.time`: Continuous time variable [S2, unofficial].

**Steps:**
1.  Initialize `colors` array of size $N^3$ with white values (only the red channel is used for density) [S2, unofficial].
2.  Calculate the current radius `resol` using the oscillating formula:
    $$ \text{resol} = \frac{N - 2}{2} \times \sin(0.25 \times \text{Time.time}) $$
    The radius oscillates between $0$ and $\frac{N-2}{2}$ [S2, unofficial].
3.  Iterate through all voxel indices `idx` from $0$ to $N^3 - 1$ using nested loops for $z$, $y$, and $x$ [S2, unofficial].
4.  For each voxel $(x, y, z)$, compute normalized coordinates relative to the center of the volume:
    $$ s_x = x - \frac{N}{2} $$
    $$ s_y = y - \frac{N}{2} $$
    $$ s_z = z - \frac{N}{2} $$
    [S2, unofficial].
5.  Determine the density value `amount` by checking if the squared Euclidean distance from the center is less than or equal to the squared radius:
    $$ \text{amount} = \begin{cases} 1 & \text{if } s_x^2 + s_y^2 + s_z^2 \le \text{resol}^2 \\ 0 & \text{otherwise} \end{cases} $$
    [S2, unofficial].
6.  Store the density value in the red channel of the color array:
    $$ \text{colors}[\text{idx}].r = \text{amount} $$
    [S2, unofficial].
7.  Upload the computed `colors` array to the 3D texture `densityTexture` using `SetPixels` and `Apply`, then assign the texture to the Marching Cubes component's `DensityTexture` property [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_sphere_kernel(Resolution, Time_time):
    N = Resolution
    num_voxels = N * N * N
    
    # Initialize colors array with white values (only red channel is used)
    colors = [[1.0, 1.0, 1.0, 1.0] for _ in range(num_voxels)]
    
    # Calculate oscillating radius
    resol = ((N - 2) / 2.0) * math.sin(0.25 * Time_time)
    resol_sq = resol * resol
    
    center = N / 2.0
    
    for z in range(N):
        for y in range(N):
            for x in range(N):
                idx = z * N * N + y * N + x
                
                sx = x - center
                sy = y - center
                sz = z - center
                
                dist_sq = sx * sx + sy * sy + sz * sz
                
                if dist_sq <= resol_sq:
                    colors[idx][0] = 1.0
                else:
                    colors[idx][0] = 0.0
                    
    # Upload the computed color array to the 3D texture using SetPixels and Apply,
    # then assign the texture to the Marching Cubes component's DensityTexture property.
    return colors
```

**Edge Cases and Pitfalls:**
*   **Precision:** The comparison `dist_sq <= resol_sq` is sensitive to floating-point precision [G].
*   **Boundary Conditions:** The radius formula `(N-2)/2` ensures the sphere remains strictly within the grid boundaries [S2, unofficial].
*   **Time Variation:** `Time.time` drives the oscillation; if it resets or is discontinuous, the sphere will jump [G].
*   **Zero Radius:** When `sin(0.25 * Time.time) == 0`, the radius is 0 and the entire volume is empty [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N^3)$, where $N$ is the resolution, as every voxel is visited once [G].
*   **Memory Complexity:** $O(N^3)$ for the `colors` array and the `densityTexture` [G].
*   **Performance:** The method is computationally lightweight per voxel, but uploading the texture to the GPU every frame can be a bottleneck [G].
*   **Strengths:** Simple to implement, produces a sphere for Marching Cubes, dynamic radius [S2, unofficial].
*   **Limitations:** Binary field may lead to aliasing artifacts in the extracted mesh if the resolution is too low [G].
*   **Scaling:** Not given in the sources.
*   **Measured performance:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
This method originates from an unofficial Unity-based implementation of GPU Marching Cubes by Pavel Kouril [S2, unofficial]. It is designed to demonstrate procedural geometry generation within the Unity engine, leveraging the `Marching Cubes` component's ability to accept a `DensityTexture` [S2, unofficial]. The oscillating radius serves as a visual effect to demonstrate the dynamic nature of the volume [S2, unofficial].

## Sources
[S1] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
[S2] pavelkouril/unity-marching-cubes-gpu, https://github.com/pavelkouril/unity-marching-cubes-gpu, fetched 2026-10-26 (unofficial)
