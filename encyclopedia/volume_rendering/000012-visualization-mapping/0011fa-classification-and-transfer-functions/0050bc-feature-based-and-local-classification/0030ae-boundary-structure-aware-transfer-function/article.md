# Boundary-structure-aware transfer function
## Overview
Boundary-structure-aware transfer functions classify volume data by combining boundary-based and structure-based advantages, specifically addressing the limitation where standard ambient occlusion fails to distinguish objects with identical intensities but different global structures or locations [S1]. Unlike sibling methods that rely on local gradients or simple occlusion sums, this method uses the standard deviation of ambient occlusion computed over either the original intensity or a second-derivative field to quantify intensity variations across the entire domain, enabling the separation of materials with similar average intensities but distinct structural contexts [S1].
## How it works
**Inputs and Outputs**
*   **Input:** A scalar volume field $f(\mathbf{x})$ [S1].
*   **Output:** A 2D classification space mapping intensity (or second derivative) and the standard deviation of ambient occlusion to color and opacity values [S1].

**Data Structures**
*   **Volume Field:** A 3D grid of scalar values $f(\mathbf{x})$ [S1].
*   **Second Derivative Field:** A 3D grid of scalar values $f''(\mathbf{x})$ representing the divergence of the gradient [S1].
*   **Occlusion Field:** A 3D grid of scalar values $O_{std}(\mathbf{x})$ representing the standard deviation of ambient occlusion [S1].
*   **Classification Space:** A 2D histogram or lookup table with axes defined by intensity metrics and $O_{std}$ values [S1].

**Parameters**
*   $T$: Number of samples along a direction $\hat{\omega}$ for computing directional occlusion [S1].
*   $H$: Number of different directions used to compute the standard deviation of ambient occlusion [S1].
*   $M(\mathbf{p}, \mathbf{d})$: Visibility mapping function, application-specific (e.g., binary for isosurface, Gaussian weighted, or linear ramp) [S1].
*   **Input Field Choice:** Either the original intensity $f(\mathbf{x})$ or the second derivative $f''(\mathbf{x})$ is used as the primary intensity axis depending on whether the data has homogeneous or continuously changing intensities [S1].

**Steps**
1.  **Compute Second Derivative:** Calculate the divergence of the gradient of the input field $f(\mathbf{x})$, denoted as $f''(\mathbf{x})$ [S1]. This step suppresses continuously changing intensities into low constant values and highlights boundaries [S1]. If the volume consists of simple objects with constant intensities, $f(\mathbf{x})$ may be used directly instead of $f''(\mathbf{x})$ to avoid losing interior information [S1].
2.  **Define Input Field for Occlusion:** Set the input field $\mathbf{d}$ for the ambient occlusion calculation [S1]. Typically, $\mathbf{d} = f''(\mathbf{x})$ to leverage global structure information on boundaries [S1].
3.  **Compute Directional Occlusion:** For each voxel $\mathbf{p}$ and direction $\hat{\omega}$, compute the directional occlusion $A(\mathbf{p}, \hat{\omega}, \mathbf{d})$ by summing the visibility mapping function along the ray [S1]:
    $$ A(\mathbf{p}, \hat{\omega}, \mathbf{d}) = \sum_{t=0}^{T} M(\mathbf{p} + t\hat{\omega}, \mathbf{d}) $$
    where $T$ is the number of samples along $\hat{\omega}$ [S1].
4.  **Compute Standard Deviation of Ambient Occlusion:** For each voxel $\mathbf{p}$, compute $O_{std}(\mathbf{p}, \mathbf{d})$ using $H$ different directions $\hat{\omega}_i$ [S1]. This quantifies the variation of occlusion values, allowing separation of objects with similar intensities but different surroundings [S1]:
    $$ O_{std}(\mathbf{p}, \mathbf{d}) = \sqrt{ \frac{1}{H} \sum_{i=1}^{H} (A(\mathbf{p}, \hat{\omega}_i, \mathbf{d}))^2 - \left( \frac{1}{H} \sum_{i=1}^{H} A(\mathbf{p}, \hat{\omega}_i, \mathbf{d}) \right)^2 } $$
    where $H$ is the number of directions [S1].
5.  **Construct 2D Classification Space:** Create a 2D histogram or mapping space [S1]. The horizontal axis is the intensity metric ($f(\mathbf{x})$ or $f''(\mathbf{x})$) and the vertical axis is $O_{std}(\mathbf{x})$ [S1].
6.  **Assign Color and Opacity:** Map regions in the 2D space to color and opacity [S1]. This can be done via three 1D mappings for $f(\mathbf{x})$, $f''(\mathbf{x})$, and $O_{std}(\mathbf{x})$, or directly via the 2D product mapping [S1]:
    $$ f(\mathbf{x}) \times O_{std}(f''(\mathbf{x})) \mapsto [0, 1] \quad \text{or} \quad f''(\mathbf{x}) \times O_{std}(f''(\mathbf{x})) \mapsto [0, 1] $$
    Color can also be assigned based on the divergence $f''(\mathbf{x})$ to help distinguish boundaries [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_boundary_structure_aware_tf(volume, visibility_func, num_directions, samples_per_ray):
    """
    Computes the boundary-structure-aware transfer function.
    
    Args:
        volume: 3D list of scalar values f(x).
        visibility_func: Function M(p, d) that maps voxel value to visibility [S1].
        num_directions: H, number of directions for occlusion sampling [S1].
        samples_per_ray: T, number of samples along each direction [S1].
        
    Returns:
        intensity_map: 3D list of intensity values (f(x) or f''(x)).
        occlusion_std_map: 3D list of O_std values.
    """
    import math
    
    # Step 1: Compute second derivative (Laplacian) to highlight boundaries [S1].
    # f''(x) is the divergence of the gradient.
    # Note: For simple homogeneous volumes, use volume directly as f''(x) might be zero [S1].
    # Compute Laplacian using standard finite differences [G].
    depth, height, width = len(volume), len(volume[0]), len(volume[0][0])
    second_derivative = [[[0.0 for _ in range(width)] for _ in range(height)] for _ in range(depth)]
    
    for x in range(depth):
        for y in range(height):
            for z in range(width):
                val = -6.0 * volume[x][y][z]
                if x > 0: val += volume[x-1][y][z]
                if x < depth-1: val += volume[x+1][y][z]
                if y > 0: val += volume[x][y-1][z]
                if y < height-1: val += volume[x][y+1][z]
                if z > 0: val += volume[x][y][z-1]
                if z < width-1: val += volume[x][y][z+1]
                second_derivative[x][y][z] = val
                
    # Determine input field for occlusion. 
    # Heuristic: If second_derivative has significant variance, use it. 
    # Otherwise, use original volume [S1].
    sum_sq = sum(sum(sum(v**2 for v in row) for row in second_derivative) for _ in second_derivative)
    mean_sq = sum_sq / (depth * height * width)
    mean_val = sum(sum(sum(v for v in row) for row in second_derivative) for _ in second_derivative) / (depth * height * width)
    variance = mean_sq - mean_val**2
    
    if variance > 1e-6:
        input_field = second_derivative
        intensity_map = second_derivative
    else:
        input_field = volume
        intensity_map = volume
        
    # Step 2 & 3: Compute Directional Occlusion for all directions [S1].
    # Directions can be sampled from a sphere (e.g., Fibonacci sphere) [G].
    directions = get_sphere_directions(num_directions)
    
    occlusion_values = [[[0.0 for _ in range(width)] for _ in range(height)] for _ in range(num_directions)]
    
    for i, w in enumerate(directions):
        for x in range(depth):
            for y in range(height):
                for z in range(width):
                    occlusion_sum = 0.0
                    # Match evidence formula sum_{t=0}^{T} [S1]
                    for t in range(samples_per_ray + 1):
                        # Interpolate or clamp coordinates [G]
                        px = x + t * w[0]
                        py = y + t * w[1]
                        pz = z + t * w[2]
                        # Clamp to bounds [G]
                        px = max(0, min(depth - 1, int(px)))
                        py = max(0, min(height - 1, int(py)))
                        pz = max(0, min(width - 1, int(pz)))
                        voxel_val = input_field[px][py][pz]
                        occlusion_sum += visibility_func(voxel_val)
                    occlusion_values[i][x][y][z] = occlusion_sum

    # Step 4: Compute Standard Deviation of Ambient Occlusion [S1].
    # O_std(p) = sqrt( mean(A^2) - (mean(A))^2 ) [S1]
    
    occlusion_std_map = [[[0.0 for _ in range(width)] for _ in range(height)] for _ in range(depth)]
    
    for x in range(depth):
        for y in range(height):
            for z in range(width):
                sum_sq = 0.0
                sum_val = 0.0
                for i in range(num_directions):
                    a = occlusion_values[i][x][y][z]
                    sum_sq += a**2
                    sum_val += a
                mean_sq = sum_sq / num_directions
                mean_val = sum_val / num_directions
                variance = mean_sq - mean_val**2
                # Handle numerical errors where variance might be slightly negative [G]
                variance = max(variance, 0.0)
                occlusion_std_map[x][y][z] = math.sqrt(variance)
    
    return intensity_map, occlusion_std_map

def get_sphere_directions(num_directions):
    """Generates uniformly distributed directions on a sphere [G]."""
    points = []
    for i in range(num_directions):
        theta = 2 * math.pi * i / num_directions
        phi = math.acos(1 - 2 * (i + 0.5) / num_directions)
        x = math.sin(phi) * math.cos(theta)
        y = math.sin(phi) * math.sin(theta)
        z = math.cos(phi)
        points.append([x, y, z])
    return points
```

**Edge Cases and Pitfalls**
*   **Homogeneous Volumes:** If the volume contains only a few objects with constant intensities, computing $f''(\mathbf{x})$ results in values close to zero for interiors, losing intensity information [S1]. In such cases, use the original intensity $f(\mathbf{x})$ as the input field $\mathbf{d}$ for occlusion calculation, and use $f(\mathbf{x})$ as the horizontal axis of the 2D classification space [S1].
*   **Non-Gaussian Boundaries:** Standard boundary-based methods (e.g., Kindlmann et al.) fail on non-Gaussian boundaries or varying intensities [S1]. This method handles them by using $O_{std}$ on $f''(\mathbf{x})$ [S1].
*   **Identical Surroundings:** Standard ambient occlusion $O(\mathbf{x})$ fails to distinguish objects with the same intensity and identical surroundings (e.g., two identical balls in identical environments) because it sums all voxel values [S1]. The standard deviation $O_{std}$ captures the variation in directional occlusions, allowing separation [S1].
*   **Precision:** The variance calculation $mean(A^2) - (mean(A))^2$ can suffer from catastrophic cancellation if the variance is small [G]. Use `max(variance, 0)` before square root [G].

## Operating characteristics
*   **Time Complexity:** Computing ambient occlusion requires ray casting in $H$ directions for each voxel, with $T$ samples per ray [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Robustly classifies structures with imperfect homogeneous intensity distributions, continuously changed patterns, and objects with similar intensities but different locations or global structures [S1].
*   **Limitations:** Computationally expensive due to global occlusion calculation [S1]. Requires careful selection of the visibility function $M$ and the input field ($f$ vs $f''$) [S1].
*   **When to Use:** When standard transfer functions fail to separate materials with similar intensities but different structural contexts (e.g., marrow vs. muscle in MRI, holes in combustion data) [S1].
*   **When Not to Use:** For simple volumes with constant intensities, use the original field $f(\mathbf{x})$ instead of $f''(\mathbf{x})$ to preserve interior information [S1].

## Background
The method was introduced by Lina Yu and Hongfeng Yu in 2017 at the Symposium on Visualization (SA '17) [S1]. It advances volume classification by bridging boundary-based methods (which exploit gradients) and structure-based methods (which exploit local neighborhoods) [S1]. It specifically addresses limitations in Correa et al.'s ambient occlusion method, which uses local summation and fails to distinguish objects with similar intensities but different global structures, and Kindlmann et al.'s method, which struggles with non-Gaussian boundaries [S1]. The method has been applied to MRI scans of feet to separate marrow, bone, and skin, and to combustion simulation data to extract holes on flame isosurfaces [S1].

## Sources
[S1] Boundary-structure-aware transfer functions for volume classification, https://doi.org/10.1145/3139295.3139306, fetched 2026-10-31
