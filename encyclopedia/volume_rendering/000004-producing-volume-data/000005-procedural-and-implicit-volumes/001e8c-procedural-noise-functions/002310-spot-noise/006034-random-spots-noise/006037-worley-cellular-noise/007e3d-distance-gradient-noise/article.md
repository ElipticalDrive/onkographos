# Distance Gradient Noise
Also called: Worley Noise with Gradient Displacement
## Overview
Distance Gradient Noise is a procedural noise method that calculates the distance to the nearest seed point in a unit cube and combines it with a displacement value derived from value noise [S1, unofficial]. It extends standard Worley Cellular Noise by perturbing seed points with a secondary noise field [S1, unofficial].
## How it works
**Inputs and Outputs**
- **Input:** A 3D point $(x, y, z)$, an integer `seed` for the value noise function, a boolean `enableDistance`, and a scalar `displacement` multiplier [S1, unofficial].
- **Output:** A single floating-point value [S1, unofficial].

**Data Structures**
Not given in the sources. [S1, unofficial]

**Parameters**
- `enableDistance` (boolean): Controls whether the normalized distance component is included in the output [S1, unofficial].
- `displacement` (float): Scalar multiplier for the gradient displacement noise [S1, unofficial].
- `seed` (integer): Seed value passed to the underlying value noise function [S1, unofficial].

**Steps**
1. Determine the integer coordinates of the input point: $x_{int} = \lfloor x \rfloor$, $y_{int} = \lfloor y \rfloor$, $z_{int} = \lfloor z \rfloor$ [S1, unofficial].
2. Initialize `minDist` to infinity [S1, unofficial].
3. Iterate over a $5 \times 5 \times 5$ grid of integer coordinates centered at $(x_{int}, y_{int}, z_{int})$, with loop variables $x_{cur}, y_{cur}, z_{cur}$ ranging from $x_{int}-2$ to $x_{int}+2$ (and similarly for $y$ and $z$) [S1, unofficial].
4. For each grid point $(x_{cur}, y_{cur}, z_{cur})$:
   a. Calculate the position of the seed point $(x_{pos}, y_{pos}, z_{pos})$ by adding value noise offsets to the integer coordinates: $x_{pos} = x_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed})$, $y_{pos} = y_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed} + 1)$, $z_{pos} = z_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed} + 2)$ [S1, unofficial].
   b. Calculate the squared Euclidean distance from the input point $(x, y, z)$ to the seed point: $dist = (x_{pos} - x)^2 + (y_{pos} - y)^2 + (z_{pos} - z)^2$ [S1, unofficial].
   c. Update `minDist` if $dist$ is smaller: `minDist = min(minDist, dist)` [S1, unofficial].
5. Calculate the base value based on `enableDistance`: if `enableDistance` is true, $\text{value} = \sqrt{\text{minDist}} \times 1.7320508075688772935 - 1.0$; else $\text{value} = 0.0$ [S1, unofficial].
6. Calculate the displacement component using the integer coordinates $(x_{cur}, y_{cur}, z_{cur})$ that produced `minDist` as the candidate seed point coordinates $(x_{cand}, y_{cand}, z_{cand})$ [S1, unofficial]. Compute $\text{displacementValue} = \text{valueNoise3D}(\lfloor x_{cand} \rfloor, \lfloor y_{cand} \rfloor, \lfloor z_{cand} \rfloor, 0)$ [S1, unofficial]. Add to the result: $\text{value} += \text{displacement} \times \text{displacementValue}$ [S1, unofficial].

**Formulas**
- Seed point offset: $x_{pos} = x_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed})$, $y_{pos} = y_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed} + 1)$, $z_{pos} = z_{cur} + \text{valueNoise3D}(x_{cur}, y_{cur}, z_{cur}, \text{seed} + 2)$ [S1, unofficial].
- Squared distance: $dist = (x_{pos} - x)^2 + (y_{pos} - y)^2 + (z_{pos} - z)^2$ [S1, unofficial].
- Base value: $\text{value} = \sqrt{\text{minDist}} \times 1.7320508075688772935 - 1.0$ (if `enableDistance` is true) [S1, unofficial].
- Displacement addition: $\text{value} += \text{displacement} \times \text{valueNoise3D}(\lfloor x_{cand} \rfloor, \lfloor y_{cand} \rfloor, \lfloor z_{cand} \rfloor, 0)$ [S1, unofficial].
- Symbol definitions: $x, y, z$ are input coordinates; $x_{cur}, y_{cur}, z_{cur}$ are integer grid coordinates; $x_{pos}, y_{pos}, z_{pos}$ are perturbed seed coordinates; $dist$ is squared distance; $\text{minDist}$ is the minimum squared distance found; $\text{value}$ is the output; $\text{valueNoise3D}$ is a standard 3D value noise function [G]; $\text{seed}$ is the noise seed; $\text{enableDistance}$ is the distance flag; $\text{displacement}$ is the scalar multiplier; $x_{cand}, y_{cand}, z_{cand}$ are the grid coordinates that yielded `minDist` [S1, unofficial].

**Edge Cases and Pitfalls**
- The constant $1.7320508075688772935$ is approximately $\sqrt{3}$, used to normalize the distance in a unit cube [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def distance_gradient_noise(x, y, z, seed, enable_distance, displacement):
    """
    Calculates Distance Gradient Noise.
    
    Args:
        x, y, z: Input coordinates.
        seed: Integer seed for value noise.
        enable_distance: Boolean flag to include distance calculation.
        displacement: Scalar multiplier for displacement noise.
        
    Returns:
        float: The computed noise value.
    """
    # Standard 3D value noise function [G]. Not given in the sources.
    def value_noise_3d(ix, iy, iz, s):
        # Implementation of a standard 3D value noise function is required here.
        # Not given in the sources. [G]
        return 0.0

    x_int = math.floor(x)
    y_int = math.floor(y)
    z_int = math.floor(z)
    
    min_dist = float('inf')
    best_x_cur = 0
    best_y_cur = 0
    best_z_cur = 0
    
    # Iterate over 5x5x5 grid centered at integer coordinates
    for x_cur in range(x_int - 2, x_int + 3):
        for y_cur in range(y_int - 2, y_int + 3):
            for z_cur in range(z_int - 2, z_int + 3):
                # Calculate seed point position with noise offsets
                x_pos = x_cur + value_noise_3d(x_cur, y_cur, z_cur, seed)
                y_pos = y_cur + value_noise_3d(x_cur, y_cur, z_cur, seed + 1)
                z_pos = z_cur + value_noise_3d(x_cur, y_cur, z_cur, seed + 2)
                
                # Calculate squared distance
                dist = (x_pos - x)**2 + (y_pos - y)**2 + (z_pos - z)**2
                
                # Update minimum distance
                if dist < min_dist:
                    min_dist = dist
                    best_x_cur = x_cur
                    best_y_cur = y_cur
                    best_z_cur = z_cur
    
    # Calculate base value
    if enable_distance:
        # Normalize distance by sqrt(3) and shift by -1
        value = math.sqrt(min_dist) * 1.7320508075688772935 - 1.0
    else:
        value = 0.0
        
    # Calculate displacement
    # Use floor of the candidate seed point coordinates
    disp_val = value_noise_3d(math.floor(best_x_cur), math.floor(best_y_cur), math.floor(best_z_cur), 0)
    value += displacement * disp_val
    
    return value
```
## Operating characteristics
- Time Complexity: Not given in the sources. [S1, unofficial]
- Memory Complexity: Not given in the sources. [S1, unofficial]
- Measured performance: Not given in the sources. [S1, unofficial]
- Scaling: Not given in the sources. [S1, unofficial]
- Strengths: Not given in the sources. [S1, unofficial]
- Limitations: Not given in the sources. [S1, unofficial]
- When to use: Not given in the sources. [S1, unofficial]
- When not to use: Not given in the sources. [S1, unofficial]
## Background
Distance Gradient Noise originates from the libnoise library by Jason Bevins [S1, unofficial]. It is an extension of Worley Cellular Noise that adds gradient displacement to create more complex noise patterns [S1, unofficial].
## Sources
[S1] jetlee01/libnoise, https://github.com/jetlee01/libnoise, fetched 2026-11-06 (unofficial)
