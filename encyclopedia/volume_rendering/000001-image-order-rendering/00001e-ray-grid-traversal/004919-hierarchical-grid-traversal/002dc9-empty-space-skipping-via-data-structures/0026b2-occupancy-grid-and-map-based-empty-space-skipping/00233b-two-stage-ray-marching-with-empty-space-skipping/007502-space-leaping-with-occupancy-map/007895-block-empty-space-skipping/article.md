# Block Empty Space Skipping

Also called: block ESS

## Overview
Block Empty Space Skipping (Block ESS) is a GPU-accelerated ray casting optimization that skips empty regions of a volume dataset by sampling a small occupancy map [S1]. It differs from its parent method, Space Leaping with Occupancy Map, by formalizing the traversal logic into a single rendering subpass, eliminating the need for complex multi-pass setups or distance volumes [S1]. It serves as a simplified, hardware-efficient alternative to the original Kruger and Westermann approach [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric dataset $V$, transfer function, ray origin $\mathbf{t}_{\text{front}}$, ray direction $\Delta \mathbf{t}$, block size $B$ (typically 4) [S1].
*   **Input:** Occupancy map $M$, a 3D texture where each voxel indicates if a $B \times B \times B$ block in $V$ is empty or occupied [S1].
*   **Output:** Compositing result (color and opacity) for each pixel [S1].

**Data Structures:**
*   **Occupancy Map $M$:** Dimensions $\mathbf{d}_M = \lfloor \mathbf{d}/B \rfloor$, where $\mathbf{d}$ is the volume dimension [S1]. Memory overhead is $1/64$th of the volumetric image memory if $B=4$ [S1].
*   **Ray Parameters:** Normalized coordinates $\mathbf{t}$, step size $\Delta \mathbf{u}_M$ in occupancy map space [S1].

**Algorithm Steps:**

1.  **Initialize Ray Parameters:**
    Compute the normalized ray step in occupancy map space $\Delta \mathbf{u}_M$ using Eq. 6 from [S1]:
    $$ \Delta \mathbf{u}_M = \frac{\mathbf{d}}{B} \Delta \mathbf{t} $$
    Compute the normalized texel coordinates $\mathbf{t}_M$ for the current ray position $\mathbf{t}$ using Eq. 5 from [S1]:
    $$ \mathbf{t}_M = \frac{\mathbf{d}}{B \cdot \mathbf{d}_M} \mathbf{t} $$
    This alignment correction ensures correct sampling when $\mathbf{d}$ is not evenly divisible by $B$ [S1].

2.  **Skip Loop:**
    Sample the occupancy map $M$ at $\mathbf{t}_M$.
    *   If the block is **empty**:
        *   Calculate the number of ray steps $\Delta i$ to the next occupancy map voxel using Eq. 8 from [S1]:
            $$ \Delta i = \max \left( \min \left[ (\text{step}(\Delta \mathbf{u}_M) + \mathbf{r}_M) \Delta \mathbf{u}_M^{-1} \right], 1 \right) $$
            where $\text{step}(x)$ is the Heaviside step function (0 if $x<0$, 1 otherwise) and $\mathbf{r}_M = \lfloor \mathbf{u}_M \rfloor - \mathbf{u}_M$ [S1].
            *Note: The detailed derivation in Eq. 7 handles dimension-wise signs, but Eq. 8 provides the simplified scalar minimum across dimensions [S1].*
        *   Advance the ray by $\Delta i$ steps: $\mathbf{t} \leftarrow \mathbf{t} + \Delta i \cdot \Delta \mathbf{t}$ [S1].
        *   Update $\mathbf{t}_M$ and repeat.
    *   If the block is **occupied**:
        *   Exit the skip loop.

3.  **Standard Ray Casting:**
    *   Decrement the step counter by 1 (or adjust ray position slightly) to ensure exact image consistency, as trilinear interpolation may sample voxels from neighboring empty blocks near edges [S1].
    *   Perform standard volume ray casting (trilinear interpolation, compositing) within the occupied block [S1].

4.  **Resume Skipping:**
    *   After ray casting, check for a consecutive segment of transparent voxels.
    *   If the segment length exceeds a threshold (default: $1.5 \times B$), resume the Skip Loop (Step 2) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def block_ess_ray_cast(ray_origin, ray_direction, volume, occupancy_map, block_size=4):
    # Precompute constants
    d = volume.dimensions
    d_M = floor(d / block_size)
    # Normalized ray step in occupancy map space
    delta_u_M = (d / block_size) * ray_direction
    
    # Current ray position in normalized volume space
    t = ray_origin
    # Current position in occupancy map space
    t_M = (d / (block_size * d_M)) * t
    
    # Heaviside step function
    def step(x):
        return 1.0 if x >= 0 else 0.0

    while True:
        # Sample occupancy map
        is_occupied = occupancy_map.sample(t_M)
        
        if not is_occupied:
            # Calculate steps to next occupancy voxel
            # r_M = floor(u_M) - u_M
            r_M = floor(t_M) - t_M
            
            # Eq. 8: Delta i = max(min[(step(delta_u_M) + r_M) * delta_u_M^-1], 1)
            # Note: delta_u_M^-1 is element-wise inverse
            term = (step(delta_u_M) + r_M) * (1.0 / delta_u_M)
            delta_i = max(min(term), 1.0)
            
            # Advance ray
            t = t + delta_i * ray_direction
            # Update occupancy map coordinate
            t_M = (d / (block_size * d_M)) * t
        else:
            # Found occupied block
            # Decrement step for consistency (G: adjust t slightly or decrement counter)
            # Perform standard ray casting
            color, opacity = standard_ray_cast(t, ray_direction, volume)
            return color, opacity
            
        # Check for resumption condition (G: track transparent voxel count)
        if is_transparent_segment_long_enough(count):
            continue # Go back to sampling occupancy map
        else:
            # Continue standard casting or terminate
            break
```

## Operating characteristics
*   **Memory Overhead:** The occupancy map requires $1/64$th of the memory of the volumetric image if $B=4$ [S1].
*   **Performance Limitation:** Only one block of the volume is skipped per sample of the occupancy map [S1].
*   **Hardware:** Designed to run entirely in a single rendering subpass on modern fully programmable GPUs [S1].
*   **Strengths:** Simplifies implementation compared to multi-pass distance map approaches; low memory footprint [S1].
*   **Limitations:** Coarse skipping granularity (block-sized) compared to Chebyshev distance methods [S1].

## Background
Block ESS is a formalization and simplification of the ray casting and empty space skipping method introduced by Kruger and Westermann [2003] [S1]. It was developed to address the complexity of previous GPU-based ESS techniques by enabling a single-subpass implementation [S1].

## Sources
[S1] Accelerated Volume Rendering with Chebyshev Distance Maps, https://doi.org/10.1145/3355088.3365164, fetched 2026-11-06
