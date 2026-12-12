# Multi-level DDA with Adaptive Mip Selection

Also called: DDA-based volume sampling routine, Multi-level traversal scheme

## Overview
This method is a ray traversal algorithm that uses a Distance Driven Algorithm (DDA) to step through a voxel grid, utilizing multiple mip levels of a majorant texture to balance step size and accuracy [S1, book]. It dynamically selects the mip level at each step to optimize performance without branching, reducing the number of steps and texture lookups compared to regular DDA [S1, book]. It sets itself apart from siblings like [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md) by avoiding execution divergence on SIMT devices (GPUs) through a continuous, non-branching mip level heuristic rather than separate loops for each hierarchy level [S1, book].

## How it works
The method combines delta tracking for distance sampling with a DDA-based traversal that adapts its granularity [S1, book]. It uses a global majorant for null-collision rejection and dilated brick boundaries for numerical stability [S1, book].

### Inputs and Outputs
- **Inputs**: Ray origin $\mathbf{r_o}$, ray direction $\mathbf{r_d}$ (normalized), volume density field, majorant texture (mip-mapped), target optical thickness $\tau_{\text{to\_go}}$ (sampled) [S1, book].
- **Outputs**: Collision point position, density value, and boolean indicating real vs. null collision [S1, book].

### Data Structures
- **Majorant Texture**: A mip-mapped texture storing the global majorant density [S1, book]. Each level $m$ corresponds to a brick size defined by $\text{dim} = 8 \ll m$ voxels [S1, book]. The texture is accessed using `round(mip)` as the integer level index [S1, book].
- **DDA State**: Maintained per ray, including current ray parameter $t$, current position $\mathbf{pos}$, and the adaptive mip level $mip$ [S1, book].

### Numbered Steps
1. **Initialization**: Sample a uniform random number $r \in [0, 1)$ [S1, book]. Compute the target optical thickness $\tau_{\text{to\_go}} = -\ln(1 - r)$ [S1, book]. Initialize the mip level $mip = 3.0$ (coarsest level) [S1, book]. Initialize ray parameter $t = 0$ (or current ray start) [S1, book].
2. **Loop**: While $\tau_{\text{to\_go}} > 0$:
    a. Calculate current position: $\mathbf{pos} = \mathbf{r_o} + t \cdot \mathbf{r_d}$ [S1, book].
    b. Lookup the majorant density at $\mathbf{pos}$ using the current mip level: $\mu = \text{lookupMajorant}(\mathbf{pos}, \text{round}(mip))$ [S1, book].
    c. Compute the next DDA step distance $t_{\text{next}}$ using the `stepDDA` function with the current mip level [S1, book].
    d. Increment the mip level: $mip = \min(3.0, mip + 0.33)$ [S1, book].
    e. Calculate step distance $dt = t_{\text{next}} - t$ and traversed optical thickness $d\tau = \mu \cdot dt$ [S1, book].
    f. Update current distance: $t = t_{\text{next}}$ [S1, book].
    g. Subtract traversed optical thickness: $\tau_{\text{to\_go}} \leftarrow \tau_{\text{to\_go}} - d\tau$ [S1, book].
    h. If $\tau_{\text{to\_go}} > 0$, continue to the next iteration (no collision yet) [S1, book].
    i. If $\tau_{\text{to\_go}} \le 0$ (collision detected):
        i. Decrement mip level: $mip = \max(0.0, mip - 2.0)$ [S1, book].
        ii. Step back to the exact collision point using linear interpolation: $t \leftarrow t + dt \cdot \frac{\tau_{\text{to\_go}}}{d\tau}$ [S1, book].
        iii. Lookup the actual density at the collision point: $\rho = \text{lookup}(\mathbf{r_o} + t \cdot \mathbf{r_d})$ [S1, book].
        iv. Perform Russian roulette: if $r' \cdot \mu < \rho$ (where $r'$ is a new random number), handle a real collision [S1, book]. Otherwise, treat as a null collision [S1, book].
        v. If null collision, restart the traversal by sampling a new target optical thickness: $\tau_{\text{to\_go}} = -\ln(1 - r'')$ [S1, book].

### Formulas
- **Target Optical Thickness**:
  $$ \tau_{\text{to\_go}} = -\ln(1 - r) $$
  where $r$ is a uniform random number in $[0, 1)$ [S1, book].

- **DDA Step Distance (`stepDDA`)**:
  The step distance is determined by intersecting against dilated brick boundaries [S1, book].
  $$ \text{dim} = 8 \ll \text{mip} $$
  $$ \mathbf{ofs} = \mathbf{r_i} \odot \left( \left( \mathbf{r_i} \ge 0 \right) ? (\text{dim} + 0.5) : (-0.5) - \mathbf{r_o} \right) $$
  $$ \mathbf{t_{max}} = \lfloor \mathbf{pos} \cdot (1.0 / \text{dim}) \rfloor \odot \text{dim} \odot \mathbf{r_i} + \mathbf{ofs} $$
  $$ t_{\text{next}} = \min(t_{\text{max},x}, \min(t_{\text{max},y}, t_{\text{max},z})) $$
  where $\mathbf{r_i} = 1/\mathbf{r_d}$ is the inverse ray direction, $\mathbf{r_o}$ is the ray origin, $\mathbf{pos}$ is the current position, and $\odot$ denotes component-wise multiplication [S1, book]. The dilation of $0.5$ voxels ensures the DDA oversteps into each brick, improving numerical stability [S1, book].

- **Collision Interpolation**:
  $$ t_{\text{collision}} = t_{\text{next}} + dt \cdot \frac{\tau_{\text{to\_go}}}{d\tau} $$
  where $dt = t_{\text{next}} - t_{\text{previous}}$ and $d\tau = \mu \cdot dt$ [S1, book].

### Parameters
- **Initial Mip Level**: 3.0 (coarsest) [S1, book].
- **Mip Increment**: 0.33 per iteration [S1, book].
- **Mip Decrement on Collision**: 2.0 [S1, book].
- **Brick Dilation**: 0.5 voxels outside in the direction of travel [S1, book].
- **Max Mip Level**: 3.0 [S1, book].

### Edge Cases and Pitfalls
- **Numerical Instability**: Ray intersections falling exactly on brick boundaries can cause numerical issues [S1, book]. This is handled by dilating brick boundaries by half a voxel, ensuring the DDA oversteps into each brick [S1, book].
- **Execution Divergence**: Handling mip levels via separate loops on GPUs causes execution divergence [S1, book]. This is avoided by computing the mip level dynamically per step without branching [S1, book].
- **Null Collisions**: If a null collision is detected, the traversal must restart with a new target optical thickness, which can void some benefits of larger DDA steps [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multi_level_dda_with_adaptive_mip_selection(ray_origin, ray_dir, lookup_majorant, lookup_density, random_func):
    """
    Performs multi-level DDA with adaptive mip selection for volume rendering.
    
    Args:
        ray_origin (tuple): Origin of the ray (x, y, z).
        ray_dir (tuple): Direction of the ray (normalized) (x, y, z).
        lookup_majorant (function): Function to lookup majorant density at pos with mip level.
        lookup_density (function): Function to lookup actual density at pos.
        random_func (function): Function to generate a uniform random number in [0, 1).
        
    Returns:
        tuple: (collision_point, density, is_real_collision)
    """
    # Initialize target optical thickness and mip level
    tau_to_go = -math.log(1.0 - random_func())
    mip = 3.0
    t = 0.0  # Current ray parameter
    
    while tau_to_go > 0:
        # Calculate current position
        pos = (ray_origin[0] + t * ray_dir[0],
               ray_origin[1] + t * ray_dir[1],
               ray_origin[2] + t * ray_dir[2])
        
        # Lookup majorant density at current mip level
        majorant = lookup_majorant(pos, round(mip))
        
        # Compute next DDA step distance
        next_t = step_dda(ray_origin, (1.0/ray_dir[0], 1.0/ray_dir[1], 1.0/ray_dir[2]), pos, round(mip))
        
        # Increment mip level
        mip = min(3.0, mip + 0.33)
        
        # Calculate step distance and traversed optical thickness
        dt = next_t - t
        dtau = majorant * dt
        
        # Update current distance
        t = next_t
        
        # Subtract traversed optical thickness
        tau_to_go -= dtau
        
        if tau_to_go > 0:
            # No collision yet, continue
            continue
        
        # Collision detected
        # Decrement mip level
        mip = max(0.0, mip - 2.0)
        
        # Step back to exact collision point
        t += dt * (tau_to_go / dtau)
        
        # Lookup actual density at collision point
        collision_pos = (ray_origin[0] + t * ray_dir[0],
                         ray_origin[1] + t * ray_dir[1],
                         ray_origin[2] + t * ray_dir[2])
        density = lookup_density(collision_pos)
        
        # Russian roulette for real vs. null collision
        r = random_func()
        if r * majorant < density:
            # Real collision
            return (collision_pos, density, True)
        else:
            # Null collision, restart traversal
            tau_to_go = -math.log(1.0 - random_func())
            
    # If loop exits without collision (should not happen if volume is bounded and tau_to_go is sufficient)
    return (None, 0.0, False)

def step_dda(ray_origin, inv_ray_dir, pos, mip_int):
    """
    Computes the next DDA step distance using dilated brick boundaries.
    
    Args:
        ray_origin (tuple): Origin of the ray (x, y, z).
        inv_ray_dir (tuple): Inverse of the ray direction (x, y, z).
        pos (tuple): Current position (x, y, z).
        mip_int (int): Current mip level (integer).
        
    Returns:
        float: Distance to the next brick boundary.
    """
    dim = 8 << mip_int
    # Calculate offset per axis: ofs = ri * (((ri >= 0) ? dim + 0.5 : -0.5) - ro)
    ofs = [
        inv_ray_dir[0] * ((dim + 0.5 if inv_ray_dir[0] >= 0 else -0.5) - ray_origin[0]),
        inv_ray_dir[1] * ((dim + 0.5 if inv_ray_dir[1] >= 0 else -0.5) - ray_origin[1]),
        inv_ray_dir[2] * ((dim + 0.5 if inv_ray_dir[2] >= 0 else -0.5) - ray_origin[2])
    ]
    # tmax = floor(pos * (1.0 / dim)) * dim * inv_ray_dir + ofs
    tmax = [
        math.floor(pos[0] / dim) * dim * inv_ray_dir[0] + ofs[0],
        math.floor(pos[1] / dim) * dim * inv_ray_dir[1] + ofs[1],
        math.floor(pos[2] / dim) * dim * inv_ray_dir[2] + ofs[2]
    ]
    return min(tmax[0], min(tmax[1], tmax[2]))
```

## Operating characteristics
- **Time Complexity**: Depends on the number of steps, which is reduced by using coarser mip levels in empty regions [S1, book]. The adaptive mip selection aims to minimize steps while maintaining accuracy [S1, book].
- **Memory Complexity**: Requires storage for the mip-mapped majorant texture [S1, book]. The example uses 86.7MB for the Moana cloud scene [S1, book].
- **Measured Performance**: On an NVIDIA RTX 3090, rendering one sample per pixel at 1920x1080 with 3 bounces, the adaptive DDA method achieved 3.9ms on the Moana cloud scene [S1, book].
- **Strengths**: Reduces the number of steps and texture lookups compared to regular DDA [S1, book]. Avoids execution divergence on GPUs [S1, book].
- **Limitations**: Null collisions can require restarting the traversal, potentially reducing efficiency [S1, book]. The heuristic for mip level selection is empirical [S1, book].
- **When to Use**: Suitable for GPU-based volume path tracing where performance and numerical stability are critical [S1, book].
- **When Not to Use**: If exact boundary intersection is required without dilation, or if the scene has very fine details that require finer mip levels consistently [S1, book].

## Background
The method was introduced in "Efficient Unbiased Volume Path Tracing on the GPU" [S1, book]. It builds on the principles of hierarchical DDA traversal but introduces an adaptive mip selection heuristic to avoid execution divergence on SIMT devices [S1, book]. The use of dilated brick boundaries is a key innovation for numerical stability and step reduction [S1, book].

## Sources
[S1] Efficient Unbiased Volume Path Tracing on the GPU, https://doi.org/10.1007/978-1-4842-7185-8_43, fetched 2026-10-24 (book)
