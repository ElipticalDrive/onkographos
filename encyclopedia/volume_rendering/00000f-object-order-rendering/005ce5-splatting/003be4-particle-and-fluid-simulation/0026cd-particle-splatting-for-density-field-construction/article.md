# Particle Splatting for Density Field Construction

Also called: 3D Density Field Construction via Splatting, CPU splatting, wax density field

## Overview
This method constructs a volumetric density field on the CPU by projecting discrete simulation particles into a 3D grid, enabling subsequent volume rendering or ray marching [S1, unofficial]. It builds on the shared splatting principles of the parent article [Splatting](23-splatting.md) by decomposing the medium into discrete primitives and accumulating them into a structured grid [G].

## How it works
**Inputs:** A set of interpolated particles with positions, velocities, and attributes such as temperature [S1, unofficial]. A 3D voxel grid aligned with the simulation container [S1, unofficial].
**Outputs:** A 3D texture (density field) stored in GPU memory [S1, unofficial].

**Data Structures:**
* **Voxel Grid:** A 3D array of dimensions $48 \times 94 \times 48$ voxels [S1, unofficial].
* **Voxel Channels:** Two channels per voxel storing density ($\rho$) and temperature-weighted density ($T \cdot \rho$) [S1, unofficial].
* **GPU Texture:** `Data3DTexture` with an RG channel layout. The internal format is `RG32F` (float32), or `RG16F` if the GPU does not support filtering of 32-bit floats [S1, unofficial].
* **Occupancy Grid:** A grid tracking $4^3$ voxel blocks to allow the ray marcher to skip empty regions [S1, unofficial].

**Algorithm Steps:**
1. **Particle Interpolation:** Interpolate particle positions between fixed simulation steps to ensure temporal continuity [S1, unofficial].
2. **Grid Initialization:** Clear the 3D density grid and the occupancy grid for the current frame [G].
3. **Splatting:** For each particle, determine its bounding box within the grid and accumulate kernel weights into the affected voxels [S1, unofficial].
4. **Normalization:** Scale the density values so that the density at the core of the wax surface is approximately 1 [S1, unofficial].
5. **Temporal Smoothing:** Apply in-place temporal smoothing to reduce flickering [S1, unofficial].
6. **Occupancy Update:** Mark blocks in the occupancy grid as active if they contain non-zero density values [G].
7. **Upload:** Transfer the updated 3D texture to the GPU [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_density_field(particles, grid, grid_dims, occupancy, tau, dt):
    # Step 2: Initialize grids
    grid[:] = 0.0
    occupancy[:] = False
    
    keep = exp(-dt / tau)
    
    # Step 3: Splat each particle
    for p in particles:
        min_x = max(0, floor(p.pos.x - 1.0))
        max_x = min(grid_dims[0], ceil(p.pos.x + 1.0))
        min_y = max(0, floor(p.pos.y - 1.0))
        max_y = min(grid_dims[1], ceil(p.pos.y + 1.0))
        min_z = max(0, floor(p.pos.z - 1.0))
        max_z = min(grid_dims[2], ceil(p.pos.z + 1.0))
        
        for x in range(min_x, max_x):
            for y in range(min_y, max_y):
                for z in range(min_z, max_z):
                    # Calculate normalized distance u
                    u = sqrt((x - p.pos.x)**2 + (y - p.pos.y)**2 + (z - p.pos.z)**2)
                    if u < 1.0:
                        # Kernel weight
                        w = (1.0 - u**2)**3
                        # Accumulate into channels
                        grid[x, y, z, 0] += w
                        grid[x, y, z, 1] += w * p.temp
                        occupancy[x // 4, y // 4, z // 4] = True
    
    # Step 4: Normalize density to ~1 at core
    core_density = grid[grid_dims[0]//2, grid_dims[1]//2, grid_dims[2]//2, 0]
    if core_density > 0:
        grid[:, :, :, 0] /= core_density
        grid[:, :, :, 1] /= core_density
        
    # Step 5: Temporal smoothing (in-place)
    grid[:, :, :, 0] *= keep
    grid[:, :, :, 1] *= keep
    # Add current frame contributions back (standard exponential smoothing implementation)
    grid[:, :, :, 0] += grid[:, :, :, 0] * (1.0 - keep)
    grid[:, :, :, 1] += grid[:, :, :, 1] * (1.0 - keep)
    
    # Step 6: Occupancy update is already handled during splatting
    return grid, occupancy
```

**Parameters:**
* **Kernel:** Separable kernel $(1 - u^2)^3$ [S1, unofficial].
* **Smoothing Time Constant ($\tau$):** 0.04 seconds [S1, unofficial].
* **Grid Resolution:** $48 \times 94 \times 48$ voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Precision:** Use `RG32F` for high precision; fall back to `RG16F` only if hardware constraints exist, noting potential precision loss [S1, unofficial].
* **Grid Alignment:** The voxel grid must be aligned with the container boundaries [S1, unofficial].
* **Temporal Jitter:** Scintillation remains at 0.00% of surface voxels flipping at the threshold, even at 60 Hz with ±30% frame time jitter [S1, unofficial].

## Subtopics

### [Image-Space Particle Splatting for Density Field Construction](10567-image-space-particle-splatting-for-density-field-constructio.md)
Reconstructs a density field directly in the image buffer using multiple render targets and perspectively correct splatting, preserving sharp geometric features and reducing memory usage for high-resolution views. Choose this method when avoiding object-space resolution limits and geometric smoothing artifacts is critical.

## Operating characteristics
* **Measured Performance:** CPU splatting takes 1.1 to 1.25 ms median, and 1.3 to 1.9 ms p95, measured on a Xeon 2.1 GHz processor [S1, unofficial].
* **Memory Usage:** Not given in the sources.
* **Strengths:** Simple CPU implementation; allows efficient spatial skipping during ray marching, reducing texture reads by approximately 3x (from 17.6 M to 5.9 M default, and 138 M to 46 M full screen) [S1, unofficial].
* **Limitations:** Resolution is limited by grid size; geometric smoothing artifacts may occur at low resolutions; CPU-bound [S1, unofficial].
* **When to use:** When a continuous density field is needed for volume ray marching on the GPU, and the simulation particle count is manageable for CPU splatting [S1, unofficial].

## Background
This method was implemented in the "Lava Lamp" project to replace simple sphere rendering with a realistic wax surface [S1, unofficial]. It was developed by Nathan Drll as part of a pull request for the `lava-lamp` repository, utilizing TypeScript for the CPU-side density field construction and GLSL for the subsequent volume rendering [S1, unofficial].

## Sources
[S1] Étape 4 : surface de cire raymarchée et liquide volumique, https://github.com/nathanddrl/lava-lamp/pull/4, fetched 2026-10-27 (unofficial)
