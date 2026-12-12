# Light Grid Resolution

Also called: emLightsGrid

## Overview
Light Grid Resolution specifies the resolution of a secondary light grid as a percentage of the fire grid's resolution [S1]. It approximates fire self-illumination by placing one Omni light per cell in a downscaled grid instead of the full-resolution fire grid, which speeds up rendering at the expense of illumination detail [S1]. It differs from sibling methods like [Index-Based Upsampling with Recalibration](2352-index-based-upsampling-with-recalibration.md) by operating at the light source generation stage rather than during texture coordinate remapping [G].

## How it works
**Inputs and Outputs:**
- Input: Fire grid dimensions ($W_{fire}, H_{fire}, D_{fire}$), Light Grid Resolution percentage ($P$) [S1].
- Output: A light grid of dimensions $W_{light} \times H_{light} \times D_{light}$ containing one Omni light per cell [S1].

**Data Structures:**
The light grid is a 3D array of Omni lights [S1]. Each cell $(i, j, k)$ maps to a corresponding region in the fire grid [G].

**Steps:**
1. Calculate the light grid resolution dimensions from the fire grid dimensions and percentage $P$ [S1].
2. Initialize an empty light grid of the calculated dimensions [G].
3. Iterate through each cell $(i, j, k)$ of the light grid [G].
4. For each light grid cell, determine the corresponding volume in the fire grid using uniform downsampling [G].
5. Populate the light grid cell $(i, j, k)$ with an Omni light whose intensity is derived from the fire data within the mapped fire grid region [S1].
6. Use the populated light grid for illumination calculations during rendering [S1].

**Formulas:**
$$ W_{light} = \lceil W_{fire} \times \frac{P}{100} \rceil $$
$$ H_{light} = \lceil H_{fire} \times \frac{P}{100} \rceil $$
$$ D_{light} = \lceil D_{fire} \times \frac{P}{100} \rceil $$
[G] Ceiling ensures at least one voxel exists when $P > 0$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_light_grid(fire_grid, P):
    W_fire, H_fire, D_fire = fire_grid.dimensions
    W_light = math.ceil(W_fire * P / 100)
    H_light = math.ceil(H_fire * P / 100)
    D_light = math.ceil(D_fire * P / 100)
    light_grid = [[None] * D_light for _ in range(H_light)]
    for i in range(W_light):
        for j in range(H_light):
            for k in range(D_light):
                fire_region = map_to_fire_region(i, j, k, W_light, H_light, D_light, W_fire, H_fire, D_fire)
                intensity = compute_fire_intensity(fire_grid, fire_region)
                light_grid[j][k] = OmniLight(intensity)
    return light_grid
```
[G] `map_to_fire_region` and `compute_fire_intensity` implement standard uniform downsampling and intensity aggregation, as the source does not specify their exact implementation.

**Parameters:**
- $P$ (Light Grid Resolution %): At $P=100$, the light grid has the same resolution as the fire grid [S1]. Smaller $P$ yields smoother illumination and faster rendering [S1]. Very low $P$ values may cause poor blending between fire and light on smoke [S1].

**Edge Cases and Pitfalls:**
- **Memory Usage:** High resolution grids (high $P$) require significant RAM, especially with many copied or instanced volumes [S1].
- **Blending Artifacts:** Very low $P$ values may result in visible discontinuities or poor blending between the fire geometry and the illuminated smoke [S1].
- **Shadowing:** Using Grid-based self-shadowing requires additional memory [S1].

## Subtopics

### [Fire Lights (GI Simulation)](17396-fire-lights-gi-simulation.md)
Simulates Global Illumination by placing lights in bright fire parts. It serves as a faster alternative to native GI, though it creates additional light sources that persist even if GI is enabled.

## Operating characteristics
- **Time Complexity:** Rendering time is proportional to the number of lights in the light grid, which scales with $P^3$ relative to the fire grid [G]. Lower resolution speeds up rendering [S1].
- **Memory Complexity:** Memory usage scales with the number of lights and grid resolution [G]. High $P$ or large fire grids increase RAM usage [S1].
- **Performance:** Lower resolution yields faster rendering at the expense of illumination detail [S1].
- **Strengths:** Significantly faster than full GI calculation; provides convincing fire self-illumination [S1].
- **Limitations:** Loss of illumination detail at low $P$; potential blending artifacts; high memory cost at high $P$ [S1].
- **When to Use:** When real-time or fast rendering of fire self-illumination is needed, and perfect accuracy is not required [G].
- **When Not to Use:** When memory is constrained and high resolution is needed, or when perfect illumination detail is critical [G].

## Background
Originated in Phoenix for Maya as part of the "Voxel Shader" feature set [S1]. The method approximates complex lighting effects using grid-based light sources to avoid the computational cost of full ray-traced GI [S1].

## Sources
[S1] Voxel Shader - Phoenix for Maya, https://documentation.chaos.com/space/PHX4MAYA/125768009, fetched 2026-10-29
