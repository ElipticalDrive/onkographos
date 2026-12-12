# Noise-based 2D Fire

Also called: 2D Fire Texture Generation, Voronoi-Perlin Fire Noise

## Overview
Noise-based 2D Fire generates a procedural fire texture by combining Voronoi and Perlin noise fields to create organic, turbulent structures [S1, unofficial]. It produces visually convincing fire patterns without the computational cost of full fluid dynamics simulations [S1, unofficial].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.

**Steps:**
1. **Generate Noise Fields:** Compute a Voronoi noise field $N_V(u, v)$ and a Perlin noise field $N_P(u, v)$ [G].
2. **Multiply Noises:** Combine the two noise fields by multiplication to create a composite noise field $N_{comb}$:
   $$ N_{comb}(u, v) = N_V(u, v) \times N_P(u, v) $$
   This creates the base fire-like variations [S1, unofficial].
3. **Interpolate UV Coordinates:** Interpolate the product $N_{comb}$ with the standard UV texture to create a modified UV coordinate $(u', v')$ [S1, unofficial]. The exact interpolation weights are not specified in the sources [G].
4. **Sample Gaussian Blob:** Sample a single Gaussian blob function using the modified UV coordinates $(u', v')$ to create fire-like variations [S1, unofficial]. The blob center and spread parameters are not specified in the sources [G].
5. **Apply Color Gradient:** Map the resulting density to an orange color gradient to give the result its characteristic fire appearance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def noise_based_2d_fire(u, v):
    # Standard Voronoi noise: distance to nearest random lattice point [G]
    def voronoi(u, v):
        ux, uy = int(u), int(v)
        min_d = float('inf')
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                seed = hash((ux+dx, uy+dy)) % 1000 / 1000.0
                rx, ry = seed, (seed * 1.5) % 1.0
                d = ((u - rx)**2 + (v - ry)**2)**0.5
                if d < min_d: min_d = d
        return min_d

    # Standard Perlin noise: interpolated gradient field [G]
    def perlin(u, v):
        ux, uy = int(u), int(v)
        fx, fy = u - ux, v - uy
        g00 = (ux%2, uy%2); g10 = ((ux+1)%2, uy%2)
        g01 = (ux%2, (uy+1)%2); g11 = ((ux+1)%2, (uy+1)%2)
        d00 = g00[0]*fx + g00[1]*fy
        d10 = g10[0]*(fx-1) + g10[1]*fy
        d01 = g01[0]*fx + g01[1]*(fy-1)
        d11 = g11[0]*(fx-1) + g11[1]*(fy-1)
        sx = fx**2 * (3 - 2*fx); sy = fy**2 * (3 - 2*fy)
        return d00*(1-sx)*(1-sy) + d10*sx*(1-sy) + d01*(1-sx)*sy + d11*sx*sy

    n_comb = voronoi(u, v) * perlin(u, v)
    u_mod, v_mod = u + n_comb, v + n_comb
    density = exp(-((u_mod - 0.5)**2 + (v_mod - 0.5)**2) * 4.0)
    return (density, density * 0.5, density * 0.1)
```

**Edge Cases:** Not given in the sources.

## Subtopics

### [Real-Time Procedural Volumetric Fire](16933-real-time-procedural-volumetric-fire.md)
Extends this 2D method into a 3D volumetric lattice using hardware acceleration and particle simulation. Choose this when real-time 3D performance is required.

### [Voxel-based 3D Fire](16934-voxel-based-3d-fire.md)
Uses 3D textures and Navier-Stokes equations for physical simulation. Choose this for physically accurate smoke and fuel dynamics.

## Operating characteristics
*   **Performance:** Measured on an NVIDIA 2060 graphics card, achieving real-time results [S1, unofficial].
*   **Strengths:** Low computational cost, easy to implement, visually convincing for stylized fire [S1, unofficial].
*   **Limitations:** Lacks physical accuracy (no buoyancy, heat transfer), 2D only (unless extended) [S1, unofficial].
*   **When to use:** Stylized games, real-time effects where performance is critical [S1, unofficial].
*   **When not to use:** Scientific visualization requiring physical accuracy [S1, unofficial].

## Background
Originated in the context of real-time procedural fire rendering for computer graphics, specifically detailed in a GitHub Pages report for a CS184 course project [S1, unofficial]. It builds on [Noise-based Density Generation](16925-noise-based-density-generation.md) by applying specific noise combinations to fire-like patterns [S1, unofficial].

## Sources
[S1] Fire Simulation and Rendering - GitHub Pages, https://cs184-firesim.github.io/final-report/, fetched 2026-10-27 (unofficial)
