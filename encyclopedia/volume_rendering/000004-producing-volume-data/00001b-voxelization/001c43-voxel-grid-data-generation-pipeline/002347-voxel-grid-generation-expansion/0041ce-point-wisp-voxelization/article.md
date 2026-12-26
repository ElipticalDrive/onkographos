# Point Wisp Voxelization

Also called: Steps to Grow Point Wisps, Wisp algorithm

## Overview
Point Wisp Voxelization is a procedural method for generating volumetric smoke data by distributing points around a guide particle using fractal noise and baking them into a voxel grid [S1, unofficial]. It solves the problem of creating detailed, organic-looking smoke volumes from sparse particle data, distinguishing itself from standard point-splatting by using correlated random walks and radial displacement to form cohesive wisps rather than isolated blobs [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Guide particle position: $(x_{particle}, y_{particle}, z_{particle})$ [S1, unofficial].
    *   Guide particle size: $particle\_size$ [S1, unofficial].
    *   Guide particle density: $particle\_density$ [S1, unofficial].
    *   Guide particle color: $particle\_color$ [S1, unofficial].
    *   Clump exponent: $clump$ [S1, unofficial].
    *   Number of dots per particle: Hundreds or thousands of points [S1, unofficial].
    *   Noise function: $fBm(x, y, z)$, representing fractal Brownian motion (fractal Perlin noise) [S1, unofficial].
*   **Outputs:** A voxel grid where voxels are updated with density and color contributions from generated dots [S1, unofficial].

**Data Structures**
The voxel grid stores density ($\rho$) and color ($c$) for each voxel [S1, unofficial]. When baking a dot at position $(xdot, ydot, zdot)$, the algorithm updates the 8 nearest voxels using a weighting factor $\omega_{abc}$ [S1, unofficial]. The update rule is:
$$ \rho_{abc}^{+} = \rho_{abc} + \rho_{dot} \omega_{abc} $$
$$ c_{abc}^{+} = c_{abc} + c_{dot} \omega_{abc} $$
where $\rho_{dot}$ and $c_{dot}$ are the density and color of the dot, and $\omega_{abc}$ is the weight for voxel $(a,b,c)$ [S1, unofficial]. The exact mathematical formula for $\omega_{abc}$ is not defined in the sources, but it represents an anti-aliased, distance-based contribution [S1, unofficial].

**Parameters**
*   $clump$: An exponent used in the radial displacement calculation to control the clumping of the noise [S1, unofficial]. Typical values are not given in the sources [S1, unofficial].

**Steps**
1.  Initialize the guide particle parameters: $(x_{particle}, y_{particle}, z_{particle})$, $particle\_size$, $particle\_density$, and $particle\_color$ [S1, unofficial].
2.  For each dot to be generated for this guide particle:
    a.  Generate a random position $(x, y, z)$ uniformly between -1 and 1:
        $$ x = 2.0 \cdot drand48() - 1 $$
        $$ y = 2.0 \cdot drand48() - 1 $$
        $$ z = 2.0 \cdot drand48() - 1 $$
        where $drand48()$ is a random number generator returning a value in $[0, 1)$ [S1, unofficial].
    b.  Move the random position to the unit sphere by normalizing the vector:
        $$ radius = \sqrt{x^2 + y^2 + z^2} $$
        $$ xsphere = x / radius $$
        $$ ysphere = y / radius $$
        $$ zsphere = z / radius $$
    c.  Displace the point radially from the unit sphere using fractal Brownian motion:
        $$ radial\_disp = pow(fabs(fBm(x, y, z)), clump) $$
        $$ xsphere *= radial\_disp $$
        $$ ysphere *= radial\_disp $$
        $$ zsphere *= radial\_disp $$
    d.  Map the displaced sphere coordinates to the guide particle's coordinate system:
        $$ xdot = x_{particle} + xsphere \cdot particle\_size $$
        $$ ydot = y_{particle} + ysphere \cdot particle\_size $$
        $$ zdot = z_{particle} + zsphere \cdot particle\_size $$
    e.  Displace the dot position again using 3D vector fractal noise:
        $$ xfsn = fBm(xsphere, ysphere, zsphere) $$
        $$ yfsn = fBm(xsphere + 0.1, ysphere + 0.1, zsphere + 0.1) $$
        $$ zfsn = fBm(xsphere - 0.1, ysphere - 0.1, zsphere - 0.1) $$
        $$ xdot += xfsn $$
        $$ ydot += yfsn $$
        $$ zdot += zfsn $$
    f.  Bake the dot into the voxel grid at $(xdot, ydot, zdot)$ with $particle\_density$ and $particle\_color$ [S1, unofficial].
3.  Repeat step 2 for the required number of dots per guide particle [S1, unofficial].
4.  Repeat the entire process for the next guide particle [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def point_wisp_voxelization(guide_particles, voxel_grid, fBm, clump):
    """
    guide_particles: List of tuples (x_particle, y_particle, z_particle, particle_size, particle_density, particle_color)
    voxel_grid: Object with method update(x, y, z, density, color)
    fBm: Function implementing fractal Brownian motion
    clump: Float exponent for radial displacement
    """
    drand48 = random.random
    for x_particle, y_particle, z_particle, particle_size, particle_density, particle_color in guide_particles:
        # Number of dots per particle is hundreds or thousands [S1, unofficial]
        num_dots = 1000 
        for _ in range(num_dots):
            # Step 2a: Generate random position between -1 and 1
            x = 2.0 * drand48() - 1.0
            y = 2.0 * drand48() - 1.0
            z = 2.0 * drand48() - 1.0
            
            # Step 2b: Move to unit sphere
            radius = math.sqrt(x*x + y*y + z*z)
            if radius == 0.0:
                continue # Guard against division by zero [G]
            xsphere = x / radius
            ysphere = y / radius
            zsphere = z / radius
            
            # Step 2c: Displace radially from sphere using fractal sum
            fbm_val = fBm(x, y, z)
            radial_disp = math.pow(math.fabs(fbm_val), clump)
            xsphere *= radial_disp
            ysphere *= radial_disp
            zsphere *= radial_disp
            
            # Step 2d: Map to guide particle coordinate
            xdot = x_particle + xsphere * particle_size
            ydot = y_particle + ysphere * particle_size
            zdot = z_particle + zsphere * particle_size
            
            # Step 2e: Displace again with 3D fractal sum noise
            xfsn = fBm(xsphere, ysphere, zsphere)
            yfsn = fBm(xsphere + 0.1, ysphere + 0.1, zsphere + 0.1)
            zfsn = fBm(xsphere - 0.1, ysphere - 0.1, zsphere - 0.1)
            
            xdot += xfsn
            ydot += yfsn
            zdot += zfsn
            
            # Step 2f: Bake dot to voxel grid
            bake_dot(voxel_grid, xdot, ydot, zdot, particle_density, particle_color)

def bake_dot(grid, x, y, z, density, color):
    # Compute integer voxel coordinates and fractional offsets [G]
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Update the 8 nearest voxels with the anti-aliased weight formula [S1, unofficial]
    # The exact calculation of omega_abc is not given in the sources [S1, unofficial]
    # Standard trilinear interpolation weights are typically used [G]
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wx = (1.0 - fx) if dx == 0 else fx
                wy = (1.0 - fy) if dy == 0 else fy
                wz = (1.0 - fz) if dz == 0 else fz
                omega = wx * wy * wz
                grid.update(ix + dx, iy + dy, iz + dz, density * omega, color * omega)
```

**Edge Cases and Pitfalls**
*   **Zero Radius:** If the random point $(x,y,z)$ is exactly $(0,0,0)$, normalization fails. A guard is required [G].
*   **Noise Implementation:** The $fBm$ function is called with different inputs for each step: the radial displacement uses the original random coordinates $(x, y, z)$, while the vector displacement uses the normalized sphere coordinates $(xsphere, ysphere, zsphere)$ with $\pm 0.1$ offsets to ensure independent components [S1, unofficial].
*   **Baking Weights:** The exact weighting function $\omega_{abc}$ for anti-aliasing is not defined in the sources [S1, unofficial]. Implementers must choose a standard splatting kernel (e.g., trilinear interpolation) [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from a presentation dated November 24, 2008 [S1, unofficial].

## Sources
[S1] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)
