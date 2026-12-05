# Principal Direction Line Texture

Also called: 3D line texture, Interrante line illustration, Interrante's line illustration technique, Principal Curvature Streamlines, Principal Direction Line Illustration

## Overview
Principal Direction Line Texture is a non-photorealistic volume rendering technique that visualizes isosurfaces by advecting particles along the principal curvature directions of the volume data [S1, unofficial]. It addresses the challenge of communicating surface shape in volumetric datasets by generating line textures that follow principal curvature directions [S1, unofficial][S2]. Unlike pixel-based edge detection methods, this approach is viewpoint-independent and can visualize multiple isosurfaces simultaneously by treating particle paths as a 3D line texture [S1, unofficial].

## How it works
**Inputs:** A volumetric dataset and one or more isosurfaces of interest [S1, unofficial].
**Outputs:** A rendered image containing line textures representing the principal curvature directions on the specified isosurfaces [S1, unofficial].

**Data Structures:**
*   **Volume Data:** A 3D grid of scalar values [G].
*   **Principal Direction Field:** A vector field where each voxel contains the principal directions derived from the volume data [S1, unofficial].
*   **Particle System:** A set of points located on the isosurfaces [S1, unofficial].

**Steps:**
1.  **Calculate Principal Directions and Curvatures:** Compute the set of principal directions and principal curvatures for each voxel in the volume [S1, unofficial].
2.  **Initialize Particles:** Place an evenly distributed set of tiny opaque particles on the isosurfaces of interest [S1, unofficial].
3.  **Advect Particles:** Advect the particles through the vector field defined by the principal directions [S1, unofficial].
4.  **Render Line Texture:** Treat the paths of the particles defined by this advection as a 3D line texture, which shows the shape of the identified isosurfaces [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def principal_direction_line_texture(volume, isosurfaces, max_steps=100, dt=0.1):
    # Step 1: Calculate principal directions and curvatures
    # Compute principal directions and curvatures for each voxel in the volume [S1, unofficial]
    principal_directions = {}
    for x, y, z in volume.grid:
        # Not given in the sources.
        pass
        
    # Step 2: Place evenly distributed particles on isosurfaces
    particles = []
    for surface in isosurfaces:
        # Find points on the isosurface and distribute particles evenly [S1, unofficial]
        # Not given in the sources.
        pass
        
    # Step 3: Advect particles along principal directions
    for particle in particles:
        current_pos = particle['position']
        # Trace streamline using principal direction field [S1, unofficial]
        for step in range(max_steps):
            # Not given in the sources.
            if not is_inside_volume(current_pos):
                break
            direction = principal_directions[current_pos]
            # Advance position using numerical integration [G]
            current_pos = current_pos + direction * dt
            particle['path'].append(current_pos)
            
    # Step 4: Render trajectories as lines
    # Not given in the sources.
    pass
```

**Parameters:**
*   **Particle Distribution:** Evenly distributed on isosurfaces [S1, unofficial].
*   **Step Size:** Not given in the sources [S1, unofficial].
*   **Number of Steps:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Algorithmic Efficiency:** The technique requires significant computation for calculating principal directions and advecting particles, which must be addressed for NPR applicability [S1, unofficial].
*   **Artistic Line Quality:** Showing line direction alone is not necessarily sufficient for an aesthetically pleasing rendering; additional artistic controls may be needed [S1, unofficial].
*   **Precision:** Numerical integration errors in advection can lead to inaccurate streamline tracing, especially in regions of high curvature variation [G].

## Subtopics

### Principal Curvature Streamlines
A specific implementation where streamlines are strictly aligned with principal curvature directions [S2]. It is chosen when geometric invariance and shape communication are prioritized over artistic style [G]. See [Principal Direction Line Texture](773-principal-direction-line-texture.md).

### Hatching-Based Volume Rendering
Uses lines of varying thickness and orientation to simulate hatching. It is chosen for artistic styles like copper plate. See [Hatching-Based Volume Rendering](774-hatching-based-volume-rendering.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Viewpoint independence, ability to visualize multiple isosurfaces simultaneously, and strong perceptual communication of surface shape [S1, unofficial][S2].
*   **Limitations:** Algorithmic efficiency issues and potential lack of aesthetic appeal without additional artistic controls [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The technique was introduced by Interrante in 1997 [S1, unofficial]. It is based on the psychological literature suggesting that lines in the principal directions of curvature communicate surface shape better than lines in other directions [S1, unofficial][S2]. Girshick et al. cited this method for its psychological basis and geometrical invariance [S2]. The method has been used in various NPR volume visualization techniques, often in conjunction with other methods like tone shading and silhouette enhancement [S2].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
