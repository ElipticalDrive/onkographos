# Cone Tracing
## Overview
Cone tracing is an acceleration technique that approximates a thick ray by a cone and splits it into smaller cones whenever necessary [S1, unofficial]. It is an extension of the sphere tracing algorithm used for signed distance field (SDF) rendering, creating a cone that expands in the marching direction alongside the ray to provide useful intersection information with very little additional cost [S2, unofficial]. In volume rendering, it approximates indirect lighting and soft shadows by casting cones into a voxel grid, accumulating color and opacity along the ray direction until full occlusion or maximum distance is reached [S3, unofficial][S4, unofficial]. Unlike standard sphere tracing which uses a constant or SDF-derived radius, cone tracing linearly increases the cone's aperture, allowing it to sample a larger volume of the scene per step, which is particularly effective for approximating soft shadows and global illumination in voxel grids [S2, unofficial][S3, unofficial].

## How it works
Cone tracing extends the generic ray marching loop by maintaining a cone radius that grows linearly with distance [S2, unofficial]. The core logic involves comparing the cone's geometric extent against the scene's distance field or voxel density to determine step sizes and occlusion [S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs**: Ray origin $\mathbf{o}$, normalized ray direction $\mathbf{d}$, scene function $S(\mathbf{p})$ returning SDF value or voxel color/density, maximum distance $t_{max}$, aperture parameter defined as $2\tan(\theta/2)$, and voxel size $v_{size}$ for voxel grids [S2, unofficial][S3, unofficial].
*   **Outputs**: Accumulated color/opacity, hit distance, or shadow intensity [S3, unofficial][S4, unofficial].

### Data Structures
*   **State Variables**: Accumulated distance $t$, current cone radius $r$, current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$, accumulated color/opacity $color$ (vec4), and step distance counter $dist$ [S3, unofficial].

### Parameters
*   **Aperture**: Defined by angle $\theta$. The parameter $a_2$ is calculated as $a_2 = \max(v_{size}, 2\tan(\theta/2))$ to avoid square roots and ensure a non-zero value [S3, unofficial]. Typical aperture angle is 30 degrees [S3, unofficial].
*   **Voxel Size**: $v_{size}$, used to initialize distance and ensure non-zero minimum aperture [S3, unofficial].
*   **Quality/Step Factor**: A multiplier for the step size, typically $0.7$ [S3, unofficial].

### Algorithm Steps
1.  **Initialization**:
    *   Set $t = 0$, $color = (0, 0, 0, 0)$ [S3, unofficial].
    *   Calculate $a_2 = \max(v_{size}, 2\tan(\theta/2))$ [S3, unofficial].
    *   Initialize distance counter $dist = v_{size} \times \text{offset}$ or $0$ [S3, unofficial].
2.  **Marching Loop**:
    *   While $color.a < 1.0$ and $dist < t_{max}$:
        *   Calculate current cone diameter $D = \max(v_{size}, dist \times a_2)$ [S3, unofficial].
        *   In SDF contexts, the shape traced is a cone with a hemisphere on the end. Intersection occurs if the SDF value is less than the current test radius at any point along the horizontal center line [S2, unofficial].
        *   Calculate Level of Detail (LOD) for voxel access: $lod = \log_2(D \times u_{voxelCount})$, clamped to a maximum (e.g., 10) [S3, unofficial].
        *   Update position: $\mathbf{p} = \mathbf{o} + \mathbf{d} \times dist$ [S3, unofficial].
        *   Check boundary: If $\mathbf{p}$ is outside the voxel grid, break loop [S3, unofficial].
        *   Fetch voxel data: $cc = \text{texture\_fetch}(\mathbf{d}, \mathbf{p}, \min(lod, 10))$ [S3, unofficial].
        *   Accumulate color: $color += (1 - color.a) \times cc$, which scales the fetched color by the unoccluded area [S3, unofficial].
        *   Advance distance: $dist += D \times \text{quality}$ (e.g., $0.7$) [S3, unofficial].
        *   Update $t += \text{step}$ where step is derived from $dist$ or $D$ [G].
3.  **Termination**:
    *   Return $color.rgb$ [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cone_trace(ray_origin, ray_direction, voxel_texture, voxel_count, voxel_size, aperture_angle_deg, max_dist):
    """
    Cone tracing for voxel-based volume rendering or soft shadows.
    
    Args:
        ray_origin (vec3): Start of the ray.
        ray_direction (vec3): Normalized direction.
        voxel_texture (Texture3D): The voxel grid.
        voxel_count (int): Number of voxels per axis.
        voxel_size (float): Size of one voxel.
        aperture_angle_deg (float): Cone aperture angle in degrees.
        max_dist (float): Maximum tracing distance.
        
    Returns:
        vec3: Accumulated color.
    """
    # Parameters
    # Convert degrees to radians inline
    aperture_tan_half = 2.0 * (aperture_angle_deg * 3.141592653589793 / 360.0)
    a2 = max(voxel_size, aperture_tan_half)
    
    color = vec4(0.0)
    dist = voxel_size  # Initialize distance counter [S3, unofficial]
    
    quality = 0.7  # Step factor [S3, unofficial]
    
    while color.a < 1.0 and dist < max_dist:
        diameter = max(voxel_size, dist * a2)
        lod = log2(diameter * voxel_count)
        lod = clamp(lod, 0.0, 10.0)
        
        pos = ray_origin + ray_direction * dist
        
        # Check if position is inside the voxel grid bounds
        if not (all(0.0 <= pos[i] < voxel_count * voxel_size for i in range(3))):
            break
            
        # Standard 3D texture trilinear fetch at specified LOD
        cc = texture_fetch(voxel_texture, pos, lod)
        
        # Accumulate color scaled by unoccluded area
        color += (1.0 - color.a) * cc
        
        dist += diameter * quality
        
    return color.rgb
```

### Edge Cases and Pitfalls
*   **Geometric Interpretation**: The statement "If the SDF value is smaller than the current radius, the cone has intersected an object" is inaccurate if interpreted as a strict geometric cone. The shape traced by linearly increasing radius is a cone with a hemisphere on the end. Intersection occurs if the distance to the nearest surface is less than the current test radius at any point along the horizontal center line [S2, unofficial].
*   **Light Leaking**: Implementing soft shadows via cone tracing can be tricky to get without artifacts or light leaking [S4, unofficial].
*   **Anisotropic Voxels**: Shadows cannot work on an anisotropic voxel grid [S5, unofficial].
*   **Precision**: LOD calculations must be clamped to prevent out-of-bounds texture fetches [S3, unofficial].

## Subtopics

### [Soft Shadows via Cone Tracing](6043-soft-shadows-via-cone-tracing.md)
Soft shadows via cone tracing approximate soft shadow boundaries and light scattering by casting a cone $\Psi$ from a surface point towards the light source instead of a single ray. Unlike standard shadow rays that only measure binary occlusion, this method aggregates extinction values within the cone to estimate both occlusion and scattered light, producing visually plausible soft shadow borders. It is distinguished from its sibling [Cone Tracing](5679-cone-tracing.md) by its specific application to light transport in participating media, where the cone aperture controls the softness and scattering range.

### Cone Tracing LOD Transition and Dynamic Offset
Handles LOD transitions in clipmap-based voxel cone tracing by computing a dynamic offset for the cone start position based on blend factor and voxel size [S5, unofficial].
1.  Compute `clipmap_blend = fract(lod)`.
2.  Calculate `p0 = start_pos + dir * dist`.
3.  Fetch `voxelSize = float(clipmaps[int(clipmap_index * 10)])`.
4.  Recalculate `p0 = (origin + n * voxelSize * 2.0) + dir * dist` [S5, unofficial].
Shadows cannot work on an anisotropic voxels grid [S5, unofficial].

### Spheretrace_3
A cone-tracing or sphere-tracing variant that uses a helper macro `NEXT_R` to calculate step size based on cone geometry, checking against pixel growth for early exit [S6, unofficial].
*   **Initialization**: $pft=0$, $dt=0$.
*   **Loop**: $i$ from 0 to $st\_stepcount-1$.
*   **Step Calculation**: $dt = ft + NEXT\_R(pft, ft, dt)$.
*   **SDF Evaluation**: $nft = sdf(RAY(r, t + dt), r.v)$.
*   **Accept/Reject**:
    *   If $dt < ft + nft$: accept: $ft = nft$, $t += dt$.
    *   Else: reject: $dt = ft$, $t += dt$, re-evaluate $ft = sdf(RAY(r,t), r.v)$ [S6, unofficial].
*   **Termination**: If $ft < t \times cam\_pixel\_growth$: return $vec3(t - dt, sdf(RAY(r, t - dt), r.v), float(i))$.
*   **Formula**: $NEXT\_R(r_0, r_1, d) = STEP\_SIZE\_REDUCTION \times (-r_1 \times \frac{r_0 - r_1 - d}{r_0 - r_1 + d})$ where $r_0, r_1$ are previous cone radii/distances and $d$ is previous step [S6, unofficial].

## Operating characteristics
*   **Time Complexity**: Generally faster than standard ray marching for soft shadows and GI because the cone covers a larger volume, reducing the number of samples needed to determine occlusion or accumulate light [S1, unofficial][S2, unofficial]. However, it is computationally expensive compared to hard shadows [S4, unofficial].
*   **Memory Complexity**: Requires access to voxel textures or SDF data. In voxel implementations, mipmapped textures are used, requiring memory proportional to the voxel grid size [S3, unofficial].
*   **Strengths**: Efficient approximation of soft shadows and indirect lighting; low additional cost to normal sphere trace for intersection information [S2, unofficial].
*   **Limitations**: Can suffer from light leaking and artifacts if not implemented carefully; not energy conservative without attenuation factors [S4, unofficial]; shadows do not work on anisotropic voxel grids [S5, unofficial].
*   **When to Use**: When soft shadows or approximate global illumination are needed in voxel-based or SDF scenes, and performance allows for the increased sampling volume [S3, unofficial][S4, unofficial].
*   **When Not to Use**: When hard shadows are sufficient, or when anisotropic voxel grids are used for shadows [S5, unofficial].

## Background
Cone tracing was introduced as an acceleration technique in the context of beam and cone tracing, where thick rays are approximated by cones to save computation [S1, unofficial]. It was later extended for use in Signed Distance Field (SDF) rendering [S2, unofficial] and voxel cone tracing for real-time global illumination and soft shadows [S3, unofficial][S4, unofficial]. The technique is notable for its ability to provide useful intersection information with very little additional cost to normal sphere tracing [S2, unofficial].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S2] Reading thesis on cone tracing, did the author make a mistake?, https://computergraphics.stackexchange.com/questions/9508/reading-thesis-on-cone-tracing-did-the-author-make-a-mistake, fetched 2026-10-26 (unofficial)
[S3] righier/gidemo, https://github.com/righier/gidemo, fetched 2026-10-26 (unofficial)
[S4] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
[S5] Fix voxel GI/AO cone tracing, https://github.com/armory3d/armory/pull/3343, fetched 2026-10-26 (unofficial)
[S6] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
