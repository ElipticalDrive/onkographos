# Indirect Diffuse Light and Ambient Occlusion Calculation

Also called: Indirect Diffuse Illumination, Indirect Light Calculation, Voxel Cone Tracing Indirect Diffuse Illumination

## Overview
This method calculates indirect diffuse lighting and ambient occlusion by tracing multiple cones from a surface point to cover the hemisphere above it [S1, unofficial]. It approximates the geometry term of the rendering equation by sampling light stored in voxels and scaling the accumulated radiance [S1, unofficial]. Unlike random Monte Carlo sampling, it uses a predetermined, fixed, and symmetrically spaced set of cones that almost entirely cover the hemisphere $\Omega$ [S1, unofficial].

## How it works
**Inputs:**
*   Surface position ($P$).
*   Surface normal ($N$).
*   Voxelized scene data containing indirect diffuse radiance.
*   Configuration parameters: number of cones ($NUM\_CONES$), cone directions array ($coneDirections$), cone weights array ($coneWeights$), and cone aperture ($\theta$) [S1, unofficial].

**Outputs:**
*   Indirect diffuse color ($Color$).
*   Ambient occlusion factor ($AO$) [S1, unofficial].

**Data Structures:**
*   $coneDirections$: Array of $NUM\_CONES$ normalized 3D vectors that are predetermined, fixed, and symmetrically spaced to cover the hemisphere [S1, unofficial].
*   $coneWeights$: Array of $NUM\_CONES$ floating-point values where the total weights sum to 1.0 [S1, unofficial].

**Parameters:**
*   $NUM\_CONES$: Typically 6 [S1, unofficial].
*   Cone aperture ($\theta$): Cones are described as large with high apertures to coarsely cover the hemisphere [S1, unofficial].

**Algorithm Steps:**
1. Initialize $Color$ to $vec4(0)$ and $AO\_accum$ to $0.0$ [S1, unofficial].
2. For each cone index $i$ from $0$ to $NUM\_CONES - 1$:
   a. Compute the cone direction $D_i = N \times coneDirections[i]$ [S1, unofficial].
   b. Trace the cone to retrieve sampled radiance $R_i$ and occlusion factor $O_i$ [S1, unofficial].
   c. Update $Color \leftarrow Color + coneWeights[i] \times R_i$ [S1, unofficial].
   d. Update $AO\_accum \leftarrow AO\_accum + coneWeights[i] \times O_i$ [S1, unofficial].
3. Calculate final ambient occlusion: $AO = 1.0 - AO\_accum$ [S1, unofficial].
4. Return $FinalColor = Color \times AO$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def indirect_light_calculation(position, normal, num_cones, cone_directions, cone_weights, cone_aperture):
    color = [0.0, 0.0, 0.0, 0.0]
    ao_accum = 0.0
    
    for i in range(num_cones):
        # Compute cone direction relative to surface normal
        cone_dir = [normal[j] * cone_directions[i][j] for j in range(3)]
        
        # Trace cone against voxel grid
        radiance, occlusion = cone_trace(cone_aperture, position, cone_dir)
        
        # Accumulate weighted radiance
        color = [color[j] + cone_weights[i] * radiance[j] for j in range(3)] + [color[3]]
        
        # Accumulate weighted occlusion
        ao_accum += cone_weights[i] * occlusion
        
    # Final ambient occlusion is the inverse of accumulated occlusion
    ao = 1.0 - ao_accum
    
    # Apply ambient occlusion to the indirect diffuse color
    final_color = [color[j] * ao for j in range(3)] + [color[3]]
    
    return final_color

def cone_trace(aperture, start, direction):
    radiance = [0.0, 0.0, 0.0]
    occlusion = 0.0
    distance = voxel_size  # [G] Standard step: retrieve grid spacing
    pos = [0.0, 0.0, 0.0]
    origin = [pos[j] + offset * direction[j] for j in range(3)]  # [G] Standard step: apply offset to avoid self-intersection
    
    while occlusion < 1.0:
        pos = [start[j] + direction[j] * distance for j in range(3)]  # [G] Standard step: step along ray
        # Sample voxel at pos, accumulate radiance and occlusion based on density/aperture [G]
        # Update occlusion and radiance accumulation logic per standard cone tracing [G]
        distance += voxel_size  # [G] Standard step: advance step size
    return radiance, occlusion
```

**Edge Cases and Pitfalls:**
*   **Geometry Term Approximation:** The method approximates the rendering equation's geometry term by assigning additional weight to the surface and normal-perpendicular cone, which compensates for high cone apertures that make exact incidence angle pinpointing difficult [S1, unofficial].
*   **Weight Sum:** The total weights distributed among the cones must sum to 1.0 to maintain correct energy scaling in the approximation [S1, unofficial].
*   **Occlusion Calculation:** Ambient occlusion darkens corners and concavities by accumulating occlusion factors from all cones, ensuring real light behavior simulation [S1, unofficial].

## Operating characteristics
*   **Complexity:** Time and memory complexity are not given in the sources.
*   **Strengths:** Deterministic results due to fixed cone directions; efficient approximation of indirect lighting and ambient occlusion in a single pass [S1, unofficial].
*   **Limitations:** The coarse approximation with large cones may result in blurred indirect lighting and less accurate geometry term estimation compared to higher-sample methods [S1, unofficial].

## Background
This method originates from voxel cone tracing evaluation for real-time applications [S1, unofficial]. It is reminiscent of Monte Carlo integration but replaces random sampling with a fixed, symmetric set of cones to ensure consistent hemisphere coverage [S1, unofficial].

## Sources
[S1] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
