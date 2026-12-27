# Scan-line Volume Rendering

Also called: Geometrically-Based Light Shaft (Li), Max's Scan-line Method, Scan-Line Volumetric Shadow

## Overview
Scan-line Volume Rendering is a technique for rendering light shafts in participating media by computing radiance reaching the viewer through single-scattering integration over illuminated regions only [S1][S2, unofficial]. It distinguishes itself from full ray marching by using a scan-line approach combined with geometric shadow volumes to identify and integrate light only within lit segments of the medium [S1][S2, unofficial].

## How it works
**Inputs:**
- Camera view ray or scan-line path through the participating medium [S1][S2, unofficial].
- Light source definition (point light or directional light at infinity) [S1][S2, unofficial].
- Participating medium properties (extinction coefficient $\sigma_t$, assumed constant) [S1][S2, unofficial].
- Scene geometry (polygons) used to construct shadow and illumination volumes [S1][S2, unofficial].

**Outputs:**
- Pixel radiance value for the current scan-line or ray [S1][S2, unofficial].

**Data Structures:**
- **Shadow Volume:** Geometric representation of the region occluded from the light source by scene geometry [S1][S2, unofficial].
- **Illumination Volume:** Intersection of the participating medium and the region directly illuminated by the light source, representing the complement of the shadow volume within the medium bounds [S1][S2, unofficial].
- **Scan-line/Ray:** 1D or 3D path through the medium along which integration occurs [S1][S2, unofficial].

**Steps:**
1. **Construct Volumes:** Determine the shadow volume cast by scene geometry from the light source [S1][S2, unofficial].
2. **Define Illumination Volume:** Compute the lit portion of the participating medium as the complement of the shadow volume within the medium bounds [S1][S2, unofficial].
3. **Identify Lit Segments:** For each scan-line, calculate the intersection of the view ray with the illumination volume to yield one or more line segments where scattering occurs [S1][S2, unofficial].
4. **Integrate Scattering:** For each lit segment, compute the single-scattering contribution [S1][S2, unofficial].
   - The method employs an analytical approach to solve the scattering integral instead of a discrete airlight integral, exploiting graphics hardware to execute the calculation on each volume surface [S2, unofficial].
   - For a point light, the medium assumes constant density and isotropic scattering [S1][S2, unofficial].
   - For a light at infinity, the method supports constant or layered density with any phase function [S1].
5. **Composite:** Sum the contributions from all lit segments to form the final pixel color [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scan_line_volume_rendering(view_ray, light_source, medium, geometry):
    # Construct shadow volume from geometry and light source
    shadow_volume = construct_shadow_volume(geometry, light_source)
    # Define illumination volume as lit portion of medium
    illumination_volume = compute_illumination_volume(medium, shadow_volume)
    # Identify lit segments along the view ray
    lit_segments = intersect_ray_with_volume(view_ray, illumination_volume)
    radiance = 0.0
    for segment in lit_segments:
        # Integrate single scattering analytically or via hardware
        # Exact analytical formula and hardware execution details are not provided in the sources [Comment]
        contribution = integrate_single_scattering(segment, light_source, medium)
        radiance += contribution
    return radiance
```

**Formulas:**
The exact analytical integral formula is not given in the sources. The method computes radiance $L$ by summing single-scattering contributions over lit segments, where the integral accounts for light attenuation and phase function evaluation [S1][S2, unofficial].

**Parameters:**
- **Scattering Assumption:** Isotropic [S2, unofficial].
- **Density:** Constant [S1][S2, unofficial].
- **Light Types:** Point light or light at infinity (directional) [S1].

**Edge Cases and Pitfalls:**
- **Multiple Scattering:** The method does not account for multiple scattering, limiting accuracy in dense media [S2, unofficial].
- **Complex Geometry:** Constructing accurate shadow and illumination volumes for complex polygonal scenes can be computationally expensive [S1].
- **Precision:** Analytical integration requires careful handling of exponential attenuation terms to avoid precision loss in deep scenes [G].

## Subtopics

### Nishita’s Ray-Casting Variant
Uses shadow and illumination volume concepts but relies on ray casting rather than scan-line processing, and extends to spotlights with angular distributions [S1]. Choose when dynamic lighting or complex angular light distributions are required. [11370-volumetric-scattering-via-ray-marching-single-light.md]

### Consolidated Volumes (Li)
Introduces a consolidated volume representation for shafts of light and shadow to simulate atmospheric scattering, using hardware-accelerated integral calculation on volume surfaces [S2, unofficial]. Choose when interactive rates are needed and hardware acceleration is available. [11370-volumetric-scattering-via-ray-marching-single-light.md]

## Operating characteristics
- **Time Complexity:** Depends on the complexity of the shadow volume construction and the number of lit segments per ray [S1][S2, unofficial].
- **Memory Complexity:** Requires storage for shadow and illumination volumes, which scales with scene geometry complexity [S1][S2, unofficial].
- **Strengths:** Efficient for rendering light shafts in scenes with clear light sources and occluders; exploits hardware for integral calculation [S2, unofficial].
- **Limitations:** Limited to single scattering; assumes constant density and isotropic scattering; not suitable for dynamic, highly scattering media [S1][S2, unofficial].
- **When to Use:** Rendering light shafts in participating media with known light sources and static geometry [S1][S2, unofficial].
- **When Not to Use:** Scenes requiring multiple scattering, variable density, or complex phase functions beyond isotropic [S1][S2, unofficial].

## Background
The method was introduced by Max [54] as a scan-line based approach to deal with shadow volumes to account for glow in haze [S1]. It was later extended by Nishita et al. [62], who adopted the use of shadow and illumination volumes but switched to a ray-casting approach and extended it to spotlights [S1]. Li [45] further proposed consolidated volume representations and analytical integration approaches [S2, unofficial]. The method is part of the broader family of single-scattering volume rendering techniques [S1][S2, unofficial].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
