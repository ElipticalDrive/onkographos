# Filterable Occlusion Maps for Isosurface Ambient Occlusion

Also called: FO Maps, Filterable Occlusion Maps

## Overview
Filterable Occlusion Maps (FO Maps) is a method for rendering isosurfaces with dynamic ambient occlusion and soft shadows at interactive rates by approximating occlusion as the percentage of occluding voxels in a region [S1]. It replaces the geometric definition of ambient occlusion (casting hundreds or thousands of rays) with a statistical approximation computed via image-processing operations on volume data [S1]. Unlike pre-computed lighting effects which suffer from aliasing unless high-resolution memory is used, or summed area tables which require recomputation when transfer functions change, FO Maps uses filterable representations (such as variance or convolution shadow maps) to allow dynamic approximation without significant memory overhead or recomputation costs [S1].

## How it works
**Inputs:**
*   Volume dataset $V$ [S1].
*   Iso-surface value $T$ [S1].
*   Surface point $P$ [S1].
*   Surface normal $N$ at the point of interest [S1].
*   Filterable Occlusion Map data structures (pre-computed from $V$) [S1].

**Outputs:**
*   Occlusion factor $A$ for the surface point [S1].

**Data Structures:**
The method relies on "filterable representations" of the distribution of values in the region above the surface point [S1]. Variance shadow maps store the first and second moments of the depth distribution, allowing for efficient soft shadow and occlusion approximation [S1]. Convolution shadow maps store pre-convolved depth values, allowing for efficient filtering during sampling [S1].

**Numbered Steps:**
1.  **Pre-computation:** Generate filterable representations of the volume data by creating compact maps that represent the distribution of occluding voxels in regions above the surface [S1].
2.  **Sampling:** Choose different sampling patterns from the filterable maps to dynamically approximate ambient occlusion and/or soft shadows [S1].
3.  **Occlusion Evaluation:** Evaluate the occlusion amount using one of two methods based on the sampled data [S1]:
    *   **All-or-nothing method:** Determine if a ray in direction $\omega_i$ hits an occluding voxel [S1].
    *   **Partial occlusion method:** Determine the unobstructed distance to the first occlusion and apply a fall-off function [S1].

**Formulas:**
The weighted contribution of incoming radiance is approximated by discretizing the domain $\Omega$ into $k$ sectors [S1]:

$$ \sum_{i=0}^{k} N \cdot L(\omega_i)\Delta\omega $$

Where:
*   $L(\omega)$ is the radiance arriving from direction $\omega$ [S1].
*   $\Omega$ is the set of directions above the surface point (where $N$ is the surface normal and $N \cdot \omega > 0$) [S1].
*   $N$ is the surface normal [S1].
*   $\Delta\omega$ is the solid angle of each discretized sector [G].

For isosurface models, computing $L(\omega_i)$ is heavily simplified [S1]:
*   If a ray ever enters the iso-surface, it immediately becomes fully occluded [S1].
*   **All-or-nothing:** $L(\omega_i) = 0$ when $\omega_i$ hits an occluding voxel; otherwise $L(\omega_i) = 1$ [S1].
*   **Partial occlusion:** $L(\omega_i)$ uses the unobstructed distance to the first occlusion to determine the amount of occlusion using a basic linear or quadratic fall-off function [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_fo_maps_ao(surface_point, normal, k, method):
    # Discretize the hemisphere defined by the normal into k sectors [G]
    directions = []
    for i in range(k):
        theta = sqrt(i / k) * pi
        phi = 2 * pi * i
        # Convert spherical to Cartesian and rotate to align with normal [G]
        directions.append(cartesian_from_spherical(theta, phi, normal))
    delta_omega = (4 * pi) / k

    weighted_radiance = 0.0
    for omega in directions:
        # Query the filterable map for the unobstructed distance to the first occluding voxel [S1]
        distance = query_filterable_map(surface_point, omega)
        if distance is None: # Ray enters the iso-surface, fully occluded [S1]
            L = 0.0
        else:
            if method == 'all_or_nothing':
                L = 1.0 # Unobstructed [S1]
            else: # partial occlusion method [S1]
                # Apply basic linear or quadratic fall-off function [S1]
                L = max(0.0, 1.0 - distance / max_sample_distance)
        weighted_radiance += dot(normal, omega) * L * delta_omega
    return weighted_radiance

def cartesian_from_spherical(theta, phi, normal):
    # Standard basis rotation to align spherical coordinates with surface normal [G]
    x, y, z = sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)
    # Rotate (x,y,z) to align z-axis with normal [G]
    return rotate_to_vector((x, y, z), normal)

def query_filterable_map(point, direction):
    # Standard texture lookup or ray-march on the pre-computed filterable map [G]
    # Returns unobstructed distance or None if occluded
    return sample_map_depth(point, direction)
```

**Parameters:**
*   **Fall-off function:** Basic linear or quadratic [S1].
*   **Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   The all-or-nothing method results in complete occlusion in tight spaces or completely occluded spaces, whereas the partial occlusion method works better in these scenarios [S1].
*   Pre-computed lighting effects can result in significant aliasing artifacts unless twice the original resolution is used, resulting in an 8X-100X memory footprint [S1]. FO Maps avoids this by using filterable representations [S1].
*   Summed area tables must be recomputed whenever the transfer function or isosurface changes, whereas FO Maps allows dynamic approximation [S1].

## Subtopics

### Variance Shadow Maps
A type of filterable representation used to store the first and second moments of the depth distribution, allowing for efficient soft shadow and occlusion approximation [S1]. Chosen when smooth, blur-based occlusion is desired [S1]. See [Ambient Occlusion via Geometry/Neighbors](5936-ambient-occlusion-via-geometry-neighbors.md).

### Convolution Shadow Maps
A type of filterable representation that stores pre-convolved depth values, allowing for efficient filtering during sampling [S1]. Chosen when specific kernel shapes are required for occlusion blurring [S1]. See [Ambient Occlusion via Geometry/Neighbors](5936-ambient-occlusion-via-geometry-neighbors.md).

## Operating characteristics
*   **Time Complexity:** Interactive rates are claimed due to the replacement of ray casting with image-processing operations on compact maps [S1].
*   **Memory Complexity:** Minimal pre-computation time and memory compared to pre-computed lighting (which can be 8X-100X the original resolution) [S1].
*   **Strengths:** Dynamic approximation of ambient occlusion and soft shadows; avoids aliasing artifacts of pre-computed lighting; avoids recomputation costs of summed area tables when transfer functions change [S1].
*   **Limitations:** The approximation assumes that the percentage of occluding voxels surrounding the surface provides a good approximation to the percentage of rays that would be occluded, which is not strictly correct in all cases [S1].
*   **When to use:** Interactive volume rendering of isosurfaces requiring dynamic lighting changes [S1].
*   **When not to use:** When strict physical accuracy of ray-traced ambient occlusion is required, or in scenes with extremely complex occlusion where the voxel-based statistical approximation fails [S1].

## Background
The method was proposed by E. Penner & R. Mitchell in 2008 [S1]. It addresses limitations in previous volume illumination methods, such as pre-computed global illumination which suffers from aliasing and high memory usage [WPH06, BB08], and summed area tables which require recomputation when transfer functions change [DP07]. It builds on the concept of using statistical approximations for lighting, similar to soft shadow mapping algorithms [S1].

## Sources
[S1] Isosurface Ambient Occlusion and Soft Shadows with Filterable Occlusion Maps, https://doi.org/10.2312/vg/vg-pbg08/057-064, fetched 2026-10-26
