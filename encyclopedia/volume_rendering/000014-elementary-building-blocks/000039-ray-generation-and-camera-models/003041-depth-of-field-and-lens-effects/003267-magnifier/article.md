# Magnifier

Also called: Magnification lens, Magnifier volume renderings, Virtual Lens Optics, Volumetric lenses

## Overview
The Magnifier is a focus+context technique for volume rendering that magnifies regions of interest by modifying ray directions to pass through a virtual focal point, while using a transition region to compress context and prevent loss of spatial information [S2]. It solves the problem of isolating details without clipping or losing the surrounding spatial relationship by taking screen area from peripheral regions to dedicate to focal regions [S1, book]. Unlike sibling methods such as [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md) which blur based on depth, or [Sampling-rate-based lens](6758-sampling-rate-based-lens.md) which varies ray density without changing direction, the Magnifier explicitly alters ray geometry to form a cone of interest [S2].

## How it works
**Inputs and Outputs**
*   **Input:** A volumetric dataset (texture), camera parameters (image plane, view direction), lens parameters (center $LC$, radius $lr$, transition width $lb$, virtual focal point $F$) [S2].
*   **Output:** A 2D image where the focal region is magnified and the transition region is compressed [S2].

**Data Structures**
*   **Lens Parameters:** A struct or set of variables holding:
    *   $LC$: 2D vector, center of the lens on the image plane [S2].
    *   $lr$: Scalar, radius of the lens [S2].
    *   $lb$: Scalar, width of the transition region [S2].
    *   $F$: 3D vector, virtual focal point in world/view space [S2].
*   **Volume Data:** 3D texture or grid supporting mip-mapping for anti-aliasing [S2].

**Numbered Steps**
1.  **Initialize Lens:** Position the lens on the image plane with center $LC$ and radius $lr$. Define the virtual focal point $F$ parallel to the image plane [S2].
2.  **Iterate Pixels:** For each pixel on the image plane, determine its position $P_I$ (intersection of the ray with the image plane) relative to $LC$ [G].
3.  **Determine Region:** Calculate the distance $d = |P_I - LC|$ [G].
    *   If $d > lr$: The pixel is outside the lens [S1, book].
    *   If $d \le lr - lb$: The pixel is in the **magnification region** [S2].
    *   If $lr - lb < d \le lr$: The pixel is in the **transition region** [S2].
4.  **Compute Ray Direction:**
    *   **Magnification Region:** The ray originates at $P_I$ and passes through $F$ [S2].
    *   **Transition Region:**
        1.  Calculate the intersection point $P_F$ on the virtual lens focus plane (parallel to image plane containing $F$) [S2]. The formula derived from similar triangles is:
            $$ P_F = F + \frac{P_I - LC}{|P_I - LC|} \cdot |P_F - F| $$
            Where $|P_F - F|$ is determined by the ratio:
            $$ \frac{|P_F - F|}{|P_I - LC| - (lr - lb)} = \frac{lr}{lb} $$
            Solving for $|P_F - F|$: [G]
            $$ |P_F - F| = \frac{lr}{lb} \left( |P_I - LC| - (lr - lb) \right) $$
        2.  Compute the final ray direction:
            $$ \text{ray\_dir} = P_F - P_I $$
            [S2]
5.  **Anti-Aliasing:** In the transition region, ray sampling rates are low, causing aliasing [S2]. Apply volume texture mip-mapping to adaptively choose the resolution [S2].
    *   Calculate the magnification factor $m_f$ for a point $P_R$ (the point on the object surface intersected by the ray, or projected point):
        $$ m_f = \left( \frac{|P_R - P_{RI}|}{|F - LC|} \cdot \frac{l_b}{l_r} - 1 \right) + 1 $$
        Where $P_{RI}$ is the orthogonal projection of $P_R$ on the image plane [S2].
    *   Use $m_f$ to select the appropriate mip-map level for volume sampling [S2].
6.  **Ray Casting:** Cast the modified ray into the volume and accumulate color/opacity using standard volume rendering integration [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ray_direction(P_I, LC, lr, lb, F):
    """
    Computes the modified ray direction for a pixel at P_I.
    P_I: 2D vector (x, y) on image plane.
    LC: 2D vector, lens center.
    lr: float, lens radius.
    lb: float, transition width.
    F: 3D vector, virtual focal point.
    Returns: 3D ray direction vector.
    """
    dist = length(P_I - LC)
    
    # Outside lens: no modification
    if dist > lr:
        return vec3(0, 0, -1) # Orthogonal direction [G]

    # Inside lens
    # Calculate PF on the focus plane
    # Formula: |PF - F| = (lr / lb) * (dist - (lr - lb))
    
    if dist <= lr - lb:
        # Magnification region
        return normalize(F - P_I)
    
    else:
        # Transition region
        # Calculate distance from F to PF
        dist_PF_F = (lr / lb) * (dist - (lr - lb))
        
        # Direction from LC to PI
        dir_LC_PI = normalize(P_I - LC)
        
        # PF is F shifted by dir_LC_PI scaled by dist_PF_F
        PF = F + dir_LC_PI * dist_PF_F
        
        return PF - P_I

def get_mipmap_level(P_R, P_RI, F, LC, lb, lr):
    """
    Calculates the magnification factor to determine mip-map level.
    P_R: 3D point on object surface.
    P_RI: 2D projection of P_R on image plane.
    """
    dist_PR_PRI = length(P_R - P_RI) # 3D distance
    dist_F_LC = length(F - LC)      # 3D distance (assuming LC is 2D on z=0 plane, F is 3D)
    
    mf = (dist_PR_PRI / dist_F_LC) * (lb / lr) - 1 + 1
    return mf
```

**Parameters**
*   $LC$: Center point of the lens on the image plane [S1, book].
*   $lr$: Radius of the lens. Controls the size of the magnification region [S2].
*   $lb$: Width of the transition region. Controls the smoothness of the magnification-to-context transition [S2].
*   $F$: Virtual focal point. Moving $F$ closer to the image plane increases the magnification factor [S2].

**Edge Cases and Pitfalls**
*   **Aliasing:** The transition region has low ray sampling rates, leading to aliasing. Anti-aliasing techniques can be applied to generate better results, such as using volume texture mip-mapping [S2].
*   **Loss of Context:** Without the transition region, objects between orthogonal and focused rays would be invisible. The transition region compresses these objects to maintain spatial continuity [S2].
*   **Precision:** Calculations involving small differences in distances (e.g., $dist - (lr - lb)$) may suffer from floating-point precision issues near the boundaries [G].

## Subtopics

### [Sampling-rate-based lens](6758-sampling-rate-based-lens.md)
Modifies spatial density of rays without altering directions, keeping rays parallel but varying start positions.

### [Feature-based lens](7436-feature-based-lens.md)
Dynamically defines the magnification region shape based on segmented features rather than a fixed geometric primitive.

### [Bounded Lens](23930-bounded-lens.md)
Restricts the magnification effect to a specific bounded region (e.g., rectangle) to reduce computational load.

### [Circular-cubic lens](23939-circular-cubic-lens.md)
Applies a circular-cubic distortion function, allowing simultaneous clipping and magnification.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, book][S2].
*   **Memory Complexity:** Not given in the sources [S1, book][S2].
*   **Strengths:** Provides smooth focus+context without clipping; software-based implementation allows arbitrary shapes; interactive adjustment of focal point and radius is feasible with GPU acceleration [S2].
*   **Limitations:** Requires anti-aliasing techniques (mip-mapping) to handle the transition region; computational cost increases with the number of rays cast into the volume [S1, book][S2].
*   **When to use:** When detailed inspection of specific regions is needed while maintaining spatial context of the surrounding volume [G].
*   **When not to use:** When performance is critical and anti-aliasing overhead is unacceptable, or when the region of interest is not spatially contiguous [G].

## Background
The Magnifier was introduced as part of a framework for illustrative focus+context approaches in interactive volume visualization [S1, book]. It is based on geometric optics and conforms to sampling theory [S2]. The method was developed to provide users with a means for close inspection of regions of interest in volumetric objects without the loss of spatial context inherent in simple clipping or magnification [S1, book][S2]. The work is attributed to S. Bruckner, M. E. Gröller, K. Mueller, B. Preim, and D. Silver [S1, book].

## Sources
[S1] Illustrative Focus+Context Approaches in Interactive Volume Visualization, https://doi.org/10.4230/dfu.sciviz.2010.136, fetched 2026-10-26 (book)
[S2] PDF The Magic Volume Lens: An Interactive Focus+Context Technique for ..., https://www3.cs.stonybrook.edu/~mueller/papers/lens_highres.pdf, fetched 2026-10-27
