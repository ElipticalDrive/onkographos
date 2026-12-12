# Lens Shift
Also called: Aperture Transformation, Depth of Field Effect, Lens Shift Sampling
## Overview
Lens shift is a ray generation technique that distributes rays over a finite aperture to blur the image outside a focal region, thereby improving depth perception [S1]. It differs from standard thin lens models by explicitly transforming a base lens interaction point to a target aperture using a scaling factor and Jacobian, allowing for efficient reuse of random samples [S2].
## How it works
**Inputs and Outputs:**
*   Input: Base lens interaction point $x_{\text{lens}}$ on a base aperture of radius $r$, target aperture radius $r'$, and base shutter time $x_{\text{time}}$ [S2].
*   Output: Shifted lens point $x'_{\text{lens}}$ and shifted time $x'_{\text{time}}$ [S2].

**Data Structures:**
*   Ray structure: Contains origin, direction, accumulated opacity, and a child pointer for adaptive supersampling [S1].
*   Slab queue: Stores slabs to be processed, modified to handle the shifted ray origins [S1].

**Steps:**
1.  **Jitter Eyepoint:** Distribute rays over a finite aperture to blur the image outside the focal region [S1]. This effectively involves jittering the eyepoint [S1].
2.  **Transform Lens Point:** Transform the point on the base camera lens aperture (assumed disk-shaped) towards the target camera lens aperture using reused random numbers [S2]. The transformation is defined as:
    $$x'_{\text{lens}} = \frac{r'}{r} \cdot x_{\text{lens}}$$
    The Jacobian of this transformation is:
    $$\left| S'_{i \rightarrow j}(x_{\text{lens}}) \right| = \frac{r^2}{r'^2}$$
    where $r$ and $r'$ are the base and target aperture radii, respectively [S2].
3.  **Reuse Shutter Time:** Reuse the base shutter time sampled within the camera shutter interval:
    $$x'_{\text{time}} = x_{\text{time}}$$
    The Jacobian of this time shift is 1:
    $$\left| S'_{i \rightarrow j}(x_{\text{time}}) \right| = 1$$
    [S2].
4.  **Modify Slice Processing Order:** Because the jittering of the eyepoint shifts ray origins, the slice processing order must be modified to account for the minimum and maximum $z$ extents of the lens (eyepoint range) [S1].
5.  **Double Pass Processing:** Slabs between the minimum and maximum $z$ extents of the lens must be processed twice [S1]. This ensures all voxels are taken into account when precision is necessary [S1].
6.  **Adaptive Supersampling:** Each ray holds a child pointer [S1]. If its accumulated opacity approaches unity, it may halt the processing of its child rays by removing them from the slab queue [S1]. This allows the method to automatically compute the number of child rays necessary to maintain a given sampling rate, independent of screen resolution [S1].

**Parameters:**
*   Aperture size: Controls the amount of blur [S1]. Typical values include f/2, f/5.6, and f/11 (fill) [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The transformation relies on the ratio of radii $r'/r$. If $r'$ is zero, the transformation is undefined [G]. In practice, $r'$ should be non-zero.
*   **Boundaries:** The double pass through slabs is critical for correctness when ray origins shift across slice boundaries [S1].
*   **Degenerate Input:** If the base and target apertures are not disk-shaped, the simple scaling transformation may not be valid [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lens_shift(x_lens, r, r_prime, x_time):
    """
    Shifts a base lens interaction to a target aperture.
    
    Args:
        x_lens: Base lens interaction point (2D vector).
        r: Base aperture radius.
        r_prime: Target aperture radius.
        x_time: Base shutter time.
        
    Returns:
        x_prime_lens: Shifted lens point.
        x_prime_time: Shifted time.
        jacobian: Jacobian determinant of the lens shift.
        time_jacobian: Jacobian determinant of the time shift.
    """
    if r_prime == 0:
        raise ValueError("Target aperture radius cannot be zero.")
        
    scale = r_prime / r
    x_prime_lens = scale * x_lens
    jacobian = (r ** 2) / (r_prime ** 2)
    
    x_prime_time = x_time
    time_jacobian = 1.0
    
    return x_prime_lens, x_prime_time, jacobian, time_jacobian

def process_slices_with_lens_shift(rays, volume_slices, min_z_lens, max_z_lens):
    """
    Process volume slices accounting for lens shift eyepoint jitter.
    
    Args:
        rays: List of rays with origins and directions.
        volume_slices: List of volume slices sorted by z.
        min_z_lens: Minimum z extent of the lens (eyepoint range).
        max_z_lens: Maximum z extent of the lens (eyepoint range).
    """
    for slice in volume_slices:
        in_lens_range = slice.z_min < max_z_lens and slice.z_max > min_z_lens
        passes = 2 if in_lens_range else 1
        
        for _ in range(passes):
            for ray in rays:
                # Intersect ray with slab and accumulate color/opacity along the segment
                # (exact intersection math and accumulation not specified in sources)
                if ray.origin.z <= slice.z_max and ray.direction.z != 0:
                    t1 = (slice.z_min - ray.origin.z) / ray.direction.z
                    t2 = (slice.z_max - ray.origin.z) / ray.direction.z
                    if t1 > 0:
                        # Accumulate contribution from t1 to t2
                        # Update ray.accumulated_opacity
                        if ray.accumulated_opacity >= 1.0:
                            # Remove child rays from slab queue
                            pass
```
## Subtopics

### Shutter Time Shift
A variant where the base shutter time sampled within the camera shutter interval is reused ($x'_{\text{time}} = x_{\text{time}}$) [S2]. The Jacobian of this shift is 1 ($|S'_{i \rightarrow j}(x_{\text{time}})| = 1$) [S2]. This avoids the cost of re-evaluating occlusions and shading on the complete path due to moving geometry, which would be equivalent to constructing a full path [S2].

## Operating characteristics
*   **Time Complexity:** The method requires two passes through the slabs between the minimum and maximum $z$ extents of the lens [S1]. This doubles the processing cost for those specific slabs [S1]. Adaptive supersampling ensures that no computation effort is wasted by oversampling regions close to the eyepoint [S1].
*   **Memory Complexity:** Requires storing a child pointer for each ray to manage adaptive supersampling and the slab queue [S1].
*   **Measured Performance:** In a test with approximately 12 million samples inside the volume array, adaptive supersampling reduced the sample count to about 6 million while maintaining the same minimum sampling rate [S1].
*   **Strengths:** Automatically computes the number of child rays necessary to maintain a given sampling rate, independent of screen resolution [S1]. Provides a guarantee that all voxels are taken into account when precision is absolutely necessary [S1].
*   **Limitations:** Requires modifying the slice processing order and performing a double pass through certain slabs, which can complicate implementation [S1].
*   **When to use:** When depth perception is critical and adaptive sampling is desired to maintain quality while reducing computation in out-of-focus regions [S1].
## Background
The concept of distributing rays over a finite aperture to blur the image outside the focal region was introduced by Potmesil and Cook in 1982 and 1984, respectively [S1]. The specific lens shift method described here, which transforms the point on the camera lens aperture using reused random numbers, is based on the work of KSKAC02, HGP*19, Schwarzhaupt [Sch19], and Fraboni et al. [FINB19] [S2]. The efficient ray tracing technique for volume rendering with perspective projection, which includes the slice processing order modification for lens shift, was presented in [S1].
## Sources
[S1] An efficient method for volume rendering using perspective projection, https://doi.org/10.1145/99308.99329, fetched 2026-10-26
[S2] Volumetric Multi‐View Rendering, https://doi.org/10.1111/cgf.14481, fetched 2026-10-26
