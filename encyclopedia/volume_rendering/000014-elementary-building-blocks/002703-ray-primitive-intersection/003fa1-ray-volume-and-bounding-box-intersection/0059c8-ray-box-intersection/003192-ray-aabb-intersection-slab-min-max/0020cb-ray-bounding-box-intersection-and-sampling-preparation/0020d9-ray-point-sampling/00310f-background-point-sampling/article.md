# Background Point Sampling

Also called: Adaptive point sampling

## Overview
Background Point Sampling generates sample points along rays for regions outside the object's bounding box to ensure accurate appearance modeling during optimization [S1, S2, unofficial]. It uses a non-uniform distribution controlled by a preservation parameter, allocating samples based on depth relative to the foreground object [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $O$, ray direction $D$, maximum t-value for the ray $t_{inner}$ (intersection with the approximated foreground bounding box), number of samples per ray $N_{samples}$, and preservation parameter $bg\_preserve$ [S1, unofficial].
*   **Outputs:** Array of 3D point coordinates $P$ along the ray in the background region [S1, unofficial].

**Data Structures:**
*   $t_{inner}$: Scalar float, the t-value where the ray exits the foreground bounding box [S1, unofficial].
*   $bg\_preserve$: Scalar float, typically in $[0, 1]$ [S1, unofficial].
*   $N_{samples}$: Integer, number of samples to generate for the background [S1, unofficial].

**Steps:**
1.  Iterate through sample indices $i_{step}$ from $0$ to $N_{samples} - 1$ [S1, unofficial].
2.  Calculate the original outer t-coordinate $ori\_t_{outer}$ using the formula:
    $$ ori\_t_{outer} = t_{inner} - 1.0 + \frac{1.0}{1.0 - \frac{i_{step}}{N_{samples}}} $$
    [S1, unofficial]
3.  Calculate the original 3D point coordinates in world space:
    $$ ori\_ray\_pts_x = O_x + D_x \cdot ori\_t_{outer} $$
    $$ ori\_ray\_pts_y = O_y + D_y \cdot ori\_t_{outer} $$
    $$ ori\_ray\_pts_z = O_z + D_z \cdot ori\_t_{outer} $$
    [S1, unofficial]
4.  Calculate the distance from the origin:
    $$ t_{outer} = \sqrt{ori\_ray\_pts_x^2 + ori\_ray\_pts_y^2 + ori\_ray\_pts_z^2} $$
    [S1, unofficial]
5.  Calculate the maximum absolute coordinate component:
    $$ ori\_ray\_pts\_m = \max(|ori\_ray\_pts_x|, |ori\_ray\_pts_y|, |ori\_ray\_pts_z|) $$
    [S1, unofficial]
6.  Calculate the radius factor:
    $$ R_{outer} = \frac{t_{outer}}{ori\_ray\_pts\_m} $$
    [S1, unofficial]
7.  Calculate the scaling factor $o2i\_p$:
    $$ o2i\_p = \left( \frac{R_{outer}^2}{t_{outer}^2} \right) (1 - bg\_preserve) + \left( \frac{R_{outer}}{t_{outer}} \right) bg\_preserve $$
    [S1, unofficial]
8.  Scale the original point coordinates to get the final point:
    $$ p_x = ori\_ray\_pts_x \cdot o2i\_p $$
    $$ p_y = ori\_ray\_pts_y \cdot o2i\_p $$
    $$ p_z = ori\_ray\_pts_z \cdot o2i\_p $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def background_point_sampling(ray_origin, ray_direction, t_inner, n_samples, bg_preserve):
    """
    Generate background sample points along a ray.
    
    Args:
        ray_origin: tuple (ox, oy, oz)
        ray_direction: tuple (dx, dy, dz)
        t_inner: float, max t-value for the ray (exit from foreground bbox)
        n_samples: int, number of samples to generate
        bg_preserve: float, preservation parameter [0, 1]
        
    Returns:
        list of tuples (px, py, pz)
    """
    ox, oy, oz = ray_origin
    dx, dy, dz = ray_direction
    
    points = []
    
    for i_step in range(n_samples):
        # Batch index math: i_ray = idx // N_samples, i_step = idx % N_samples [S1, unofficial]
        
        # Calculate original outer t-coordinate
        ratio = i_step / n_samples
        ori_t_outer = t_inner - 1.0 + 1.0 / (1.0 - ratio)
        
        # Calculate original 3D point coordinates
        ori_ray_pts_x = ox + dx * ori_t_outer
        ori_ray_pts_y = oy + dy * ori_t_outer
        ori_ray_pts_z = oz + dz * ori_t_outer
        
        # Calculate distance from origin
        t_outer = math.sqrt(ori_ray_pts_x**2 + ori_ray_pts_y**2 + ori_ray_pts_z**2)
        
        # Calculate maximum absolute coordinate component
        ori_ray_pts_m = max(abs(ori_ray_pts_x), abs(ori_ray_pts_y), abs(ori_ray_pts_z))
        
        # Avoid division by zero if point is at origin (unlikely for background) [G]
        if ori_ray_pts_m == 0:
            ori_ray_pts_m = 1e-8
            
        # Calculate radius factor
        R_outer = t_outer / ori_ray_pts_m
        
        # Calculate scaling factor o2i_p
        term1 = (R_outer**2 / t_outer**2) * (1 - bg_preserve)
        term2 = (R_outer / t_outer) * bg_preserve
        o2i_p = term1 + term2
        
        # Scale the original point coordinates
        px = ori_ray_pts_x * o2i_p
        py = ori_ray_pts_y * o2i_p
        pz = ori_ray_pts_z * o2i_p
        
        points.append((px, py, pz))
        
    return points
```

**Parameters:**
*   $bg\_preserve$: Float parameter controlling the sampling distribution blend, typically between 0 and 1 [S1, unofficial].
*   $N_{samples}$: The number of samples to generate per ray for the background [S1, unofficial]. The broader system uses at most $N=1024$ total samples per ray [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Division by zero: If $ori\_ray\_pts\_m$ is 0 (point at origin), the calculation of $R_{outer}$ fails. A guard value should be used [G].
*   Precision: Floating point precision issues may arise when $i_{step}$ is close to $N_{samples}$, making the denominator $1.0 - ratio$ very small [G].

## Subtopics

### Random Point Sampling in Bounds
Distributes points uniformly or randomly within a defined bounding volume [G]. Choose when uniform coverage is sufficient and no depth-dependent density variation is needed [G]. [3914-random-point-sampling-in-bounds.md]

### Uncertainty-guided Point Sampling
Allocates samples based on uncertainty metrics of the scene representation [G]. Choose when the scene has regions of high uncertainty requiring denser sampling [G]. [13488-uncertainty-guided-point-sampling.md]

## Operating characteristics
*   **Time Complexity**: $O(N_{samples})$ per ray, as it performs a constant number of arithmetic operations per sample [G].
*   **Memory Complexity**: $O(N_{samples})$ to store the generated points [G].
*   **Strengths**: Provides a non-uniform distribution that adapts to depth, potentially improving appearance modeling for background regions compared to uniform sampling [G].
*   **Limitations**: The specific distribution is heuristic and controlled by $bg\_preserve$ [G]. It may not be optimal for all scene types [G].
*   **When to use**: When optimizing neural radiance fields and accurate background appearance is critical, and the background is assumed to be outside the foreground bounding box [G].
*   **When not to use**: When the background is not well-defined by a bounding box or when uniform sampling is sufficient [G].

## Background
The method is described as adaptive point sampling for accurate appearance modeling in interactive radiance field rendering [S2, unofficial]. It divides samples into three regions: most are linearly allocated to the approximated foreground bounding box, with the remaining samples distributed in front of the object linearly in depth or behind the object inversely proportional to depth [S2, unofficial]. The implementation details and specific formulas are provided in the DirectVoxGO repository [S1, unofficial].

## Sources
[S1] sunset1995/DirectVoxGO, https://github.com/sunset1995/DirectVoxGO, fetched 2026-10-26 (unofficial)
[S2] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
