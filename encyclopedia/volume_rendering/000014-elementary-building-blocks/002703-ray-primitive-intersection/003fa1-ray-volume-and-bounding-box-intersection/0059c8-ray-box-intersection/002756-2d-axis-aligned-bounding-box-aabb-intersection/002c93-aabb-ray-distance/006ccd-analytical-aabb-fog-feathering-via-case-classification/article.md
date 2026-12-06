# Analytical AABB Fog Feathering via Case Classification

Also called: Analytical AABB Fog Feathering, Case-Based Fog Integration

## Overview
This method computes the optical density (fog amount) for a ray intersecting an Axis-Aligned Bounding Box (AABB) with edge feathering, where fog density increases linearly from zero at the boundary to a constant value in the interior [S1, unofficial]. It solves the problem of analytically integrating this variable density profile by classifying the ray's geometric relationship to the box into specific cases (miss, parallel pass, corner entry, etc.) and summing their contributions [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $O$ and direction $D$ (normalized) [S1, unofficial].
- AABB defined by min corner $B_{min}$ and max corner $B_{max}$ [S1, unofficial].
- Feather parameter $f$: the distance from the AABB boundary into the volume over which fog density ramps from 0 to 1 [S1, unofficial].
- Constant fog density $\rho_c$ [G].

**Outputs:**
- Fog amount (optical density) $F$ [S1, unofficial].

**Data Structures:**
- The AABB is treated as a 3D box [S1, unofficial].
- The ray is parameterized as $R(t) = O + tD$ [G].

**Steps:**
1. **Compute Ray-Box Intersection:** Calculate the intersection of the ray with the AABB. If the ray misses the box, compute the closest distance $d_{miss}$ from the ray to the box and the parameter $t_{closest}$ where this minimum occurs [S1, unofficial].
2. **Classify Case:** Use the intersection results ($t_{entry}, t_{exit}$) or the miss parameters ($d_{miss}, t_{closest}$) to determine which geometric case applies [S1, unofficial].
3. **Compute Fog Contribution:** Calculate the fog value $F$ based on the classified case. The total fog is the sum of contributions from the relevant geometric segments [S1, unofficial].

**Formulas:**
The fog density $\rho(t)$ increases linearly from 0 to $\rho_c$ over the feather distance $f$ [G]. The optical density is the integral of $\rho(t)$ along the ray path [G].

- **Case: Full Entry (Zero to Constant):** If the view ray goes completely from zero density to constant density, the integrated fog value is directly related to the constant fog value by a factor of $1/2$ [S1, unofficial].
  $$ F = \frac{1}{2} \cdot \rho_c \cdot L_{feather} $$
  This holds because the area under the linear ramp is half the area of the corresponding rectangle [S1, unofficial]. The angle of incidence does not change this ratio, as the rate of change remains constant relative to the path length [S1, unofficial].

- **Case: Partial Entry:** If a fragment is partially inside the non-constant fog, the value is related by a ratio of the distance between the pixel and the edge of the constant region [S1, unofficial]. For example, if the pixel is halfway through the non-constant fog, the value is $1/2$ of $1/2$, or $1/4$ of the full constant fog value [S1, unofficial].
  $$ F = \text{Ratio} \cdot \frac{1}{2} \cdot \rho_c \cdot L_{feather} $$
  Where $\text{Ratio}$ is the fraction of the feather distance traversed [S1, unofficial].

- **Case: Parallel Pass (Camera Outside):** If the camera is outside the fog and the view vector is parallel to the constant fog region, passing only through the non-constant fog, the non-constant fog is essentially constant but at a lowered density [S1, unofficial]. This lowered density is related to the ratio of the distance from the constant density fog [S1, unofficial]. The region has a changing section that increases until the lowered density, then remains constant until it saturates or exits through another changing region [S1, unofficial].

- **Case: Corner Intersection (Zero Density Region):** If the view ray passes through the non-constant density region at a corner of the bounding region and the fragment is in a zero density region, the fog calculation equals the constant density region value [S1, unofficial]. The constant density is related to the distance of the constant bounding region from the view ray (line-to-box distance) [S1, unofficial]. It equals the constant calculation because it passes through an increasing section and a decreasing section of equal size [S1, unofficial].

- **Case: Miss:** For misses, the method returns the distance of the ray from the box and a time $T$ along the ray where the ray is closest to the box or intersects it [S1, unofficial]. The fog value is derived from these parameters, scaling linearly with the distance relative to the feather distance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def analytical_aabb_fog_feathering(ray_origin, ray_dir, aabb_min, aabb_max, feather, constant_fog_value=1.0):
    """
    Computes fog amount for a ray and AABB with feathering.
    Returns fog_amount.
    """
    # 1. Compute line-to-box intersection
    t_entry, t_exit, hit = ray_box_intersect(ray_origin, ray_dir, aabb_min, aabb_max)
    
    if not hit:
        # Miss case: compute distance from ray to box and closest T
        dist, t_closest = ray_to_aabb_distance(ray_origin, ray_dir, aabb_min, aabb_max)
        if dist < feather:
            ratio = dist / feather
            fog_amount = ratio * 0.5 * constant_fog_value
        else:
            fog_amount = 0.0
        return fog_amount

    # Hit case
    t_entry = max(t_entry, 0.0)
    path_length = t_exit - t_entry
    if path_length <= 0.0:
        return 0.0

    # Classify case based on geometry relative to feather distance
    # Check distance to the inner constant region (shrunk by feather)
    inner_min = [aabb_min[i] + feather for i in range(3)]
    inner_max = [aabb_max[i] - feather for i in range(3)]
    dist_to_constant, _ = ray_to_aabb_distance(ray_origin, ray_dir, inner_min, inner_max)
    
    # Check if ray is parallel to constant fog region (passes only through feather zone)
    is_parallel = dist_to_constant < feather and dist_to_constant > 0.0
    
    # Check if ray passes through non-constant region at a corner
    # Ray direction has significant components in all axes and enters within feather zone
    is_corner = (dist_to_constant < feather) and (abs(ray_dir[0]) > 0.1 and abs(ray_dir[1]) > 0.1 and abs(ray_dir[2]) > 0.1)

    if is_parallel:
        # Parallel Pass: lowered density related to distance from constant fog
        ratio = dist_to_constant / feather
        lowered_density = ratio * constant_fog_value
        fog_amount = lowered_density * path_length
    elif is_corner:
        # Corner Intersection: equals constant density region value
        fog_amount = constant_fog_value
    else:
        # Full or Partial Entry
        # Calculate length of path in feathered region vs constant region
        length_in_feather = min(path_length, feather)
        length_in_constant = max(0.0, path_length - feather)
        
        # Full entry contribution: 1/2 of constant value for the feather part
        # Partial entry: ratio based on how much of feather zone is traversed
        ratio_feather = length_in_feather / feather
        fog_amount = (ratio_feather * 0.5 * constant_fog_value * length_in_feather) + (constant_fog_value * length_in_constant)
        
    return fog_amount

def ray_box_intersect(origin, dir, min_b, max_b):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if abs(dir[i]) < 1e-8:
            if origin[i] < min_b[i] or origin[i] > max_b[i]:
                return float('-inf'), float('-inf'), False
        else:
            t1 = (min_b[i] - origin[i]) / dir[i]
            t2 = (max_b[i] - origin[i]) / dir[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        if t_min > t_max:
            return float('-inf'), float('-inf'), False
    return t_min, t_max, True

def ray_to_aabb_distance(origin, dir, min_b, max_b):
    # Find closest point on AABB to ray origin
    closest = [max(min_b[i], min(origin[i], max_b[i])) for i in range(3)]
    # Vector from origin to closest point
    v = [closest[i] - origin[i] for i in range(3)]
    # Project v onto dir to find t
    t = max(0.0, sum(v[i] * dir[i] for i in range(3)))
    # Closest point on ray
    ray_pt = [origin[i] + t * dir[i] for i in range(3)]
    # Distance
    dist = sum((ray_pt[i] - closest[i])**2 for i in range(3)) ** 0.5
    return dist, t

def compute_distance_to_constant_region(ray_origin, ray_dir, aabb_min, aabb_max, feather):
    inner_min = [aabb_min[i] + feather for i in range(3)]
    inner_max = [aabb_max[i] - feather for i in range(3)]
    dist, _ = ray_to_aabb_distance(ray_origin, ray_dir, inner_min, inner_max)
    return dist

def is_corner_intersection(ray_origin, ray_dir, aabb_min, aabb_max, feather):
    # Ray passes through non-constant region at a corner
    dist_to_constant, _ = ray_to_aabb_distance(ray_origin, ray_dir, 
                                               [aabb_min[i]+feather for i in range(3)], 
                                               [aabb_max[i]-feather for i in range(3)])
    return dist_to_constant < feather and abs(ray_dir[0]) > 0.1 and abs(ray_dir[1]) > 0.1 and abs(ray_dir[2]) > 0.1
```

**Parameters:**
- `feather`: Represents how far the feathering should be applied inside the volume [S1, unofficial].

**Edge Cases and Pitfalls:**
- The method involves numerous corner cases (parallel passes, corner intersections, starting inside, etc.), making it complex and error-prone [S1, unofficial].
- Precision issues may arise when the ray is nearly parallel to the box faces or when the feather distance is very small relative to the box size [G].
- The source notes that due to the high number of corner cases, switching to a ray-marched implementation is recommended as a more attractive solution [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for the analytical calculation, assuming constant-time geometric primitives [G].
- **Memory Complexity:** $O(1)$, requiring only a few scalar variables for intermediate calculations [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Does not scale with resolution or sample count, as it is a single evaluation per ray [G].
- **Strengths:** Provides an exact analytical solution without sampling noise [G].
- **Limitations:** Extremely complex to implement correctly due to the many corner cases [S1, unofficial].
- **When to use:** When a noise-free, analytical fog solution is required and the implementation complexity can be managed [G].
- **When not to use:** When performance is critical and the overhead of case classification is prohibitive, or when the volume shape is complex and ray marching is already in use [S1, unofficial].

## Background
This method originates from a discussion on Computer Graphics Stack Exchange regarding numerically integratable fog volume feathering along a ray [S1, unofficial]. The author, pmw1234, sought an analytical approach to compute fog optical length with edge feathering on an AABB, similar to Inigo Quilez's height fog but for a box volume [S1, unofficial]. The method was proposed as a theoretical solution but was ultimately deemed too complex for practical implementation compared to ray marching [S1, unofficial].

## Sources
[S1] Numerically integratable fog volume feathering along a ray, https://computergraphics.stackexchange.com/questions/13445/numerically-integratable-fog-volume-feathering-along-a-ray, fetched 2026-10-27 (unofficial)
