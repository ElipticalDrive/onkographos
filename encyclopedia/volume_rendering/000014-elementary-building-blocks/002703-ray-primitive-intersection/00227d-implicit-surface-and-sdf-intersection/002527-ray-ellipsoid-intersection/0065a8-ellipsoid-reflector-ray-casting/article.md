# Ellipsoid Reflector Ray Casting

Also called: castRayAgainstSystem

## Overview
Casts a ray through a system of ellipsoidal reflectors, performing up to 10 bounces to find the closest valid intersection within bounds for each bounce [S1, unofficial]. It extends [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md) by handling multiple reflectors and recursive reflection logic [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray origin $O$, ray direction $D$ (normalized), list of $N$ ellipsoidal reflectors. Each reflector $i$ has parameters for [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md) (rotation $R_i$, translation $t_i$, scale $S_i$), bounding box min $B_{min,i}$, and bounding box max $B_{max,i}$ [S1, unofficial].
- Output: Final ray origin and direction after up to 10 bounces, and the first hit point if any [S1, unofficial].

**Data Structures:**
- `Reflectors`: Array of size $N$. Each element contains ellipsoid parameters and bounding box limits [S1, unofficial].
- `hit`: Boolean flag, initialized to `false` [S1, unofficial].
- `leastT`: Float, initialized to $1000.0$ [S1, unofficial].
- `bestOrigin`: Vector3, initialized to $O$ [S1, unofficial].
- `bestDirection`: Vector3, initialized to $D$ [S1, unofficial].
- `hitThisBounce`: Boolean, initialized to `false` [S1, unofficial].
- `firstHit`: Vector3, stores the origin of the first valid reflection [S1, unofficial].

**Numbered Steps:**
1. Initialize `hit = false`, `leastT = 1000.0`, `bestOrigin = O`, `bestDirection = D`, `hitThisBounce = false`, `firstHit = O` [S1, unofficial].
2. Loop for `_bounce` from 0 to 9 (inclusive):
   a. Set `hitThisBounce = false` [S1, unofficial].
   b. For each reflector `i` from 0 to $N-1$:
      i. Call `intersectRayEllipsoid(O, D, reflector[i])` assuming outside origin (`IsInside = -1.0`). Get intersection point $P_{temp}$ and world normal $N_{world}$ [S1, unofficial].
      ii. Check if $P_{temp}$ is within the bounding box $[B_{min,i}, B_{max,i}]$ [S1, unofficial].
      iii. If $P_{temp}$ is not within bounds, call `intersectRayEllipsoid(O, D, reflector[i])` assuming inside origin (`IsInside = 1.0`). Get new $P_{temp}$ and $N_{world}$ [S1, unofficial].
      iv. Check if this new $P_{temp}$ is within bounds [S1, unofficial].
      v. Let $t$ be the distance to $P_{temp}$. If $t < leastT$ and $t > 0.0$ and $P_{temp}$ is within bounds:
         - Set `hitThisBounce = true` [S1, unofficial].
         - Update `leastT = t - 1e-7` [S1, unofficial].
         - Update `bestOrigin = O + D * (t - 1e-6)` [S1, unofficial].
         - Update `bestDirection = reflect(D, N_{world})` [S1, unofficial].
         - If `hit` is `false`, set `firstHit = bestOrigin` and `hit = true` [S1, unofficial].
   c. If `hitThisBounce` is `true`:
      - Update $O = bestOrigin$ and $D = bestDirection$ for the next bounce [S1, unofficial].
      - Set `hit = true` [S1, unofficial].
   d. Else, break the bounce loop [S1, unofficial].
3. Return `firstHit`, `bestOrigin`, `bestDirection` [S1, unofficial].

**Formulas:**
- Reflection: $D' = D - 2(D \cdot N)N$ [G]
- Offset Origin: $O' = O + D \cdot (t - \epsilon)$ where $\epsilon = 10^{-6}$ [S1, unofficial].

**Parameters:**
- Max bounces: 10 [S1, unofficial].
- Epsilon for offset: $10^{-6}$ [S1, unofficial].
- Epsilon for t comparison: $10^{-7}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Self-intersection: The small epsilon offset prevents the ray from immediately re-colliding with the same surface [S1, unofficial].
- Inside/Outside: The method attempts to handle both inside and outside intersections by checking bounds and re-intersecting if the first attempt fails the bounds check [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ellipsoid_reflector_ray_casting(ray_origin, ray_direction, reflectors):
    hit = False
    least_t = 1000.0
    best_origin = ray_origin
    best_direction = ray_direction
    first_hit = ray_origin
    
    for _bounce in range(10):
        hit_this_bounce = False
        current_origin = ray_origin
        current_direction = ray_direction
        
        for i in range(len(reflectors)):
            reflector = reflectors[i]
            
            # Try outside first
            temp_origin, world_normal, t = intersect_ray_ellipsoid(current_origin, current_direction, reflector, is_inside=-1.0)
            
            # Check bounds
            if not is_within_bounds(temp_origin, reflector.bounds_min, reflector.bounds_max):
                # Try inside
                temp_origin, world_normal, t = intersect_ray_ellipsoid(current_origin, current_direction, reflector, is_inside=1.0)
            
            if is_within_bounds(temp_origin, reflector.bounds_min, reflector.bounds_max):
                if t < least_t and t > 0.0:
                    hit_this_bounce = True
                    least_t = t - 1e-7
                    best_origin = current_origin + current_direction * (t - 1e-6)
                    best_direction = reflect(current_direction, world_normal)
                    
                    if not hit:
                        first_hit = best_origin
                        hit = True
        
        if hit_this_bounce:
            ray_origin = best_origin
            ray_direction = best_direction
        else:
            break
            
    return first_hit, best_origin, best_direction

def intersect_ray_ellipsoid(origin, direction, ellipsoid, is_inside):
    # Calls intersect_ray_ellipsoid from [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md)
    # Returns (point, normal, t)
    pass

def is_within_bounds(point, min_bound, max_bound):
    return all(min_bound[i] <= point[i] <= max_bound[i] for i in range(3))

def reflect(direction, normal):
    return direction - 2 * dot(direction, normal) * normal
```

## Subtopics

## Operating characteristics
- Time Complexity: $O(B \cdot N)$ where $B$ is max bounces (10) and $N$ is number of reflectors [G].
- Memory Complexity: $O(N)$ for storing reflector data [G].
- Strengths: Handles complex multi-reflector systems with bounded regions [G].
- Limitations: Limited to 10 bounces; performance degrades with many reflectors [G].

## Background
Originated from [S1, unofficial]. Used in graphics programming for simulating light paths in ellipsoidal reflector systems [S1, unofficial].

## Sources
[S1] GitHub - zalo/MathUtilities: A collection of some of the neat math and physics tricks that I've collected over the last few y..., https://github.com/zalo/MathUtilities, fetched 2026-10-30 (unofficial)
