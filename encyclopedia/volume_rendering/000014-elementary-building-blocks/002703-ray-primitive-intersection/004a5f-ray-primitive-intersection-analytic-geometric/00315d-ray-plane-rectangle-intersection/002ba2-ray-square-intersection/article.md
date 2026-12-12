# Ray-Square Intersection

Also called: Quad Plane Intersection, Square Ray Intersection, Square::rayIntersect, castRayAgainstQuads

## Overview
Ray-square intersection computes whether a ray intersects a finite square primitive defined by a corner point, two edge vectors, and a normal [S1, unofficial], or by transforming the ray to a canonical unit square centered at the origin in local space [S2, unofficial]. It solves the problem of determining precise hit locations on planar square surfaces for rendering flat geometry and light sources [S1, unofficial]. It differs from [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) by enforcing strict square boundary checks and optimizing for batched or canonical representations [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1. Ray: Origin $\mathbf{o}$, Direction $\mathbf{d}$ (normalized) [S2, unofficial].
2. Square Definition: One of the following:
    * Explicit Basis: Corner $\mathbf{c}$, Edge Vectors $\mathbf{v}_1, \mathbf{v}_2$, and Normal $\mathbf{n}$ [S1, unofficial].
    * Transform Basis: World-to-local transformation matrix $\mathbf{M}_{world \to local}$ and a canonical square in local space spanning $[-0.5, 0.5] \times [-0.5, 0.5]$ at $z=0$ [S2, unofficial].
3. Optional Batch: Array of transformation matrices for multiple squares [S2, unofficial].

**Outputs:**
* Boolean `hit`: True if intersection occurs within the square bounds [S1, unofficial].
* Float `t`: Distance along the ray to the intersection point [S1, unofficial].
* Vector2 `uv`: Local coordinates on the square (typically $[0,1]$ or $[-0.5, 0.5]$) [S2, unofficial].
* Vector3 `point`: World-space intersection point [S1, unofficial].

### Data Structures
* Ray: Struct with `origin` (vec3) and `direction` (vec3).
* Square (Explicit): Struct with `corner` (vec3), `v1` (vec3), `v2` (vec3), `normal` (vec3) [S1, unofficial].
* Square (Transform): Struct with `worldToLocal` (mat4x4) [S2, unofficial].
* Batch: Array of `worldToLocal` matrices, typically 16 uniform arrays [S2, unofficial].

### Steps
#### Method A: Explicit Basis (General Quad)
This method computes the intersection with the infinite plane defined by the square, then checks if the point lies within the square boundaries using barycentric-like coordinates [S1, unofficial].
1. Compute intersection point: $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t_{\text{Hit}}$ [S1, unofficial].
2. Compute planar vector: $\mathbf{p}_{\text{local}} = \mathbf{p} - \mathbf{c}$ [S1, unofficial].
3. Compute normalized cross product: $\mathbf{w} = (\mathbf{v}_1 \times \mathbf{v}_2) / \|\mathbf{v}_1 \times \mathbf{v}_2\|^2$ [S1, unofficial].
4. Compute coordinates: $\alpha = \mathbf{w} \cdot (\mathbf{p}_{\text{local}} \times \mathbf{v}_2)$, $\beta = \mathbf{w} \cdot (\mathbf{v}_1 \times \mathbf{p}_{\text{local}})$ [S1, unofficial].
5. Check bounds: return false if $\alpha \le 0.0$ or $\alpha \ge 1.0$ or $\beta \le 0.0$ or $\beta \ge 1.0$ [S1, unofficial].

#### Method B: Transform Matrix (Canonical Square)
This method transforms the ray into the local space of the square, where the square is a unit square centered at the origin in the $xy$-plane ($z=0$), spanning $[-0.5, 0.5]$ [S2, unofficial].
1. Initialize `leastT = 1000`, `bestHit = rayOrigin` [S2, unofficial].
2. Loop through planes $q$ from $0$ to `_Planes - 1$ [S2, unofficial].
3. Transform ray origin and direction to local space: $\mathbf{o}_{\text{local}} = \mathbf{M}_{q} \cdot [\mathbf{o}, 1]^T$, $\mathbf{d}_{\text{local}} = \text{normalize}(\mathbf{M}_{q} \cdot [\mathbf{d}, 0]^T)$ [S2, unofficial].
4. Calculate intersection distance with plane at $z=0$: $t = \mathbf{o}_{\text{local}}.z / -\mathbf{d}_{\text{local}}.z$ [S2, unofficial].
5. Calculate hit position: $\mathbf{p}_{\text{local}} = \mathbf{o}_{\text{local}} + \mathbf{d}_{\text{local}} \cdot t$ [S2, unofficial].
6. Check validity: $\mathbf{o}_{\text{local}}.z < 0$, $\mathbf{d}_{\text{local}}.z > 0$, $t < \text{leastT}$, and $\mathbf{p}_{\text{local}}.x, \mathbf{p}_{\text{local}}.y \in [-0.5, 0.5]$ [S2, unofficial].
7. If valid, update `leastT = t` and `bestHit = planeHit` [S2, unofficial].
8. If `leastT < 1000`, return hit; otherwise return environment sample [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_square_intersect_explicit(ray_o, ray_d, t_hit, corner, v1, v2):
    """Intersect ray with square defined by corner, v1, v2. Returns (hit, t, u, v, point)."""
    # 1. Compute intersection point [S1, unofficial]
    p = ray_o + ray_d * t_hit
    planar_hitpt_vector = p - corner
    
    # 2. Compute w and coordinates [S1, unofficial]
    cross_v1_v2 = cross(v1, v2)
    w = cross_v1_v2 / dot(cross_v1_v2, cross_v1_v2)
    alpha = dot(w, cross(planar_hitpt_vector, v2))
    beta = dot(w, cross(v1, planar_hitpt_vector))
    
    # 3. Check bounds [S1, unofficial]
    if not (alpha > 0.0 and alpha < 1.0 and beta > 0.0 and beta < 1.0):
        return False, None, None, None
    return True, t_hit, alpha, beta, p

def ray_square_intersect_batch(ray_o, ray_d, world_to_planes, planes_count):
    """Intersect ray against batch of canonical squares. Returns (hit, t, best_hit)."""
    least_t = 1000.0
    best_hit = ray_o
    
    # 2. Loop through planes [S2, unofficial]
    for q in range(planes_count):
        M = world_to_planes[q]
        
        # 3. Transform ray to local space [S2, unofficial]
        o_local = vec3(
            dot(M[0], vec4(ray_o, 1.0)),
            dot(M[1], vec4(ray_o, 1.0)),
            dot(M[2], vec4(ray_o, 1.0))
        )
        d_local = normalize(vec3(
            dot(M[0], vec4(ray_d, 0.0)),
            dot(M[1], vec4(ray_d, 0.0)),
            dot(M[2], vec4(ray_d, 0.0))
        ))
        
        # 4. Calculate t and hit position [S2, unofficial]
        t = o_local.z / -d_local.z
        plane_hit = o_local + d_local * t
        
        # 6. Check validity [S2, unofficial]
        if o_local.z < 0 and d_local.z > 0 and t < least_t:
            if -0.5 <= plane_hit.x <= 0.5 and -0.5 <= plane_hit.y <= 0.5:
                # 7. Update best hit [S2, unofficial]
                least_t = t
                best_hit = plane_hit
                
    # 8. Return result [S2, unofficial]
    if least_t < 1000:
        return True, least_t, best_hit
    return False, None, None
```

### Parameters
* `_Planes`: The number of planes to check [S2, unofficial].
* `leastT`: Minimum $t$ found so far, initialized to 1000 [S2, unofficial].

### Edge Cases and Pitfalls
1. Plane intersection assumes the plane is at $z=0$ in local space and the ray direction is normalized [S2, unofficial].
2. Code checks `localStart.z < 0` and `localDirec.z > 0` to ensure the ray is pointing towards the plane from the negative Z side [S2, unofficial].
3. Strict inequalities for $\alpha$ and $\beta$ exclude edges [S1, unofficial].
4. Degenerate squares (zero cross product) cause division by zero in $\mathbf{w}$ calculation [S1, unofficial].

## Operating characteristics
* **Time Complexity:** $O(1)$ per square, $O(N)$ for $N$ squares in a batch [S2, unofficial].
* **Memory Complexity:** $O(1)$ auxiliary space, or fixed $O(16)$ for uniform arrays of 16 planes [S2, unofficial].
* **Strengths:** Exact analytic solution, supports batched transform-based evaluation [S2, unofficial].
* **Limitations:** Requires normalized direction, assumes specific plane orientation ($z=0$, facing $+z$) [S2, unofficial].
* **When to Use:** Rendering flat geometry, light sources, or texture planes [S1, unofficial].
* **When Not to Use:** Non-planar or curved surfaces.

## Background
Ray-square intersection originates from volumetric path tracing implementations [S1, unofficial] and utility math libraries [S2, unofficial]. It is used for efficient ray-primitive intersection in rendering pipelines.

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S2] GitHub - zalo/MathUtilities: A collection of some of the neat math and physics tricks that I've collected over the last few y..., https://github.com/zalo/MathUtilities, fetched 2026-10-30 (unofficial)
