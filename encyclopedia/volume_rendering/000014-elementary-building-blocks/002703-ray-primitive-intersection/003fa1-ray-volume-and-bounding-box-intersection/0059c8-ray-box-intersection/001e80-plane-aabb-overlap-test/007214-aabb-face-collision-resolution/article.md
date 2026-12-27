# AABB Face Collision Resolution

Also called: Collision Resolution, ResolveCollisionAABB

## Overview
AABB Face Collision Resolution resolves axis-aligned bounding box collisions against a planar face by casting rays from box corners and adjusting velocity based on intersection points [S1, unofficial]. It tests a collision box's desired velocity against a face plane and returns a resolved velocity vector, zeroing out components that cause penetration [S1, unofficial].

## How it works
**Inputs:**
- `box`: An AABB defined by its minimum and maximum bounds [S1, unofficial].
- `desiredVelocity`: The intended velocity vector $\vec{v}$ for the box [S1, unofficial].
- `face`: A planar face defined by a normal vector $\vec{n}$ and a distance $d$ from the origin, or equivalently by vertices defining the plane [S1, unofficial].

**Outputs:**
- `resolvedVelocity`: The adjusted velocity vector $\vec{v}'$ such that the box does not penetrate the face during the time step [S1, unofficial].

**Data Structures:**
- **Ray**: Defined by an origin point $P$ and a direction vector $\vec{d}$ (consistent with `desiredVelocity`) [S1, unofficial].
- **Intersection Point**: A 3D coordinate $I$ where the ray intersects the plane [S1, unofficial].
- **Velocity Planes**: Implicit planes derived from the box's faces, used to determine orientation relative to the collision face [S1, unofficial].

**Steps:**
1. **Pre-check**: Calculate the dot product between the face normal $\vec{n}$ and the desired velocity $\vec{v}$:
   $$ \text{dot} = \vec{n} \cdot \vec{v} $$
   If $\text{dot} < 0$, the object is on the front side of the face; skip collision resolution and return `desiredVelocity` [S1, unofficial].
2. **Initialization**: Initialize `result` = `desiredVelocity` [S1, unofficial]. Get velocity planes and the face plane from `vertices[0]`, `vertices[1]`, `vertices[2]` [S1, unofficial].
3. **Ray Generation**: Define five ray origins on the bounding box: four corners ($P_1$–$P_4$) and one center point on the front face ($P_5$) [S1, unofficial]. Create rays from each origin along the `desiredVelocity` direction [S1, unofficial].
4. **Intersection Testing**: For each ray, compute the intersection with the face plane [S1, unofficial]. Verify the intersection point lies on the line segment between the ray origin and `origin + desiredVelocity` using a point-on-segment check [S1, unofficial]. If an intersection exists and lies on both the ray segment and the face segment, check the face normal [S1, unofficial].
5. **Velocity Resolution**: If $\vec{n}_y \neq 0$, set `result.y` = 0 and break the loop. If $\vec{n}_z \neq 0$, set `result.z` = 0 [S1, unofficial].
6. **Y-Component Fallback**: For the Y component, set `result.y` to the difference between the first intersection point's Y and the box's minimum Y, or 0 if no intersections exist [S1, unofficial].
7. **Return**: Return `result` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resolve_aabb_face_collision(box_min, box_max, desired_velocity, face_normal, face_distance):
    # Step 1: Pre-check
    dot = face_normal[0]*desired_velocity[0] + face_normal[1]*desired_velocity[1] + face_normal[2]*desired_velocity[2]
    if dot < 0:
        return desired_velocity

    result = list(desired_velocity)
    corners = [
        [box_min[0], box_min[1], box_min[2]],
        [box_max[0], box_min[1], box_min[2]],
        [box_min[0], box_max[1], box_min[2]],
        [box_max[0], box_max[1], box_min[2]]
    ]
    front_center = [(box_min[0]+box_max[0])/2, (box_min[1]+box_max[1])/2, (box_min[2]+box_max[2])/2]
    ray_origins = corners + [front_center]

    first_intersection_y = None
    for origin in ray_origins:
        denom = face_normal[0]*desired_velocity[0] + face_normal[1]*desired_velocity[1] + face_normal[2]*desired_velocity[2]
        if abs(denom) < 1e-9:
            continue
        t = (face_distance - (face_normal[0]*origin[0] + face_normal[1]*origin[1] + face_normal[2]*origin[2])) / denom
        if t < 0.0 or t > 1.0:
            continue
        intersection = [origin[0]+desired_velocity[0]*t, origin[1]+desired_velocity[1]*t, origin[2]+desired_velocity[2]*t]

        if abs(face_normal[1]) > 1e-9:
            result[1] = 0.0
            break
        if abs(face_normal[2]) > 1e-9:
            result[2] = 0.0
        if first_intersection_y is None:
            first_intersection_y = intersection[1]

    if first_intersection_y is not None:
        result[1] = first_intersection_y - box_min[1]
    else:
        result[1] = 0.0
    return result
```

**Parameters:**
- `epsilon`: A small value for floating-point comparisons (Not given in the sources.).

**Edge Cases and Pitfalls:**
- **Incorrect Intersection Values**: The intersection calculation may return values outside the valid segment. Always verify the intersection point lies on the line segment between the ray origin and `origin + desiredVelocity` using a point-on-segment check [S1, unofficial].
- **Partial Resolution**: The implementation only adjusts velocity along axes where the face normal is non-zero. It does not compute the exact velocity required to reach the intersection point, merely zeroing the component [S1, unofficial].
- **Early Exit**: Slopes and steps require checking all rays, but only the first collision breaks the loop [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$, as it involves a fixed number of rays (5) and simple arithmetic operations per ray [G].
- **Memory Complexity**: $O(1)$, requiring storage for a few vectors and points [G].
- **Strengths**: Simple to implement; fast execution; effective for single-face collision resolution in voxel or grid-based environments [G].
- **Limitations**: Does not handle multi-face collisions comprehensively; relies on ray casting which may miss grazing collisions if not sampled densely; velocity adjustment is coarse (zeroing components) rather than reflective or sliding [G].
- **When to Use**: Real-time voxel games or simulations where performance is critical and collisions are primarily against axis-aligned planes [G].
- **When Not to Use**: High-fidelity physics simulations requiring precise reflection vectors or multi-body collision resolution [G].

## Background
The method originates from the MonoGame Voxel Game Engine project by Terry Lyons [S1, unofficial]. It is part of a broader effort to implement efficient collision detection in voxel-based environments using XNA/MonoGame frameworks [S1, unofficial]. The approach leverages the simplicity of AABBs and planar faces to achieve real-time performance without complex spatial partitioning for individual collisions [S1, unofficial].

## Sources
[S1] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
