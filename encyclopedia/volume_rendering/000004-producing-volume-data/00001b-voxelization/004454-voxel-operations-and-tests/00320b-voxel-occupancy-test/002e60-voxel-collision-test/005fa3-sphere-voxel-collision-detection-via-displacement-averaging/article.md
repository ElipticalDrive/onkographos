# Sphere-Voxel Collision Detection via Displacement Averaging

Also called: sphereIntersect

## Overview
A collision detection method for a sphere moving through a voxel grid that calculates a displacement vector representing the push-out needed to resolve penetration by averaging displacements from all intersected voxel faces [S1, unofficial]. It differs from simple boolean occupancy tests by providing a continuous resolution vector, allowing the sphere to be pushed out of the voxel structure rather than merely detecting overlap [S1, unofficial].

## How it works
**Inputs:**
- `sphere`: A sphere defined by a center point (`Vector3`) and a radius (`float`) [S1, unofficial].
- `voxelmapCollider`: An object providing access to voxel data, specifically `getVoxel(voxel)` which returns a status where `EMPTY` indicates empty space [S1, unofficial].

**Outputs:**
- `null` if no collision is detected [S1, unofficial].
- An object `{ normal: Vector3, depth: float }` where `normal` is the unit vector of the average displacement and `depth` is the magnitude of that average displacement [S1, unofficial].

**Data Structures:**
- `displacements`: An array of `Vector3` objects storing individual face push-out vectors [S1, unofficial].
- `voxel`: Integer coordinates `(x, y, z)` representing the current voxel being inspected [S1, unofficial].
- `sphereCenterProjection2dX/Y/Z`: Objects with `x` and `y` fields representing 2D projections of the sphere center onto specific voxel faces [S1, unofficial].

**Algorithm Steps:**

1. Initialize an empty list `displacements` [S1, unofficial].
2. Define a helper function `addDisplacementIfNeeded(sphereCenterProjection)`:
   a. Calculate `projectionToCenter = sphere.center - sphereCenterProjection` [S1, unofficial].
   b. Calculate `distanceFromCenter = projectionToCenter.length()` [S1, unofficial].
   c. If `distanceFromCenter < sphere.radius`:
      i. Calculate `pushVector = projectionToCenter.normalize() * (sphere.radius - distanceFromCenter)` [S1, unofficial].
      ii. Push `pushVector` to `displacements` [S1, unofficial].
3. Calculate the bounding voxel coordinates containing the sphere:
   a. `voxelFrom = floor(sphere.center - sphere.radius)` [S1, unofficial].
   b. `voxelTo = floor(sphere.center + sphere.radius)` [S1, unofficial].
4. Iterate through all voxels in the bounding box:
   a. For `voxel.z` from `voxelFrom.z` to `voxelTo.z`:
   b.   For `voxel.y` from `voxelFrom.y` to `voxelTo.y`:
   c.     For `voxel.x` from `voxelFrom.x` to `voxelTo.x`:
      i. Calculate local sphere center relative to voxel: `localSphereCenter = sphere.center - voxel` [S1, unofficial].
      ii. Calculate 2D projections of the local sphere center onto the voxel faces:
          - `sphereCenterLocalProjection2dX` (using z, y components) [S1, unofficial].
          - `sphereCenterLocalProjection2dY` (using x, z components) [S1, unofficial].
          - `sphereCenterLocalProjection2dZ` (using x, y components) [S1, unofficial].
      iii. Calculate global 2D projection coordinates for each face by adding voxel indices:
          - `sphereCenterProjection2dX = { x: sphereCenterLocalProjection2dX.x + voxel.z, y: sphereCenterLocalProjection2dX.y + voxel.y }` [S1, unofficial].
          - `sphereCenterProjection2dY = { x: sphereCenterLocalProjection2dY.x + voxel.x, y: sphereCenterLocalProjection2dY.y + voxel.z }` [S1, unofficial].
          - `sphereCenterProjection2dZ = { x: sphereCenterLocalProjection2dZ.x + voxel.x, y: sphereCenterLocalProjection2dZ.y + voxel.y }` [S1, unofficial].
      iv. Check if current voxel is full: `voxelIsFull = (voxelmapCollider.getVoxel(voxel) != EMPTY)` [S1, unofficial].
      v. Check neighbors for fullness:
          - `voxelBelowIsFull`: status of `(voxel.x, voxel.y - 1, voxel.z)` [S1, unofficial].
          - `voxelAboveIsFull`: status of `(voxel.x, voxel.y + 1, voxel.z)` [S1, unofficial].
          - `voxelLeftIsFull`: status of `(voxel.x - 1, voxel.y, voxel.z)` [S1, unofficial].
          - `voxelRightIsFull`: status of `(voxel.x + 1, voxel.y, voxel.z)` [S1, unofficial].
          - `voxelBackIsFull`: status of `(voxel.x, voxel.y, voxel.z - 1)` [S1, unofficial].
          - `voxelFrontIsFull`: status of `(voxel.x, voxel.y, voxel.z + 1)` [S1, unofficial].
      vi. If `voxelIsFull != voxelBelowIsFull`, call `addDisplacementIfNeeded({ x: sphereCenterProjection2dY.x, y: voxel.y, z: sphereCenterProjection2dY.y })` [S1, unofficial].
      vii. If `voxelIsFull != voxelAboveIsFull`, call `addDisplacementIfNeeded({ x: sphereCenterProjection2dY.x, y: voxel.y + 1, z: sphereCenterProjection2dY.y })` [S1, unofficial].
      viii. If `voxelIsFull != voxelLeftIsFull`, call `addDisplacementIfNeeded({ x: voxel.x, y: sphereCenterProjection2dX.y, z: sphereCenterProjection2dX.x })` [S1, unofficial].
      ix. If `voxelIsFull != voxelRightIsFull`, call `addDisplacementIfNeeded({ x: voxel.x + 1, y: sphereCenterProjection2dX.y, z: sphereCenterProjection2dX.x })` [S1, unofficial].
      x. If `voxelIsFull != voxelBackIsFull`, call `addDisplacementIfNeeded({ x: sphereCenterProjection2dZ.x, y: sphereCenterProjection2dZ.y, z: voxel.z })` [S1, unofficial].
      xi. If `voxelIsFull != voxelFrontIsFull`, call `addDisplacementIfNeeded({ x: sphereCenterProjection2dZ.x, y: sphereCenterProjection2dZ.y, z: voxel.z + 1 })` [S1, unofficial].
5. After loops, if `displacements.length > 0`:
   a. Sum all displacements into `totalDisplacement` [S1, unofficial].
   b. Calculate `averageDisplacement = totalDisplacement / displacements.length` [S1, unofficial].
   c. Calculate `totalDepth = averageDisplacement.length()` [S1, unofficial].
   d. Return `{ normal: averageDisplacement.normalize(), depth: totalDepth }` [S1, unofficial].
6. If `displacements.length` is 0, return `null` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def length(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self):
        l = self.length()
        if l == 0: return Vec3(0, 0, 0)
        return Vec3(self.x / l, self.y / l, self.z / l)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

def sphere_voxel_collision(sphere, voxelmap_collider):
    """
    sphere: dict with 'center' (Vec3) and 'radius' (float)
    voxelmap_collider: object with get_voxel(voxel: Vec3) -> status (EMPTY or FULL)
    Returns: dict with 'normal' (Vec3) and 'depth' (float), or None
    """
    displacements = []

    def add_displacement_if_needed(sphere_center_projection):
        projection_to_center = sphere['center'] - sphere_center_projection
        distance_from_center = projection_to_center.length()
        if distance_from_center < sphere['radius']:
            push_vector = projection_to_center.normalize() * (sphere['radius'] - distance_from_center)
            displacements.append(push_vector)

    voxel_from = Vec3(math.floor(sphere['center'].x - sphere['radius']),
                      math.floor(sphere['center'].y - sphere['radius']),
                      math.floor(sphere['center'].z - sphere['radius']))
    voxel_to = Vec3(math.floor(sphere['center'].x + sphere['radius']),
                    math.floor(sphere['center'].y + sphere['radius']),
                    math.floor(sphere['center'].z + sphere['radius']))

    for z in range(voxel_from.z, voxel_to.z + 1):
        for y in range(voxel_from.y, voxel_to.y + 1):
            for x in range(voxel_from.x, voxel_to.x + 1):
                voxel = Vec3(x, y, z)
                local_sphere_center = sphere['center'] - voxel

                # 2D projections of local sphere center onto voxel faces
                proj_x = {'x': local_sphere_center.z, 'y': local_sphere_center.y}
                proj_y = {'x': local_sphere_center.x, 'y': local_sphere_center.z}
                proj_z = {'x': local_sphere_center.x, 'y': local_sphere_center.y}

                # Global 2D projection coordinates for each face
                sphere_center_proj_2d_x = {'x': proj_x['x'] + z, 'y': proj_x['y'] + y}
                sphere_center_proj_2d_y = {'x': proj_y['x'] + x, 'y': proj_y['y'] + z}
                sphere_center_proj_2d_z = {'x': proj_z['x'] + x, 'y': proj_z['y'] + y}

                voxel_is_full = voxelmap_collider.get_voxel(voxel) != 'EMPTY'
                voxel_below_is_full = voxelmap_collider.get_voxel(Vec3(x, y - 1, z)) != 'EMPTY'
                voxel_above_is_full = voxelmap_collider.get_voxel(Vec3(x, y + 1, z)) != 'EMPTY'
                voxel_left_is_full = voxelmap_collider.get_voxel(Vec3(x - 1, y, z)) != 'EMPTY'
                voxel_right_is_full = voxelmap_collider.get_voxel(Vec3(x + 1, y, z)) != 'EMPTY'
                voxel_back_is_full = voxelmap_collider.get_voxel(Vec3(x, y, z - 1)) != 'EMPTY'
                voxel_front_is_full = voxelmap_collider.get_voxel(Vec3(x, y, z + 1)) != 'EMPTY'

                if voxel_is_full != voxel_below_is_full:
                    add_displacement_if_needed(Vec3(sphere_center_proj_2d_y['x'], y, sphere_center_proj_2d_y['y']))
                if voxel_is_full != voxel_above_is_full:
                    add_displacement_if_needed(Vec3(sphere_center_proj_2d_y['x'], y + 1, sphere_center_proj_2d_y['y']))
                if voxel_is_full != voxel_left_is_full:
                    add_displacement_if_needed(Vec3(x, sphere_center_proj_2d_x['y'], sphere_center_proj_2d_x['x']))
                if voxel_is_full != voxel_right_is_full:
                    add_displacement_if_needed(Vec3(x + 1, sphere_center_proj_2d_x['y'], sphere_center_proj_2d_x['x']))
                if voxel_is_full != voxel_back_is_full:
                    add_displacement_if_needed(Vec3(sphere_center_proj_2d_z['x'], sphere_center_proj_2d_z['y'], z))
                if voxel_is_full != voxel_front_is_full:
                    add_displacement_if_needed(Vec3(sphere_center_proj_2d_z['x'], sphere_center_proj_2d_z['y'], z + 1))

    if len(displacements) > 0:
        total_displacement = displacements[0]
        for d in displacements[1:]:
            total_displacement = total_displacement + d
        average_displacement = Vec3(total_displacement.x / len(displacements),
                                    total_displacement.y / len(displacements),
                                    total_displacement.z / len(displacements))
        total_depth = average_displacement.length()
        return {'normal': average_displacement.normalize(), 'depth': total_depth}
    return None
```

**Parameters:**
- `sphere.radius`: The radius of the sphere. Typical values depend on the scene scale.
- `voxelmapCollider.chunkSize`: Dimensions of the voxel chunks. Not given in the sources.
- `voxelmapCollider.voxelsChunkOrdering`: String defining the memory layout of voxels within a chunk. Not given in the sources.

**Edge Cases and Pitfalls:**
- If `displacements` is empty, the function returns `null`, indicating no collision [S1, unofficial].
- Precision issues may arise if `distanceFromCenter` is very close to `sphere.radius` [G].
- The algorithm assumes `floor` is applied to the bounding box calculation [G].
- The algorithm assumes `normalize` handles zero-length vectors gracefully or that they do not occur [G].

## Operating characteristics
- **Time Complexity:** Proportional to the number of voxels in the sphere's bounding box, which is $O(r^3)$ where $r$ is the sphere radius in voxel units [G].
- **Memory Complexity:** Proportional to the number of intersected faces, which is $O(r^2)$ [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Performance scales with the cube of the sphere radius [G].
- **Strengths:** Provides a continuous displacement vector for collision resolution, allowing for smooth movement and penetration recovery [S1, unofficial].
- **Limitations:** Requires checking multiple neighbors for each voxel in the bounding box, which can be computationally expensive for large spheres or dense voxel grids [G].
- **When to use:** When penetration resolution via averaged face displacements is required [S1, unofficial].
- **When not to use:** When only boolean collision detection is required, or when performance is critical and the sphere is very large [G].

## Background
The method is described in an unofficial repository containing technical notes and code snippets describing a voxel collider implementation, including collision detection logic and chunk management [S1, unofficial]. It is used for collision detection in voxel-based games or simulations [S1, unofficial].

## Sources
[S1] aresrpg/aresrpg-engine, https://github.com/aresrpg/aresrpg-engine, fetched 2026-10-27 (unofficial)
