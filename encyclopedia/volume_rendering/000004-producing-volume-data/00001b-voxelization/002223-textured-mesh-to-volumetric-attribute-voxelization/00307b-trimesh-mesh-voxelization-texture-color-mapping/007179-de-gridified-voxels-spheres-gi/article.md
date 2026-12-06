# De-Gridified Voxels / Spheres GI

Also called: De-Gridified Voxels, Voxel-based GI using Spheres

## Overview
A Global Illumination method that represents triangle meshes as collections of free-floating spheres rather than grid-bound voxels, allowing rotation and translation without re-voxelization [S1, unofficial]. Unlike grid-bound voxels, spheres allow mesh rotation and translation without re-voxelization because spheres are part of the mesh, not splatted into a grid [S1, unofficial]. Unlike SDFGI, this method avoids cascade leakage issues at higher distances and does not require expensive re-voxelization for dynamic objects upon movement [S1, unofficial].

## How it works
**Inputs:** Triangle mesh geometry (static or skeletal animated), mesh vertex texture colors (from parent method), normal buffer data [G].
**Outputs:** Sphere representation of the mesh, Global Illumination contribution per pixel [S1, unofficial].

**Data Structures:**
*   **Sphere:** A structure containing a 3D position vector ($P$) and a scalar radius ($R$) [S1, unofficial].
*   **Mesh Sphere Set:** A collection of Spheres belonging to a single mesh [S1, unofficial].
*   **Triangle Association:** Each sphere stores a list of triangle indices that lie within its volume [S1, unofficial].

**Steps:**

1.  **Initial Voxelization:** On import, run a standard voxelization pass on the mesh to generate a set of voxels [S1, unofficial].
2.  **Sphere Conversion:** Convert each voxel into a sphere [S1, unofficial]. The sphere's position is the center of the voxel, and its radius is half the voxel width (or a shared radius for the mesh) [S1, unofficial].
3.  **Triangle Assignment:** For each sphere, identify all triangles from the original mesh that are inside the sphere's volume [S1, unofficial].
4.  **Optimization (Cell Removal):** During voxelization, if a cell contains triangles that are only "barely" inside it, remove the cell [S1, unofficial]. A cell is considered barely inside if the maximum distance between any two triangles in the cell is small, and the distance from the cell center to the closest triangle is large [S1, unofficial].
5.  **Dynamic Object Handling:**
    *   Treat each bone of a dynamic mesh as a separate static mesh for voxelization purposes [S1, unofficial].
    *   Re-voxelize dynamic objects at runtime only if their bones are scaled or translated [S1, unofficial]. Rotations do not require re-voxelization [S1, unofficial].
    *   For bone translation updates, re-voxelize only the translated bone and bones directly attached to it [S1, unofficial].
6.  **Sphere Render Pass:** Perform a render pass to determine which spheres are visible and affect which pixels [S1, unofficial].
7.  **Ray Shooting:** For each visible sphere, shoot rays in the direction of the average normals of the pixels it covers [S1, unofficial]. The normals are retrieved from the Normal Buffer [S1, unofficial].
8.  **Broad Phase Culling:** Check Axis-Aligned Bounding Boxes (AABBs) for ray intersection with other objects in the scene [S1, unofficial].
9.  **Narrow Phase Intersection:** Perform Ray-Sphere intersections between the shot rays and the spheres of the intersected objects [S1, unofficial].
10. **Bouncing:** Bounce rays a given number of times ($N_{bounce}$) before casting at a light source [S1, unofficial].
11. **Caching:** Cache ray results (both caster/bouncer data and hit data) for bodies and lights that did not move between frames [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_mesh_to_spheres(mesh_triangles, voxel_size):
    """Steps 1-4: Voxelization, Sphere Conversion, Triangle Assignment, Optimization."""
    spheres = []
    # Step 1: Run voxelization pass on the mesh (algorithm not specified in sources) [G]
    voxels = [] # Populated by voxelization pass

    for voxel in voxels:
        # Step 4: Optimization (Cell Removal)
        cell_triangles = [t for t in mesh_triangles if is_triangle_in_voxel(t, voxel.center, voxel_size)]
        if not cell_triangles:
            continue
        # Check max distance between every triangle pair
        max_tri_dist = 0.0
        for i in range(len(cell_triangles)):
            for j in range(i + 1, len(cell_triangles)):
                d = math.dist(cell_triangles[i].center, cell_triangles[j].center)
                if d > max_tri_dist:
                    max_tri_dist = d
        min_center_dist = min(math.dist(voxel.center, t.center) for t in cell_triangles)
        # Thresholds are implementation-specific [G]
        if max_tri_dist < 0.1 * voxel_size and min_center_dist > 0.5 * voxel_size:
            continue

        # Step 2 & 3: Convert voxel to sphere, assign triangles inside volume
        sphere = {"position": voxel.center, "radius": voxel_size * 0.5, "triangles": []}
        for tri in cell_triangles:
            if is_triangle_inside_sphere(tri, sphere):
                sphere["triangles"].append(tri)
        spheres.append(sphere)
    return spheres

def is_triangle_inside_sphere(tri, sphere):
    """Check if all triangle vertices lie within the sphere volume."""
    return all(math.dist(v, sphere["position"]) <= sphere["radius"] for v in tri.vertices)

def is_triangle_in_voxel(tri, center, size):
    """Check if triangle center is within voxel bounds."""
    half = size / 2.0
    return all(abs(tri.center[i] - center[i]) <= half for i in range(3))

def compute_gi(spheres, scene_objects, normal_buffer, max_bounces):
    """Steps 6-11: Sphere Render Pass, Ray Shooting, Culling, Intersection, Bouncing, Caching."""
    # Step 6: Sphere Render Pass to determine visible spheres and affected pixels (algorithm not specified in sources) [G]
    visible_spheres = [] # Populated by render pass
    ray_cache = {}

    for sphere in visible_spheres:
        # Step 7: Shoot rays in direction of average normals of covered pixels
        avg_normal = compute_average_normal(sphere, normal_buffer)
        ray_origin = sphere["position"]
        ray_direction = avg_normal
        current_bounces = 0

        # Step 8: Check AABBs for ray intersection with other objects (broad-phase not specified in sources) [G]
        intersected_objects = [] # Populated by AABB check

        for obj in intersected_objects:
            # Step 9: Ray-Sphere intersections
            for obj_sphere in obj["spheres"]:
                hit = ray_sphere_intersection(ray_origin, ray_direction, obj_sphere)
                if hit:
                    # Step 10: Bounce rays a given number of times before casting at a light
                    if current_bounces < max_bounces:
                        new_direction = reflect(ray_direction, hit["normal"])
                        ray_origin = hit["point"]
                        ray_direction = new_direction
                        current_bounces += 1
                        # Continue tracing from new origin/direction (simplified iterative bounce) [G]
                    # Step 11: Cache ray results for bodies/lights that did not move
                    if not obj["moved_last_frame"]:
                        ray_cache[obj["id"]] = {"origin": ray_origin, "direction": ray_direction, "hit": hit}
    return ray_cache

def ray_sphere_intersection(origin, direction, sphere):
    """Standard Ray-Sphere intersection. Returns hit data or None."""
    oc = [origin[i] - sphere["position"][i] for i in range(3)]
    a = sum(d * d for d in direction)
    b = 2.0 * sum(oc[i] * direction[i] for i in range(3))
    c = sum(oc[i] * oc[i] for i in range(3)) - sphere["radius"] ** 2
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    t = t1 if t1 > 0 else t2
    if t < 0:
        return None
    hit_point = [origin[i] + direction[i] * t for i in range(3)]
    hit_normal = normalize([hit_point[i] - sphere["position"][i] for i in range(3)])
    return {"point": hit_point, "normal": hit_normal, "distance": t}

def normalize(v):
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v] if length > 0 else [0, 0, 0]

def reflect(direction, normal):
    dot = sum(direction[i] * normal[i] for i in range(3))
    return [direction[i] - 2 * dot * normal[i] for i in range(3)]

def compute_average_normal(sphere, normal_buffer):
    """Compute average normal from sphere's triangles or buffer."""
    # Standard implementation [G]
    if sphere["triangles"]:
        return normalize(sum(t.normal for t in sphere["triangles"]))
    return [0, 0, 1]
```

**Parameters:**
*   **Radius:** A shared radius value for all spheres belonging to the same mesh [S1, unofficial].
*   **Max Bounces:** The number of times rays should bounce before casting at a light [S1, unofficial].
*   **Implementation Platform:** GPU compute is preferred, but CPU is viable for millions of rays [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dynamic Updates:** Rotations do not require re-voxelization, but scaling or translation does [S1, unofficial]. Translation requires re-voxelization of the translated bone and directly attached bones [S1, unofficial].
*   **Optimization Condition:** Cells with triangles that are barely inside must be removed to improve quality and performance, defined by small max distance between triangles and large distance from center to closest triangle [S1, unofficial].

## Operating characteristics
*   **Measured Performance:** 100k Ray-Sphere intersections completed in about one frame on a single thread on an i3-10105f at 3.7 GHz using Godot 3.4 GDScript [S1, unofficial].
*   **Strengths:** Allows mesh rotation and translation without re-voxelization [S1, unofficial]. Avoids cascade leakage issues associated with SDFGI [S1, unofficial]. Dynamic objects can contribute to GI without expensive re-voxelization [S1, unofficial].
*   **Limitations:** Requires initial voxelization on import [S1, unofficial]. Dynamic objects still require re-voxelization if scaled or translated [S1, unofficial].
*   **Time Complexity:** Dominated by the number of ray-sphere intersections and visible spheres [G].
*   **Memory Complexity:** Proportional to the number of spheres generated from the mesh [G].

## Background
*   **Origin:** Proposed by mrjustaguy in a Godot Engine proposal [S1, unofficial].
*   **History:** The proposal was created to address limitations in existing GI methods (VoxelGI, SDFGI, BakedGI) within the Godot engine [S1, unofficial]. It was inspired by SDFGI but aims to overcome its drawbacks regarding dynamic objects and cascade leakage [S1, unofficial].
*   **Usage:** Primarily discussed in the context of the Godot Engine's rendering pipeline [S1, unofficial].

## Sources
[S1] Implement GI Based on De-Gridified Voxels / Spheres, https://github.com/godotengine/godot-proposals/issues/3677, fetched 2026-10-26 (unofficial)
