# Haptic Collision Detection (Voxel-Only)

Also called: Voxel-Only Haptic Collision

## Overview
This method computes intersection points and force-feedback vectors between a haptic burr tool and a virtual object using only a voxel set, enabling realistic tactile interaction during virtual carving [S1, book]. It distinguishes itself from sibling methods by relying exclusively on volumetric data for collision resolution, unlike the alternative scheme that supplements voxel data with polygonal mesh information [S1, book]. Unlike [Entity Collision & Movement](11316-entity-collision-movement.md) which may use complex physics engines, or [Sphere-Voxel Collision Detection via Displacement Averaging](17929-sphere-voxel-collision-detection-via-displacement-averaging.md) which averages displacements, this method uses an "anchor-based" approach to determine force direction, ensuring stability in complex geometries like tight corners or pits [S1, book].

## How it works
**Inputs:**
- Burr tool position in world coordinates [S1, book].
- Burr radius ($R_{burr}$) [S1, book].
- Set of cached voxels ($V_{cache}$) representing the object's volume [S1, book].
- Anchor drag distance ($D_{drag}$), a fixed scalar defining the search radius for alternate anchor points [S1, book].
- Coordinate transformation functions for converting between world and local spaces [S1, book].

**Outputs:**
- Force feedback vector in world coordinates ($\vec{F}_{world}$) [S1, book].
- Link distance ($d_{link}$) between the burr center and the anchor point [S1, book].
- Updated anchor position for the next simulation frame [S1, book].

**Data Structures:**
- `Voxel`: A structure containing a position vector and an occupancy flag [G].
- `Anchor`: A 3D vector representing the contact point approximation [G].

**Algorithm Steps:**

1. **Coordinate Transformation:** Convert the burr's current position from world coordinates to the voxel model's local coordinate system [S1, book].
2. **Collision Search:** Iterate through the set of cached voxels ($V_{cache}$) [S1, book]. For each voxel, calculate the Euclidean distance from the voxel center to the burr center [S1, book]. If the distance is less than or equal to the burr radius, a collision is detected and the iteration halts immediately [S1, book]. If the iteration completes without finding any colliding voxel, no collision occurred [S1, book].
3. **Anchor Initialization (No Collision):** If no collision occurred, set the anchor point ($A$) to the burr's current local position [S1, book]. This anchor approximates the closest point to the burr head that does not intersect with any voxels [S1, book].
4. **Anchor Refinement (Collision Detected):** If a collision occurred, determine if an alternate anchor point exists within the `anchor drag` distance ($D_{drag}$) that is closer to the burr head than the current anchor ($A_{old}$) [S1, book]. Generate 26 new candidate anchor positions ($C_i$) by applying the `anchor drag` distance in every combination of x, y, and z directions relative to $A_{old}$ [S1, book]. Disqualify any candidate $C_i$ that collides with one or more voxel points [S1, book]. From the remaining valid candidates, select the one with the shortest Euclidean distance to the burr center as the new anchor point ($A_{new}$) [S1, book]. If no valid candidates exist, retain $A_{old}$ as the anchor [G].
5. **Force Vector Calculation:** Compute the force vector and link distance using the established anchor [S1, book].
   $$ \vec{F}_{local} = A - P_{burr}^{local} $$
   $$ d_{link} = \| \vec{F}_{local} \| $$
   where $A$ is the anchor center and $P_{burr}^{local}$ is the burr center in local coordinates [S1, book].
6. **Output Transformation:** Convert the force vector from local coordinates to world coordinates before sending it to the haptic device [S1, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def haptic_collision_detection(burr_pos_world, burr_radius, voxel_cache,
                               transform_world_to_local, transform_local_to_world,
                               anchor_drag_dist, current_anchor):
    # 1. Coordinate transformation
    burr_pos_local = transform_world_to_local(burr_pos_world)

    collision_found = False
    for voxel in voxel_cache:
        dist = math.sqrt((burr_pos_local[0] - voxel.center[0])**2 +
                         (burr_pos_local[1] - voxel.center[1])**2 +
                         (burr_pos_local[2] - voxel.center[2])**2)
        if dist <= burr_radius:
            collision_found = True
            break

    if not collision_found:
        # No collision: anchor is burr position
        new_anchor = burr_pos_local
    else:
        # Collision detected: refine anchor
        # Generate 26 candidates around old anchor
        candidates = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    candidate = (current_anchor[0] + dx * anchor_drag_dist,
                                 current_anchor[1] + dy * anchor_drag_dist,
                                 current_anchor[2] + dz * anchor_drag_dist)

                    # Check if candidate collides with any voxel
                    is_valid = True
                    for voxel in voxel_cache:
                        cand_dist = math.sqrt((candidate[0] - voxel.center[0])**2 +
                                              (candidate[1] - voxel.center[1])**2 +
                                              (candidate[2] - voxel.center[2])**2)
                        if cand_dist <= burr_radius:
                            is_valid = False
                            break

                    if is_valid:
                        candidates.append(candidate)

        # Select best candidate
        if candidates:
            best_candidate = min(candidates, key=lambda c: math.sqrt((burr_pos_local[0]-c[0])**2 +
                                                                      (burr_pos_local[1]-c[1])**2 +
                                                                      (burr_pos_local[2]-c[2])**2))
            new_anchor = best_candidate
        else:
            # No valid candidates found, retain old anchor
            new_anchor = current_anchor

    # 5. Calculate force vector and distance
    force_vector_local = (new_anchor[0] - burr_pos_local[0],
                          new_anchor[1] - burr_pos_local[1],
                          new_anchor[2] - burr_pos_local[2])
    link_dist = math.sqrt(force_vector_local[0]**2 +
                          force_vector_local[1]**2 +
                          force_vector_local[2]**2)

    # 6. Transform force to world space
    force_vector_world = transform_local_to_world(force_vector_local)

    return force_vector_world, link_dist, new_anchor
```

**Parameters:**
- `burr_radius`: Radius of the spherical burr head. Typical values are not given in the sources [S1, book].
- `anchor_drag_dist`: Fixed distance for searching alternate anchor points. Typical values are not given in the sources [S1, book].

**Edge Cases and Pitfalls:**
- **Precision:** Distance calculations must handle floating-point precision carefully, especially when $d \approx R_{burr}$ [G].
- **Boundaries:** If the burr is entirely inside a solid voxel region, the collision detection will trigger, but the anchor refinement might fail to find a valid candidate if the `anchor_drag_dist` is insufficient to reach the surface boundary [G].
- **Degenerate Input:** Empty voxel cache results in no collision and the anchor equals the burr position [G].

## Subtopics

### Anchor-Based Force Direction
A method for determining the direction of the haptic force vector using an 'anchor' point, preferred over nearest-voxel or voxel-summation methods to ensure stability in complex geometries [S1, book]. Nearest-voxel and voxel-summation methods perform erratically when the burr-head is in a tight corner or inside a pit [S1, book]. The anchor-based method performs as expected in these situations as well as on normal surface curvatures [S1, book].

## Operating characteristics
- **Time and memory complexity:** Not given in the sources [G].
- **Measured performance:** Not given in the sources [G].
- **Scaling:** Not given in the sources [G].
- **Strengths:** Provides stable force feedback in complex geometries (corners, pits) where other methods fail [S1, book]. Directly maps tool interaction to volumetric data [S1, book].
- **Limitations:** Does not use polygonal mesh information, potentially missing fine surface details not captured by the voxel resolution [S1, book]. Computationally intensive due to nested candidate validation against the voxel set [G].
- **When to use:** When using a voxel-only representation and stable force feedback in complex geometries is required [S1, book].
- **When not to use:** When high-frequency surface details from a mesh are needed, or when computational resources are extremely limited [G].

## Background
This method was introduced in the context of a Haptic-Based 3D Carving Simulator [S1, book]. It builds on William et al.’s graphical carving simulator [S1, book]. The system uses a pen-based haptic tool as a 3D mouse to "feel" the surface of the model and remove volume segments [S1, book]. The collision detection scheme is one of two presented, the other using supplemental polygonal mesh information [S1, book].

## Sources
[S1] Haptic-Based 3D Carving Simulator, https://doi.org/10.5772/8682, fetched 2026-10-26 (book)
