# AABB Collision Detection

Also called: Axis-Aligned Bounding Box Collision, Axis-Aligned Bounding Box collision with axis-separated movement, Axis-Aligned Collision Sliding, Axis-Separated AABB Collision, Sliding Collision

## Overview
AABB Collision Detection is a movement resolution method that checks a player or camera's next position on each axis independently to allow sliding along walls, preventing the entity from getting stuck [S1, S2, S3, unofficial]. It serves as the fundamental collision detection primitive for voxel engines, distinct from ray-based traversal methods by checking discrete cell occupancy rather than continuous ray intersection [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current position ($P_{current}$), desired movement vector ($\Delta$), voxel world map ($W$), and AABB dimensions ($D_x, D_y, D_z$) [S2, S3, unofficial].
*   **Output:** Updated position ($P_{final}$) and boolean collision flag [G].

**Data Structures:**
*   **Voxel Map:** A 2D or 3D array where $W[x, y, z]$ stores block IDs [S3, unofficial]. Solid blocks are defined as $BlockID > 0$ [S3, unofficial].
*   **AABB:** Defined by center position and half-dimensions ($D_{half}$) [S2, unofficial]. The camera/player position is assumed to be at the center of its AABB [S2, unofficial].

**Steps:**
1.  **Calculate Delta:** Compute the difference between the target position and the current position: $\Delta = P_{target} - P_{current}$ [S2, unofficial].
2.  **Iterate Axes:** Process movement along each axis independently in the order X, Z, then Y [S3, unofficial].
    *   For each axis $a \in \{X, Y, Z\}$:
        a.  **Propose Movement:** Calculate the tentative position for this axis only: $P_{tentative}[a] = P_{current}[a] + \Delta[a]$ [S2, unofficial]. Keep other axes at $P_{current}$ [S2, unofficial].
        b.  **Define Check Volume:** Determine the voxel grid bounds covered by the AABB at $P_{tentative}$ [S2, unofficial].
            *   $min_v = \lfloor P_{tentative} - D_{half} \rfloor$
            *   $max_v = \lceil P_{tentative} + D_{half} \rceil$
            *   Where $D_{half}$ is the half-dimension of the AABB [S2, unofficial].
        c.  **Sample Voxels:** Iterate through all integer grid coordinates $(x, y, z)$ within $[min_v, max_v]$ [S2, unofficial]. Check if any voxel $W[x, y, z]$ is solid ($BlockID > 0$) [S3, unofficial]. Alternatively, sample specific points (e.g., Feet, Waist, Head) around the player model [S3, unofficial].
        d.  **Resolve:** If **no** collision is detected, update $P_{current}[a] = P_{tentative}[a]$ [S1, S2, unofficial]. If **collision** is detected, cancel movement for this axis ($P_{current}[a]$ remains unchanged) [S2, S3, unofficial].
3.  **Finalize:** After processing all axes, the accumulated position allows sliding along walls [S1, S3, unofficial].

**Parameters:**
*   **Camera AABB Dimensions:** Commonly $(0.8, 1.8, 0.8)$ [S2, unofficial].
*   **Player Dimensions:** Width $\approx 0.3$ units, Height $\approx 1.7$ units [S3, unofficial].
*   **Gravity:** $18.0$ units/s² [S3, unofficial].
*   **Jump Force:** $8.0$ units/s [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Stuck Bug:** Checking collision against the *current* cell causes permanent sticking if the player starts inside a wall [S1, unofficial]. The solution is to check the *next* cell (the target position) [S1, unofficial].
*   **Corner Overlap:** Simple axis checks may fail if the box corners overlap with walls during sliding [S4, unofficial]. A "BoxClear Corner Check" tests all four corners of the box on both axis moves to prevent this [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def aabb_collision_step(position, delta, voxel_world, aabb_half_dims):
    """
    position: list[float] (current center of AABB)
    delta: list[float] (desired movement vector)
    voxel_world: callable or list (returns block ID at integer coordinates)
    aabb_half_dims: list[float] (half-width, half-height, half-depth)
    """
    current_pos = position.copy()
    
    # Process axes in order: X, Z, Y (Y usually last for gravity/ground check)
    axes = [0, 2, 1]  # X, Z, Y indices
    
    for axis in axes:
        # 1. Propose movement for this axis only
        tentative_pos = current_pos.copy()
        tentative_pos[axis] += delta[axis]
        
        # 2. Calculate voxel bounds covered by AABB at tentative_pos
        min_v = [math.floor(tentative_pos[i] - aabb_half_dims[i]) for i in range(3)]
        max_v = [math.ceil(tentative_pos[i] + aabb_half_dims[i]) for i in range(3)]
        
        # 3. Check for collisions in the volume
        collision = False
        for x in range(min_v[0], max_v[0] + 1):
            for y in range(min_v[1], max_v[1] + 1):
                for z in range(min_v[2], max_v[2] + 1):
                    # Check if voxel is solid
                    if voxel_world[x, y, z] > 0:
                        collision = True
                        break
                if collision:
                    break
            if collision:
                break
        
        # 4. Resolve
        if not collision:
            current_pos[axis] = tentative_pos[axis]
            
    return current_pos
```

## Subtopics

### [AABB Voxel Intersection](6734-aabb-voxel-intersection.md)
AABB Voxel Intersection determines whether an Axis-Aligned Bounding Box (AABB) overlaps with any solid voxel in a voxel world by iterating through all integer grid coordinates covered by the box. It serves as the fundamental collision detection primitive for voxel engines, distinct from ray-based traversal methods by checking discrete cell occupancy rather than continuous ray intersection.

### BoxClear Corner Check
A collision check that tests all four corners of the player box on both axis moves to prevent overlap [S4, unofficial]. It asserts that no corner ever enters a solid cell and that pulling away from the wall works from the pressed position [S4, unofficial].

### AABB Collision with Step-Up & Per-Axis Snap-to-Contact
Player movement uses AABB swept against the voxel grid [S5, unofficial]. Collision resolution applies per-axis snap-to-contact with auto step-up over 1-voxel lips [S5, unofficial]. Ground friction is applied [S5, unofficial]. Jump uses fixed-speed so lower gravity results in higher apex and longer hang time [S5, unofficial]. Step-up height is typically 1 voxel [S5, unofficial].

### Voxel-AABB Collision Detection and Response
A method for collision detection between a single voxel shape and an Axis-Aligned Bounding Box (AABB) using the Separating Axis Theorem (SAT) [S6, unofficial]. It checks for separation by testing all planes of the AABB against the voxel, then tests all sloped planes of the voxel against the AABB [S6, unofficial]. If a separating plane is found, there is no collision [S6, unofficial]. To resolve collision, it enumerates all potential separating planes to identify the one with the least amount of overlap and moves the object away along the normal of that plane [S6, unofficial]. Resolving collision against multiple sloped voxels simultaneously is difficult due to the existence of multiple penetration vectors and distances [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the AABB's bounding volume [G]. For small entities in sparse worlds, this is very fast [G].
*   **Memory Complexity:** $O(1)$ auxiliary space, assuming the voxel map is accessed directly [G].
*   **Strengths:** Simple to implement [G]. Allows smooth sliding along walls [S1, S3, unofficial]. Computationally inexpensive for voxel grids [G].
*   **Limitations:** Can get stuck if not implemented with "next cell" checks [S1, unofficial]. May require corner checks to prevent tunneling through thin walls [S4, unofficial]. Does not handle complex non-axis-aligned geometry without SAT extensions [S6, unofficial].
*   **When to use:** Voxel-based games [G]. Simple 3D environments with blocky geometry [G].
*   **When not to use:** Environments with complex curved geometry [G]. Non-axis-aligned obstacles without additional collision shapes [S6, unofficial].

## Background
Originating from early 3D raycasting engines and voxel games, this method was popularized by implementations in Wolfenstein 3D clones and Minecraft-like engines [S1, S2, S3, unofficial]. It addresses the need for responsive player movement in discrete grid-based worlds [S3, unofficial]. Key developments include the "stuck bug" fix by checking the next cell [S1, unofficial] and the addition of corner checks for robust sliding [S4, unofficial]. It is widely used in indie voxel engines and educational game development projects [S2, S3, S5, unofficial].

## Sources
[S1] Как Я Заставил Esp8266 Рисовать 3d, Стрелять И Летать: Полный ..., https://habr.com/ru/articles/1097380/, fetched 2026-10-26 (unofficial)
[S2] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
[S3] GitHub - ernerdgn/voxel-engine: A voxel engine written from scratch in ..., https://github.com/ernerdgn/voxel-engine, fetched 2026-10-29 (unofficial)
[S4] A minimal Wolfenstein 3D raycasting engine, https://4rknova.com/blog/2026/07/06/wolfenstein-3d-raycasting, fetched 2026-10-24 (unofficial)
[S5] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
[S6] How to handle collision detection & response in voxel engine with slopes?, https://gamedev.stackexchange.com/questions/131040/how-to-handle-collision-detection-response-in-voxel-engine-with-slopes, fetched 2026-10-26 (unofficial)
