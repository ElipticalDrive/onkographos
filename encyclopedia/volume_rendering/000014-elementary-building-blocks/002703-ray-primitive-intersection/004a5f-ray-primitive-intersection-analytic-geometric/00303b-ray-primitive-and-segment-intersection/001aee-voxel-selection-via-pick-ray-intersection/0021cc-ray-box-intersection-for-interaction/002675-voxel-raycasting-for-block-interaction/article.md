# Voxel Raycasting for Block Interaction

Also called: Block Break/Place, Chunk Block Interaction, VloxyCharacterInteractions, Voxel Block Interaction via Raycasting, Voxel Block Selection via Raycasting, Voxel Raycast and Editing, Voxel Raycasting for Block Selection, voxel raycast

## Overview

Voxel Raycasting for Block Interaction is a method for player interaction with voxel worlds, allowing blocks to be broken (mined) or placed at specific voxel coordinates derived from camera raycasting [S1, S2, S3, S5, unofficial]. It solves the problem of mapping a 2D screen-space input (mouse click) to a 3D discrete voxel grid coordinate for modification [S1, S2, unofficial]. It differs from its parent, [Ray-Box Intersection for Interaction](2638-ray-box-intersection-for-interaction.md), which injects continuous smoke and velocity fields, by targeting discrete integer block coordinates for structural world editing [S1, S2, S3, S5, unofficial]. It differs from [Voxel Block Interaction (Raycast Hit Detection)](3912-voxel-block-interaction-raycast-hit-detection.md), which performs a localized search around a known physics hit location, by stepping along the ray from the camera to find the first solid voxel directly [S1, S3, S4, S6, unofficial].

## How it works

**Inputs and Outputs:**
*   **Inputs:** Camera position (eye), camera focal direction (or viewport center), maximum interaction distance, voxel world data structure (chunk/block storage), and interaction type (Break or Place) [S1, S3, S4, S5, S6, unofficial].
*   **Outputs:** Target voxel coordinates $(x, y, z)$ for modification, and optionally the hit normal for placement orientation [S1, S3, S4, S5, unofficial].

**Data Structures:**
*   **Ray:** Defined by origin $O$ and direction $D$ (normalized) [S1, S3, S4, S5, S6, unofficial].
*   **Voxel Grid:** Discrete 3D array or chunk-based storage where `getBlock(x, y, z)` returns the block type (e.g., 0 for air, >0 for solid) [S3, S4, S6, unofficial].
*   **Hit Info:** Contains `hit.point` (world space float3), `hit.normal` (surface normal), and `hit.collider` (if using physics engine) [S1, S5, unofficial].

**Parameters:**
*   `MaxInteractionDistance` / `MAX_SELECT_DISTANCE`: Maximum ray length. Typical values: 10.0f [S1, S3, unofficial], 6.0f [S4, unofficial].
*   `t_step` / `step`: Fixed increment for brute-force stepping. Typical value: 0.05f [S4, unofficial], 0.1f [S3, unofficial].
*   `offset`: Small constant for position adjustment. Typical value: 0.1f [S1, unofficial] or 0.01f [S5, unofficial].

**Steps:**

1.  **Ray Generation:** Construct a ray from the camera center.
    *   Using viewport coordinates: $O = \text{unProject}(0.5, 0.5, \text{near\_plane})$, $D = \text{normalize}(\text{unProject}(0.5, 0.5, \text{far\_plane}) - O)$ [S1, S5, S6, unofficial].
    *   Using camera vectors: $O = \text{camera.eye}$, $D = \text{camera.unitFocal}$ [S3, unofficial].
    *   Using physics engine: `Physics.Raycast` with `InteractionMask` [S1, S5, unofficial].

2.  **Ray Traversal:** Iterate along the ray to find the first solid block. Two primary approaches exist:
    *   **Brute-Force Stepping:** Loop from $t = 0$ to `maxDist` with step `t_step` [S3, S4, unofficial].
        *   Calculate position: $P = O + D \cdot t$ [S3, S4, unofficial].
        *   Convert to integer voxel coordinates: $x = \lfloor P.x \rfloor, y = \lfloor P.y \rfloor, z = \lfloor P.z \rfloor$ [S3, S4, unofficial].
        *   Check if block at $(x, y, z)$ is solid (`getBlock(x,y,z) > 0` or `solidAt(x,y,z)`) [S3, S4, S6, unofficial].
        *   If solid, stop and record hit [S4, S6, unofficial].
    *   **Physics Engine Raycast:** Use built-in physics raycast to hit a collider representing the chunk [S1, S5, unofficial].
        *   If hit.collider tag is "Chunk", proceed to position calculation [S1, unofficial].

3.  **Position Calculation (Break vs Place):**
    *   **Break (Mine):** Target the block currently intersected. To ensure the correct block is selected even if the ray grazes the surface, add a small offset into the block along the ray direction or use the hit point directly [S1, S5, unofficial].
        *   Formula (S1): $P_{target} = \text{hit.point} + 0.1f \cdot D$ [S1, unofficial].
        *   Formula (S5): $P_{target} = \text{hit.point} - 0.01f \cdot \text{hit.normal}$ [S5, unofficial].
        *   Coordinates: $B_{break} = \text{FloorToInt}(P_{target})$ [S1, S5, unofficial].
    *   **Place:** Target the adjacent empty block against the hit surface. Add a small offset along the surface normal away from the hit block [S1, S5, unofficial].
        *   Formula: $P_{target} = \text{hit.point} + \text{offset} \cdot \text{hit.normal}$ [S1, S5, unofficial].
        *   Coordinates: $B_{place} = \text{FloorToInt}(P_{target})$ [S1, S5, unofficial].
        *   Validation: Check if $B_{place}$ overlaps with player bounds; if so, reject placement [S5, unofficial].

4.  **Normal Calculation (for Brute-Force):** If using stepping, determine the hit normal based on the largest component of the difference vector between the current and previous position [S4, unofficial].
    *   Let $diff = P_{current} - P_{prev}$ [S4, unofficial].
    *   If $|diff.x|$ is largest: $N = \{-1, 0, 0\}$ if $diff.x > 0$ else $\{1, 0, 0\}$ [S4, unofficial].
    *   If $|diff.y|$ is largest: $N = \{0, -1, 0\}$ if $diff.y > 0$ else $\{0, 1, 0\}$ [S4, unofficial].
    *   If $|diff.z|$ is largest: $N = \{0, 0, -1\}$ if $diff.z > 0$ else $\{0, 0, 1\}$ [S4, unofficial].

5.  **World Update:** Modify the voxel data.
    *   Break: `SetBlock(AIR, B_break)` [S1, S3, unofficial].
    *   Place: `SetBlock(BlockType, B_place)` [S1, S3, S5, unofficial].
    *   Trigger side effects: Chunk dirty flags, neighbor invalidation, remeshing [S2, unofficial].

6.  **Cooldown/State:** Apply edit cooldown timer to prevent rapid successive edits [S5, unofficial]. Update selection outline if applicable [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from math import floor

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vector3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vector3(self.x / s, self.y / s, self.z / s)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def normalized(self): return self / self.length()

class Vector3Int:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    @staticmethod
    def floor(v): return Vector3Int(floor(v.x), floor(v.y), floor(v.z))
    def to_float(self): return Vector3(float(self.x), float(self.y), float(self.z))

class BlockType:
    AIR = 0
    SOLID = 1

def voxel_block_interaction(camera, world, interaction_type, max_distance=10.0, step_size=0.05, offset=0.1):
    """
    Casts a ray from the camera to find a block to break or place.
    
    Args:
        camera: Object with 'eye' (Vector3) and 'unitFocal' (Vector3) attributes.
        world: Object with 'in_bounds(x,y,z)', 'get_block(x,y,z)', 'set_block(type, x,y,z)', and 'player_overlaps(x,y,z)' methods.
        interaction_type: 'BREAK' or 'PLACE'.
        max_distance: Maximum ray length.
        step_size: Step increment for brute-force traversal.
        offset: Small offset for hit point adjustment.
        
    Returns:
        bool: True if interaction was successful, False otherwise.
    """
    origin = camera.eye
    direction = camera.unitFocal.normalized()
    prev_pos = origin
    hit_normal = None
    hit_block_pos = None

    # Brute-force stepping traversal [S3, S4, unofficial]
    steps = int(max_distance / step_size) + 1
    for i in range(steps):
        t = i * step_size
        current_pos = origin + direction * t
        x, y, z = Vector3Int.floor(current_pos)

        if not world.in_bounds(x, y, z):
            prev_pos = current_pos
            continue

        block_type = world.get_block(x, y, z)
        if block_type > 0:
            diff = current_pos - prev_pos
            abs_diff = Vector3(abs(diff.x), abs(diff.y), abs(diff.z))
            if abs_diff.x >= abs_diff.y and abs_diff.x >= abs_diff.z:
                hit_normal = Vector3(-1.0 if diff.x > 0 else 1.0, 0.0, 0.0)
            elif abs_diff.y >= abs_diff.x and abs_diff.y >= abs_diff.z:
                hit_normal = Vector3(0.0, -1.0 if diff.y > 0 else 1.0, 0.0)
            else:
                hit_normal = Vector3(0.0, 0.0, -1.0 if diff.z > 0 else 1.0)
            hit_block_pos = Vector3Int(x, y, z)
            break
        prev_pos = current_pos

    if hit_block_pos is None:
        return False

    target_block = None
    if interaction_type == 'BREAK':
        # Offset into the block to ensure correct targeting [S1, S5, unofficial]
        # S1: hit.point + 0.1f * ray.direction
        # S5: hit.point - hit.normal * 0.01f
        target_pos = hit_block_pos.to_float() + offset * direction
        target_block = Vector3Int.floor(target_pos)
        if world.get_block(*target_block) > 0:
            return False
        world.set_block(BlockType.AIR, *target_block)
    elif interaction_type == 'PLACE':
        # Offset away from the hit surface [S1, S5, unofficial]
        target_pos = hit_block_pos.to_float() + offset * hit_normal
        target_block = Vector3Int.floor(target_pos)
        if world.player_overlaps(target_block):
            return False
        world.set_block(BlockType.SOLID, *target_block)

    return True
```

## Subtopics

### Blocky Raycast with Baked AABBs
A raycasting method for blocky voxel terrain that uses pre-baked axis-aligned bounding boxes (AABBs) associated with voxel types to perform precise collision detection [S7, unofficial]. It differs from standard voxel stepping by checking specific geometric primitives (AABBs) within a voxel rather than assuming the whole voxel is solid [S7, unofficial]. It is chosen when voxels have partial collision volumes (e.g., stairs, slabs, custom models) [S7, unofficial].
*   **Steps:**
    1.  Retrieve `BakedLibrary` from the mesher [S7, unofficial].
    2.  Perform a coarse grid-raycast using `zylann::voxel_raycast` with a custom predicate [S7, unofficial].
    3.  Inside the predicate, get the voxel type ID from `CHANNEL_TYPE` [S7, unofficial].
    4.  If the type has no model in the baked library, return false [S7, unofficial].
    5.  Check if the voxel's collision mask intersects with the ray's collision mask (`p_collision_mask`) [S7, unofficial].
    6.  Iterate through all AABBs in the voxel's `box_collision_aabbs` [S7, unofficial].
    7.  For each AABB, translate it by the voxel's hit position and check for intersection with the ray segment $(p_{from}, p_{to})$ [S7, unofficial].
    8.  If an intersection is found, store the hit position and normal, and return true [S7, unofficial].
*   **Data Layout:** `RaycastPredicateBlocky` struct fields: `data` (VoxelData), `baked_data` (BakedLibrary), `collision_mask` (uint32), `p_from` (Vector3), `p_to` (Vector3), `hit_position` (Vector3&), `hit_normal` (Vector3&) [S7, unofficial].
*   **Parameters:** `p_collision_mask`: Bitmask used to filter which voxel types the ray collides with [S7, unofficial].

### Occluder Selection via Ray Casting
A method to select occluding blocks for view-dependent isosurface rendering by casting rays from the viewpoint to the volume [S8]. It differs from block interaction by targeting blocks containing an isovalue for rendering optimization rather than player editing [S8].
*   **Steps:**
    1.  For each point $p$ in $P_1 \cup P_2$, cast a ray $r$ from viewpoint $v$ to $p$ [S8].
    2.  Find the first block $b$ intersected by $r$ using Bresenham’s line plotting algorithm [S8].
    3.  While $r$ is within the volume, if $\min(b) \leq x$ and $\max(b) \geq x$ (where $x$ is the isovalue), add $b$ to $S_B^1$ and break the ray loop [S8].
    4.  For each block $b$ in $S_B^1$ with index $(i,j,k)$, iterate over neighbor blocks $b'$ with indices $(i \pm 1, j \pm 1, k \pm 1)$ [S8].
    5.  If $\min(b') \leq x$ and $\max(b') \geq x$ and $b' \notin S_B^1$, add $b'$ to $S_B$ [S8].
*   **Parameters:** Ray Traversal uses Bresenham’s line plotting algorithm [S8]. Block Range Check utilizes only the min/max range of the block against the isovalue; the scalar field is not loaded [S8].

## Operating characteristics

*   **Time Complexity:**
    *   Brute-force stepping: $O(D / \Delta t)$, where $D$ is distance and $\Delta t$ is step size [S3, S4, unofficial].
    *   DDA (Digital Differential Analyzer) stepping: $O(N)$, where $N$ is the number of voxels traversed, proportional to the ray length and grid resolution [S2, S6, unofficial].
    *   Physics Engine: Depends on the underlying spatial partitioning (e.g., BVH, Grid), typically $O(\log N)$ or $O(1)$ average case [S1, S5, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space for the ray traversal itself, excluding the world data structure [S1, S3, S4, unofficial].
*   **Measured Performance:**
    *   Brute-force with step 0.05f is robust for general diagonal movement but may skip thin blocks [S4, unofficial].
*   **Strengths:** Simple to implement (brute-force), intuitive for players, supports both break and place operations [S1, S3, S4, unofficial].
*   **Limitations:** Fixed step size can miss thin geometry (aliasing/gaps) [S4, unofficial]. Brute-force is less efficient than DDA or physics for long distances or high-resolution grids [S4, unofficial].
*   **When to use:** Simple voxel games, Minecraft-like interactions, when precise geometric collision is not required for every voxel type [S1, S2, S3, S4, S5, unofficial].

## Background

*   **Origin:** The method is fundamental to voxel-based games like Minecraft. The specific implementation details (brute-force stepping, DDA, physics integration) are found in various open-source voxel engine projects [S1, S2, S3, S4, S5, S6, unofficial].
*   **History:** Early voxel engines used simple distance checks or brute-force stepping due to limited computational resources [S3, S4, unofficial]. As engines evolved, DDA algorithms [S2, unofficial] and physics engine integrations [S1, S5, unofficial] became standard for better accuracy and performance.
*   **Usage:** Implemented in open-source voxel editors and Minecraft clones [S1, S2, S3, S4, S5, S6, unofficial].

## Sources

[S1] BLaZeKiLL/VloxyEngine, https://github.com/BLaZeKiLL/VloxyEngine, fetched 2026-10-26 (unofficial)
[S2] Phase 2: voxel engine com chunks, meshing e edição, https://github.com/EduardoLavall/blockbound/issues/4, fetched 2026-10-26 (unofficial)
[S3] aaasen/voxel-party, https://github.com/aaasen/voxel-party, fetched 2026-10-27 (unofficial)
[S4] whudsontosh/CPU-Rasterizer, https://github.com/whudsontosh/CPU-Rasterizer, fetched 2026-10-27 (unofficial)
[S5] philip2012/voxel-forge, https://github.com/philip2012/voxel-forge, fetched 2026-10-27 (unofficial)
[S6] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
[S7] Zylann/godot_voxel, https://github.com/Zylann/godot_voxel, fetched 2026-10-26 (unofficial)
[S8] Parallel and Out-of-core View-dependent Isocontour Visualization Using Random Data Distribution, https://doi.org/10.2312/vissym/vissym02/009-018, fetched 2026-10-30
