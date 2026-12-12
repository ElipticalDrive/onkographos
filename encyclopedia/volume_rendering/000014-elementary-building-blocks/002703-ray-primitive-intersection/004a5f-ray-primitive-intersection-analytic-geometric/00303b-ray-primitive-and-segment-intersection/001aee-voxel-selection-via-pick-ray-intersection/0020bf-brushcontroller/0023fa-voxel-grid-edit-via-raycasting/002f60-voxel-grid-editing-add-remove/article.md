# Voxel Grid Editing (Add/Remove)
Also called: Interactive voxel manipulation, Raycast-based Voxel Interaction, Screen-to-Voxel Mapping, Voxel Click Handling, Voxel Interaction and Grid Snapping

## Overview
This method enables dynamic modification of a voxel grid by adding or removing individual voxels at specific positions determined by raycasting from screen-space mouse input [S1, S2, S3, unofficial]. It solves the problem of translating 2D user interaction into 3D volumetric changes, allowing for real-time sculpting or construction in voxel-based environments [S1, S3, unofficial]. Unlike static voxelization tools, this approach focuses on interactive feedback loops where mesh regeneration or spatial index updates occur immediately after a click [S1, S2, unofficial]. It differs from [Raycast-based Voxel Editing](5211-raycast-based-voxel-editing.md) by emphasizing the specific logic of grid snapping and face-normal determination for single-voxel operations rather than bulk brush strokes [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   Screen-space mouse coordinates (pixel position) [S1, S3, unofficial].
*   Camera projection matrix and view direction [S1, S3, unofficial].
*   Current voxel grid data structure (Octree or Voxel Array) [S2, S3, unofficial].
*   Material/type identifier for new voxels [S1, unofficial].

**Outputs:**
*   Modified voxel grid (added/removed voxel) [S1, S2, unofficial].
*   Updated visual representation (regenerated mesh or updated node visibility) [S1, S2, unofficial].

### Data Structures
The implementation uses specific structures to track interaction state and grid topology.

**1. Hover Info / Hit State (C++/General)**
Stores the result of the raycast before modification [S3, unofficial].
*   `hasHit` (bool): True if the ray intersected a valid voxel face [S3, unofficial].
*   `node` (Pointer/Reference): Reference to the octree node or voxel object hit [S3, unofficial].
*   `position` (vec3): The 3D world coordinate of the intersection point [S3, unofficial].
*   `normal` (vec3): The surface normal of the hit face, indicating the direction of the click relative to the voxel [S3, unofficial].
*   `depth` (int): The octree depth of the hit node [S3, unofficial].
*   *Default Constructor:* `hasHit = false`, `node = nullptr`, `depth = 0` [S3, unofficial].

**2. Player Interaction Component State (Unity/C#)**
Holds persistent state for the interaction system [S2, unofficial].
*   `tree` (Octree): The underlying spatial data structure [S2, unofficial].
*   `targetVoxelCursor` (GameObject): Visual indicator for the selected voxel [S2, unofficial].
*   `normalCursor` (GameObject): Visual indicator for the face normal [S2, unofficial].
*   `hitMask` (LayerMask): Physics layer mask to restrict raycasting to voxel objects [S2, unofficial].
*   `blockBreak` (ParticleSystem): Visual effect for removal [S2, unofficial].
*   `hitVoxelPosition` (Vector3): The grid position of the voxel currently under the cursor [S2, unofficial].
*   `neighborVoxelPosition` (Vector3): The grid position of the adjacent voxel in the direction of the normal [S2, unofficial].

### Numbered Steps

1.  **Ray Generation**: Convert the screen-space mouse position $(u, v)$ into a 3D ray originating from the camera [S1, S3, unofficial]. This is typically done using the camera's `ScreenPointToRay` function, which computes the ray origin and direction based on the viewport and projection matrix [S1, unofficial].
    *   Input: Mouse pixel coordinates $(u, v)$.
    *   Output: Ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera position and $\mathbf{d}$ is the normalized direction vector [S1, unofficial].

2.  **Physics Raycast**: Cast the generated ray into the scene against the voxel geometry [S1, S2, unofficial].
    *   Perform a raycast with a maximum distance of $3.0$ units in Unity examples [S2, unofficial].
    *   Filter results using a layer mask to ignore non-voxel objects [S2, unofficial].
    *   If no hit occurs, terminate the operation [S3, unofficial].
    *   If a hit occurs, retrieve the hit point $\mathbf{p}_{hit}$ and the face normal $\mathbf{n}$ from the collision data [S1, S2, unofficial].

3.  **Grid Snapping (Hit Voxel Determination)**: Determine the integer grid coordinates of the voxel that was physically hit [S1, S2, unofficial].
    *   The hit point $\mathbf{p}_{hit}$ is in world space [S1, S2, unofficial].
    *   Snap to the grid center of the hit voxel using the centered convention [S2, unofficial].
    *   Formula:
        $$ \mathbf{v}_{hit} = \lfloor \mathbf{p}_{hit} - \mathbf{n} \times 0.5 \rfloor + 0.5 $$
        Where $\lfloor \cdot \rfloor$ is the component-wise floor function [S2, unofficial].

4.  **Target Voxel Calculation (Neighbor Determination)**: Determine the position of the voxel to be added or removed based on the face normal [S1, S2, unofficial].
    *   The normal $\mathbf{n}$ points *out* of the hit voxel face [S1, unofficial].
    *   The adjacent voxel position $\mathbf{v}_{adj}$ is calculated by adding the normal vector to the hit voxel's position [S1, unofficial].
    *   Formula:
        $$ \mathbf{v}_{adj} = \mathbf{v}_{hit} + \mathbf{n} $$
        [S1, S2, unofficial].
    *   This $\mathbf{v}_{adj}$ represents the empty space adjacent to the hit face, which is the target for addition, or the hit voxel itself for removal, depending on the mode [S1, S2, unofficial].

5.  **Operation Execution**: Perform the add or remove action based on user input (e.g., Left Click vs. Right Click, or Mode flags) [S2, S3, unofficial].
    *   **Removal Mode**:
        *   Target: The hit voxel $\mathbf{v}_{hit}$ [S2, unofficial].
        *   Action: Remove the voxel from the octree/grid at $\mathbf{v}_{hit}$ [S2, unofficial].
        *   Trigger: `tree.RemoveVoxel(v_hit)` [S2, unofficial].
    *   **Addition Mode**:
        *   Target: The adjacent voxel $\mathbf{v}_{adj}$ [S1, S2, unofficial].
        *   Action: Insert a new voxel into the octree/grid at $\mathbf{v}_{adj}$ with the current material/type [S1, S2, unofficial].
        *   Trigger: `tree.InsertVoxel(v_adj, material)` [S2, unofficial].
    *   *Note on Inverted Worlds:* Some implementations swap the target logic if the world coordinate system is inverted, calling `Click(neighbor, hit, 0, 1)` for removal and `Click(hit, neighbor, 1, 0)` for addition [S2, unofficial].

6.  **Feedback and Regeneration**:
    *   Update visual cursors to reflect the new hit state [S2, unofficial].
    *   Play particle effects (e.g., block break) if a voxel was removed [S2, unofficial].
    *   Trigger mesh regeneration or spatial index update [S1, S2, unofficial].
        *   In mesh-based renderers: Call the mesh builder function to reconstruct the geometry from the modified grid [S1, unofficial].
        *   In octree-based renderers: Call `CubicQuery` or similar neighbor update functions to ensure connectivity and visibility are correct [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_voxel_edit(mouse_pos, camera, voxel_tree, edit_mode, button):
    """
    Handles voxel addition or removal based on mouse click.
    
    Args:
        mouse_pos: (x, y) screen coordinates.
        camera: Camera object with screen_point_to_ray method.
        voxel_tree: Octree or VoxelGrid instance.
        edit_mode: Boolean, True for Edit/Add-Remove mode, False for Navigation.
        button: Integer, 0 for left click, 2 for right click.
        
    Returns:
        None
    """
    if not edit_mode:
        return

    # Step 1: Ray Generation
    ray_origin, ray_direction = camera.screen_point_to_ray(mouse_pos)
    
    # Step 2: Physics Raycast
    hit = trace_ray(ray_origin, ray_direction, max_distance=3.0, layer_mask=VOXEL_LAYER)
    
    if hit is None:
        return

    hit_point = hit.point
    hit_normal = hit.normal
    
    # Step 3: Grid Snapping
    # Determine the voxel that was physically hit using centered convention
    snapped_point = hit_point - (hit_normal * 0.5)
    hit_voxel_coords = floor_vector(snapped_point) + 0.5
    
    # Step 4: Target Voxel Calculation
    # The adjacent voxel is in the direction of the normal
    target_voxel_coords = hit_voxel_coords + hit_normal
    
    # Step 5: Operation Execution
    if button == 0:
        # Remove the hit voxel
        voxel_tree.remove_voxel(hit_voxel_coords)
        play_particle_effect(hit_voxel_coords, type="BREAK")
    elif button == 2:
        # Add voxel to the adjacent position
        voxel_tree.insert_voxel(target_voxel_coords, current_material)
        play_particle_effect(target_voxel_coords, type="PLACE")
        
    # Step 6: Feedback and Regeneration
    update_cursors(hit_voxel_coords, target_voxel_coords)
    voxel_tree.rebuild_mesh_or_update_neighbors()

def floor_vector(v):
    """Component-wise floor function for vector."""
    return (int(v[0]), int(v[1]), int(v[2]))

def trace_ray(origin, direction, max_distance, layer_mask):
    """Simulates a physics raycast returning a hit dict or None."""
    # Standard raycast implementation stub
    pass

def update_cursors(hit_pos, neighbor_pos):
    """Updates visual cursor positions."""
    pass

def play_particle_effect(pos, type):
    """Plays a particle system at the given position."""
    pass

VOXEL_LAYER = 1
current_material = "default"
```

### Parameters and Edge Cases
*   **Ray Distance**: The maximum distance for the raycast is set to $3.0$ units in Unity implementations [S2, unofficial].
*   **Grid Alignment**: The offset of $0.5$ in the snapping formula assumes voxel centers are at integer $+ 0.5$ coordinates [S2, unofficial].
*   **Precision**: Floating-point errors in raycast hit points can cause jitter when snapping [S2, unofficial].
*   **Degenerate Input**: If the ray hits an edge or vertex shared by multiple voxels, the normal may be ambiguous [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Real-time interaction is feasible if mesh regeneration is optimized [S1, unofficial]. Full mesh rebuilds on every click can cause frame drops in large scenes [S1, unofficial].
*   **Strengths**: Not given in the sources.
*   **Limitations**: Single-voxel granularity can be slow for large-scale edits [S1, S2, unofficial].

## Background
This method originated from the need for interactive voxel editors in game development and 3D modeling tools [S1, S2, S3, unofficial]. Early implementations in Unity-based voxel games (e.g., *VoxelCaverns*) popularized the "screen-to-raycast-to-grid" pattern for player interaction [S2, unofficial]. It is widely used in voxel-based sandbox games (e.g., *Minecraft* clones), 3D model voxelization tools, and procedural generation editors [S1, S3, unofficial]. The technique bridges the gap between 2D screen input and 3D volumetric data, enabling real-time sculpting and construction [S1, S3, unofficial].

## Sources
[S1] Voxels #5 - A Procedural Mesh of Voxels, https://www.youtube.com/watch?v=014EbVkuHSM, fetched 2026-10-27 (unofficial)
[S2] ForlornU/ProceduralGeneration, https://github.com/ForlornU/ProceduralGeneration, fetched 2026-10-27 (unofficial)
[S3] GitHub - saurlax/model_voxelizer: A 3D model voxelization tool that ..., https://github.com/saurlax/model_voxelizer, fetched 2026-10-30 (unofficial)
