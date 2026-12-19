# Interactive Editing with Proxy Plane Manipulation

Also called: Intrinsic Field Selection and Albedo Editing via Proxy Planes, Proxy Plane Manipulation

## Overview
This method maps 2D user input to 3D space for interactive editing using a proxy plane [S1, S2]. It addresses the lack of a fixed projection plane in volumetric displays and the need for explicit geometric input in 3D Gaussian splatting [S1, S2]. It differs from [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md) by relying on an explicit geometric proxy rather than implicit field interpolation, and from [Omniview View Volume Control](22730-omniview-view-volume-control.md) by targeting direct editing operations instead of view volume navigation [G].

## How it works
**Inputs and Outputs:**
*   **Input:** User 2D screen coordinates, current camera/viewpoint parameters, and 3D scene data (volumetric voxels or 3D Gaussians) [S1, S2].
*   **Output:** Modified 3D scene data with updated properties (e.g., albedo values, added primitives) [S1, S2].

**Data Structures:**
*   **Proxy Plane:** A 2D plane defined in 3D space, often textured [S1]. In volumetric contexts, it is typically orthogonal to the user's line of sight [S2].
*   **Scene Data:**
    *   *Volumetric:* Voxel grid or point cloud [S2].
    *   *Gaussian Splatting:* Set of 3D Gaussians, each with position, covariance, color/albedo, and opacity [S1].

**Steps:**
1.  **Define Proxy Plane:** Establish the plane relative to the user's line of sight or a fixed reference frame [S2].
    *   *Dynamic:* Update the plane orientation to remain orthogonal to the line of sight as the viewpoint changes [S2].
    *   *Fixed:* Keep the plane stationary but render it highly visible to clarify the input mapping [S2].
2.  **Map Input:** Project the user's 2D screen coordinates onto the proxy plane to compute the 3D interaction point [S2]. The intersection is found via $t = \frac{(\mathbf{p}_0 - \mathbf{o}) \cdot \mathbf{n}}{\mathbf{d} \cdot \mathbf{n}}$, where $\mathbf{p}_0$ is a point on the plane, $\mathbf{o}$ is the camera origin, $\mathbf{d}$ is the normalized ray direction through the 2D input, and $\mathbf{n}$ is the plane normal [S2].
3.  **Select/Modify Data:**
    *   *For Volumetric Displays:* Identify the voxel or point at the intersection of the interaction ray and the proxy plane [S2].
    *   *For 3D Gaussian Splats:* Initialize new Gaussians on the textured proxy plane with user-defined properties [S1]. Place these Gaussians in 3D space using the proxy depth information [S1]. Add them to the existing albedo Gaussian set [S1].
4.  **Optimize/Update:** Re-optimize the scene parameters to match the edited state [S1]. Specifically, re-optimize the albedo values of the augmented Gaussian set [S1]. Before densification steps, remove primitives with high counter values [S1].

**Parameters:**
*   **Proxy Plane Visibility:** High visibility is recommended for fixed planes to prevent user confusion [S2].
*   **Optimization Iterations:** Densification steps occur every 100 iterations from iteration 500 to iteration 15000 [S1].

**Edge Cases and Pitfalls:**
*   **Viewpoint Change During Drag:** Fixing the input mapping at the start of a drag becomes confusing if the user's viewpoint changes significantly [S2].
*   **Lack of Fixed Projection Plane:** Volumetric displays lack an explicit projection plane, requiring careful definition of the input plane [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edit_with_proxy_plane(scene_type, gaussians, voxels, user_input_2d, viewpoint, proxy_mode, user_edits):
    # 1. Define proxy plane
    if proxy_mode == "dynamic":
        plane_normal = viewpoint.direction
        plane_point = viewpoint.origin
    else:
        plane_normal = [0, 0, 1]  # Fixed normal [G]
        plane_point = [0, 0, 0]   # Fixed point [G]

    # 2. Map 2D input to 3D point on proxy plane
    ray_origin = viewpoint.origin
    ray_dir = normalize([user_input_2d.x, user_input_2d.y, 1.0])
    denom = dot(ray_dir, plane_normal)
    if abs(denom) < 1e-6:
        return gaussians, voxels  # Ray parallel to plane
    t = dot([plane_point[i] - ray_origin[i] for i in range(3)], plane_normal) / denom
    interaction_point_3d = [ray_origin[i] + t * ray_dir[i] for i in range(3)]

    if scene_type == "gaussian_splatting":
        # 3. Initialize new Gaussians on the proxy plane
        new_gaussians = []
        for edit in user_edits:
            g = {"position": [interaction_point_3d[i] + edit.offset[i] for i in range(3)],
                 "albedo": edit.color,
                 "opacity": edit.opacity,
                 "covariance": identity_matrix()}
            new_gaussians.append(g)
        gaussians.extend(new_gaussians)
        # 4. Re-optimize albedo
        gaussians = reoptimize_albedo(gaussians)
        # Remove primitives with high counter values before densification
        gaussians = remove_high_counter_primitives(gaussians)
    elif scene_type == "volumetric":
        # Identify voxel/point at interaction_point_3d
        target_voxel = find_voxel_at(interaction_point_3d, voxels)
        if target_voxel:
            apply_edit(target_voxel, user_edits)

    return gaussians, voxels

def normalize(v):
    mag = sqrt(sum(x*x for x in v))
    return [x/mag for x in v] if mag > 0 else v

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def identity_matrix():
    return [[1,0,0],[0,1,0],[0,0,1]]

def reoptimize_albedo(gaussians):
    # Standard gradient descent on albedo to match edited state [G]
    return gaussians

def remove_high_counter_primitives(gaussians):
    # Remove Gaussians with counter > threshold [S1]
    return [g for g in gaussians if g.get("counter", 0) < 100]

def find_voxel_at(point, voxels):
    # Return voxel at nearest grid coordinate [G]
    return voxels.get(tuple(point))

def apply_edit(voxel, edits):
    # Update voxel properties based on edits [G]
    pass
```

## Subtopics

### Dynamic Input Plane for 3D Manipulators
A technique to handle 3D manipulators on volumetric displays by defining the input plane relative to the user's line of sight [S2]. It adapts to viewpoint changes to prevent confusion when the user moves, differing from fixed-plane approaches [S2]. Choose this when the user frequently changes their viewing angle during interaction [G]. Pitfall: Fixing the input mapping at the start of a drag becomes confusing if the viewpoint changes significantly [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the optimization step; re-optimization occurs every 100 iterations from iteration 500 to 15000 [S1].
*   **Memory Complexity:** Increases with the number of added Gaussians or modified voxels [G].
*   **Strengths:** Enables intuitive editing in 3D space without a fixed projection plane [S2]. Effective for intrinsic decomposition and editing of 3D Gaussian splats [S1].
*   **Limitations:** Confusion arises if viewpoint changes during a drag without dynamic updates [S2]. Requires careful handling of volumetric display constraints [S2].
*   **When to Use:** Interactive editing on volumetric displays or 3D Gaussian splatting where 2D GUI techniques are insufficient [S1, S2].
*   **When Not to Use:** When the user's viewpoint is static and a fixed projection plane is sufficient [S2].

## Background
Originated from research into user interfaces for volumetric displays and intrinsic decomposition of 3D Gaussian splats [S1, S2]. The concept of using a proxy plane for editing in 3D Gaussian splatting was implemented in an interactive viewer by Shah et al. [S1]. The challenge of input mapping on volumetric displays, which lack a fixed projection plane, was addressed by defining input planes relative to the user's line of sight [S2].

## Sources
[S1] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
