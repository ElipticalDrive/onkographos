# Interactive Editing with Proxy Plane Manipulation

Also called: Intrinsic Field Selection and Albedo Editing via Proxy Planes, Proxy Plane Manipulation

## Overview
This method maps user input to three-dimensional space for interactive editing using a proxy plane [S1, S2]. It addresses the absence of a fixed projection plane in volumetric displays [S2] and provides explicit geometric input for 3D Gaussian splatting [S1]. It differs from [Focus Marker with Smooth Interpolation](22729-focus-marker-with-smooth-interpolation.md) by relying on an explicit geometric proxy rather than implicit field interpolation, and from [Omniview View Volume Control](22730-omniview-view-volume-control.md) by targeting direct editing operations instead of view volume navigation [G].

## How it works
**Inputs and Outputs:**
*   **Input:** User interaction via custom widgets or interactive editing tools [S1, S2].
*   **Output:** Modified three-dimensional scene data with updated properties, such as albedo values or added primitives [S1, S2].

**Data Structures:**
*   **Proxy Plane:** A two-dimensional plane defined in three-dimensional space, often textured [S1]. In volumetric contexts, it is typically oriented orthogonal to the user's line of sight [S2].
*   **Scene Data:**
    *   *Volumetric:* Not given in the sources.
    *   *Gaussian Splatting:* Set of three-dimensional Gaussians, each containing position, covariance, color/albedo, and opacity [S1].

**Steps:**
1.  **Define Proxy Plane:** Establish the plane relative to the user's line of sight or a fixed reference frame [S2].
    *   *Dynamic:* Update the plane orientation to remain orthogonal to the line of sight as the viewpoint changes [S2].
    *   *Fixed:* Keep the plane stationary but render it highly visible to clarify the input mapping [S2].
2.  **Map Input:** Compute the three-dimensional intersection point on the proxy plane using ray-plane intersection [G]. The intersection parameter is calculated as $t = \frac{(\mathbf{P} - \mathbf{O}) \cdot \mathbf{n}}{\mathbf{d} \cdot \mathbf{n}}$, where $\mathbf{P}$ is a point on the plane, $\mathbf{O}$ is the ray origin, $\mathbf{d}$ is the ray direction, and $\mathbf{n}$ is the plane normal [G].
3.  **Select/Modify Data:**
    *   *For Volumetric Displays:* Map the interaction to the proxy plane to drive three-dimensional manipulators relative to the user's line of sight [S2].
    *   *For 3D Gaussian Splats:* Initialize new Gaussians on the textured proxy plane with user-defined properties [S1]. Place these Gaussians in three-dimensional space using the proxy depth information [S1]. Add them to the existing albedo Gaussian set [S1].
4.  **Optimize/Update:** Re-optimize the scene parameters to match the edited state [S1]. Specifically, re-optimize the albedo values of the augmented Gaussian set [S1]. Before densification steps, remove primitives with high counter values [S1].

**Parameters:**
*   **Proxy Plane Visibility:** High visibility is recommended for fixed planes to prevent user confusion [S2].
*   **Optimization Iterations:** Densification steps occur every one hundred iterations from iteration five hundred to iteration fifteen thousand [S1].

**Edge Cases and Pitfalls:**
*   **Viewpoint Change During Drag:** Fixing the input mapping at the start of a drag becomes confusing if the user's viewpoint changes significantly [S2].
*   **Lack of Fixed Projection Plane:** Volumetric displays lack an explicit projection plane, requiring careful definition of the input plane [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edit_with_proxy_plane(scene_type, gaussians, user_input_2d, viewpoint, proxy_mode, user_edits):
    counter_threshold = 100  # exact threshold not given in sources [G]
    
    # 1. Define proxy plane
    if proxy_mode == "dynamic":
        plane_normal = normalize(viewpoint.direction)
        plane_point = viewpoint.origin
    else:
        plane_normal = [0, 0, 1]  # Fixed normal [G]
        plane_point = [0, 0, 0]   # Fixed point [G]

    # 2. Map 2D input to 3D point on proxy plane
    ray_origin = viewpoint.origin
    ray_dir = normalize([user_input_2d.x, user_input_2d.y, 1.0])
    denom = dot(ray_dir, plane_normal)
    if abs(denom) < 1e-6:
        return gaussians  # Ray parallel to plane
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
        # 4. Re-optimize albedo to match edited state [S1]
        # Standard gradient descent on albedo to match edited state [G]
        # Remove primitives with high counter value before densification [S1]
        gaussians = [g for g in gaussians if g.get("counter", 0) < counter_threshold]
    elif scene_type == "volumetric":
        # Map interaction to proxy plane for 3D manipulators [S2]
        # Volumetric editing details not given in the sources [S2]
        pass

    return gaussians

def normalize(v):
    mag = sqrt(sum(x*x for x in v))
    return [x/mag for x in v] if mag > 0 else v

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def identity_matrix():
    return [[1,0,0],[0,1,0],[0,0,1]]
```

## Subtopics

### Dynamic Input Plane for 3D Manipulators
A technique to handle three-dimensional manipulators on volumetric displays by defining the input plane relative to the user's line of sight [S2]. It adapts to viewpoint changes to prevent confusion when the user moves, differing from fixed-plane approaches [S2]. Choose this when the user frequently changes their viewing angle during interaction [G]. Pitfall: Fixing the input mapping at the start of a drag becomes confusing if the viewpoint changes significantly [S2].

## Operating characteristics
*   **Performance:** Re-optimization runs every one hundred iterations from iteration five hundred to iteration fifteen thousand [S1].
*   **Memory Complexity:** Increases with the number of added Gaussians or modified voxels [G].
*   **Strengths:** Enables intuitive editing in three-dimensional space without a fixed projection plane [S2]. Effective for intrinsic decomposition and editing of 3D Gaussian splats [S1].
*   **Limitations:** Confusion arises if viewpoint changes during a drag without dynamic updates [S2]. Requires careful handling of volumetric display constraints [S2].
*   **When to Use:** Interactive editing on volumetric displays where two-dimensional GUI techniques are insufficient [S2]. Interactive editing for 3D Gaussian splatting intrinsic field selection and albedo editing [S1].

## Background
Originated from research into user interfaces for volumetric displays and intrinsic decomposition of 3D Gaussian splats [S1, S2]. The concept of using a proxy plane for editing in 3D Gaussian splatting was implemented in an interactive viewer by Shah et al. [S1]. The challenge of input mapping on volumetric displays, which lack a fixed projection plane, was addressed by defining input planes relative to the user's line of sight [S2].

## Sources
[S1] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
