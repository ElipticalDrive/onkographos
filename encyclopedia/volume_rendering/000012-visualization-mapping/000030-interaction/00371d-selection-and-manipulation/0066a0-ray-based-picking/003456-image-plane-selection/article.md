# Image Plane Selection

Also called: one-eyed cursor

## Overview
Image Plane Selection is a ray-based picking method where 3D objects are projected onto a 2D image plane, and a cursor defines a perpendicular ray to select the first intersected object [S1, unofficial]. It is distinguished from general ray casting by its reliance on a fixed 2D projection plane (or a single-eye viewpoint in stereoscopy) to define the selection ray, rather than a user-controlled 3D cursor origin [S1, unofficial]. This method solves the ambiguity of selecting objects in 3D space by mapping the user's 2D input directly to a ray orthogonal to the display surface [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** User cursor position $(u, v)$ on the 2D image plane; camera parameters (eye position $E$, view direction $V$, up vector $U$); scene geometry or volume data [S1, unofficial].
*   **Output:** The index or identity of the first object intersected by the selection ray [S1, unofficial].

**Data Structures:**
*   **Camera State:** A $4 \times 4$ projection matrix and a $4 \times 4$ view matrix defining the transformation from world space to clip space [G].
*   **Scene Representation:** A list of primitives or a voxel grid for intersection testing [G].

**Steps:**
1.  **Define the Image Plane:** For standard displays, the image plane is the screen surface at a fixed distance from the eye [S1, unofficial]. For stereoscopic displays, define the image plane as the viewpoint from only a single eye to create a "one-eyed cursor" [S1, unofficial].
2.  **Construct the Selection Ray:** Convert the 2D cursor coordinates $(u, v)$ to a 3D point $P_{\text{screen}}$ on the image plane [G]. The ray origin $O$ is the eye position $E$ (or $E_L$ for stereoscopic) [S1, unofficial]. The ray direction $D$ is the vector from $E$ to $P_{\text{screen}}$, normalized: $D = \frac{P_{\text{screen}} - E}{\|P_{\text{screen}} - E\|}$ [G]. In the standard mouse case, $D$ is perpendicular to the image plane [S1, unofficial].
3.  **Intersection Testing:** Cast ray $R(t) = O + tD$ into the scene [G]. Test for intersections with all scene objects [S1, unofficial]. For volume data, sample the data along the ray path to analyze profiles (e.g., opacity, data values) [G].
4.  **Selection Resolution:** Apply the **First-hit** strategy: select the object with the smallest positive $t$ [S1, unofficial]. If multiple objects intersect, disambiguation strategies may include threshold-based selection or feature matching [G].

**Formulas:**
*   Ray equation: $R(t) = O + tD$, where $O$ is the ray origin (eye position), $D$ is the normalized direction vector, and $t$ is the distance along the ray [G].
*   Direction vector: $D = \frac{P_{\text{screen}} - E}{\|P_{\text{screen}} - E\|}$, where $P_{\text{screen}}$ is the 3D point on the image plane and $E$ is the eye position [G].

**Parameters:**
*   **Eye Separation:** For stereoscopic displays, the distance between eyes determines the convergence point [S1, unofficial]. The "one-eyed cursor" ignores the second eye to avoid vergence conflicts [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stereo Ambiguity:** Using both eyes for ray construction can cause selection jitter or incorrect targeting due to vergence-accommodation conflict [S1, unofficial]. The one-eyed cursor mitigates this by fixing the ray origin to one eye [S1, unofficial].
*   **Occlusion:** Standard image plane selection selects the front-most object [S1, unofficial]. It cannot select occluded objects without extensions like occlusion selection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_plane_selection(cursor_uv, eye_pos, view_matrix, scene_objects):
    # [G] Standard inverse projection to map 2D cursor to 3D screen point
    screen_point = unproject_2d_to_3d(cursor_uv, eye_pos, view_matrix)
    # Ray origin is the eye position
    ray_origin = eye_pos
    # Ray direction is the normalized vector from eye to screen point
    ray_direction = normalize(screen_point - ray_origin)
    # Cast ray into the scene
    min_t = float('inf')
    selected_object = None
    for obj in scene_objects:
        # [G] Standard ray-primitive intersection test
        t = ray_intersect(obj, ray_origin, ray_direction)
        if t > 0 and t < min_t:
            min_t = t
            selected_object = obj
    # Apply first-hit strategy
    return selected_object
```

## Subtopics

### Aperture-based Selection
A variant where a cone is cast from the user's eye through the user's finger [S1, unofficial]. The distance between the finger and the eye controls the cone's divergence angle [S1, unofficial]. Disambiguation is performed using device orientation when multiple objects intersect, selecting the object whose orientation best matches the input device [S1, unofficial].

### Head Crusher
An occlusion selection technique where objects lying between the user's index finger and thumb are selected [S1, unofficial]. It extends image plane selection by using the hand as a spatial filter rather than a single point [S1, unofficial].

### Sticky Finger
An occlusion selection technique where objects occluded by the tip of the index finger are selected [S1, unofficial]. It relies on the visual occlusion of the finger tip to define the selection ray's target region [S1, unofficial].

### Lifting Palm
A technique where users select objects by flattening their hand and positioning their palm so that it appears to be underneath the object [S1, unofficial]. It uses the palm's projected area to define a selection region [S1, unofficial].

### Framing Hands
A technique using both hands to define a bounding box around an object of interest, using the thumbs and index fingers [S1, unofficial]. It allows for selection of a volume or group of objects rather than a single point [S1, unofficial].

### Icon Wall Interaction
Icons are drawn in the plane of the projection screen to allow both head-tracked and non-headtracked viewers to clearly view them at all times [S2, unofficial]. Interaction is performed by pointing at icons with a virtual laser pointer and clicking a button [S2, unofficial]. Check boxes change state on click; dials are changed by clicking and twisting the hand [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for naive intersection testing against $N$ primitives, or $O(\log N)$ with spatial acceleration structures (BVH, Octree) [G].
*   **Memory Complexity:** $O(N)$ to store scene geometry [G].
*   **Strengths:** Intuitive for 2D-to-3D mapping; low computational overhead for ray construction; effective for stereoscopic displays when using the one-eyed cursor [S1, unofficial].
*   **Limitations:** Cannot select occluded objects without extensions [S1, unofficial].
*   **When to use:** Stereoscopic displays where vergence conflicts are problematic [S1, unofficial].
*   **When not to use:** When selecting occluded objects is required (use Occlusion Selection); when high-precision 3D cursor control is needed (use 3D Cursor) [S1, unofficial].

## Background
Image Plane Selection was introduced by Pierce et al. in 1997 for selecting objects in 3D environments using a mouse cursor [S1, unofficial]. Ware and Lowther extended the technique for stereoscopic displays in 1997 by defining the "one-eyed cursor," which uses a single eye's viewpoint to avoid stereo selection ambiguities [S1, unofficial]. The method is a foundational technique in 3D interaction, often serving as the basis for more complex occlusion and aperture-based selection methods [S1, unofficial].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
[S2] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://vis.computer.org/vis2004contest/brown/, fetched 2026-10-28 (unofficial)
