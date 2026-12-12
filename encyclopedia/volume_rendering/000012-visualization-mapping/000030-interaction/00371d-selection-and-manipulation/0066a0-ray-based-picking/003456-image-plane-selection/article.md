# Image Plane Selection

Also called: one-eyed cursor

## Overview
Image plane selection is a ray-based picking method where 3D objects are projected onto a 2D image plane, and a cursor defines a perpendicular ray to select the first intersected object [S1, unofficial]. It is distinguished from standard mouse picking by its adaptation to stereoscopic and immersive 3D displays, where a well-defined physical image plane may not exist [S1, unofficial]. Unlike [3D Cell Picking with Trackball Camera](18645-3d-cell-picking-with-trackball-camera.md), which relies on direct 3D coordinate mapping, this method projects the selection intent onto a 2D surface to resolve depth ambiguity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** User cursor position (2D screen coordinates or 3D hand position), camera parameters (eye position, projection matrix), and scene geometry (3D objects).
*   **Outputs:** The 3D object intersected by the selection ray.

**Data Structures:**
*   **Ray:** Defined as $R(t) = O + tD$, where $O$ is the origin and $D$ is the direction vector [G].
*   **Image Plane:** A 2D plane perpendicular to the view direction, used for projection [S1, unofficial].

**Steps:**
1.  **Define the Image Plane:**
    *   For standard displays, use the screen plane [S1, unofficial].
    *   For stereoscopic displays, define the image plane as the viewpoint from only a single eye to create a "one-eyed cursor" [S1, unofficial].
2.  **Generate the Selection Ray:**
    *   Map the user's cursor position to a point on the image plane.
    *   Construct a ray originating from the eye (or hand) and passing through the cursor point, perpendicular to the image plane [S1, unofficial].
    *   *Variant (Aperture-based):* Cast a cone from the eye through the user's finger. The distance between the finger and eye controls the cone's divergence angle [S1, unofficial].
3.  **Intersection Testing:**
    *   Test the ray (or cone) against scene geometry to find valid intersections [G].
    *   If multiple objects intersect, use disambiguation strategies:
        *   Select the first object intersected [S1, unofficial].
        *   Select the object whose orientation most closely matches the input device orientation [S1, unofficial].
4.  **Selection Resolution:**
    *   Identify the target object based on the intersection properties [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_plane_select(cursor_pos_2d, eye_pos, view_direction, objects):
    # 1. Define image plane normal (view direction)
    normal = normalize(view_direction)
    
    # 2. Generate ray origin and direction
    # For one-eyed cursor, origin is the single eye position
    ray_origin = eye_pos
    
    # Calculate ray direction perpendicular to image plane through cursor
    # Assuming cursor_pos_2d is normalized screen coordinates
    ray_direction = compute_ray_from_cursor(cursor_pos_2d, ray_origin, normal)
    
    # 3. Intersection testing
    intersections = []
    for obj in objects:
        hit = ray_intersect(ray_origin, ray_direction, obj)
        if hit is not None:
            intersections.append(hit)
            
    # 4. Selection resolution
    if not intersections:
        return None
        
    # Standard: first hit
    # Alternative: orientation match (for aperture variant)
    # For simplicity, return first hit as per standard definition
    return min(intersections, key=lambda h: h.t)
```

**Parameters:**
*   **Cone Divergence Angle:** Controlled by the distance between the user's finger and eye [S1, unofficial].
*   **Disambiguation:** Orientation matching used when multiple objects intersect [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stereoscopic Displays:** Without the one-eyed cursor adaptation, selection is ambiguous due to the lack of a single well-defined image plane [S1, unofficial].
*   **Multiple Intersections:** Requires additional disambiguation logic (e.g., orientation matching) if the first-hit strategy is insufficient [S1, unofficial].

## Subtopics

### Aperture-based Selection
A variant where a cone is cast from the user's eye through their finger, with the divergence angle controlled by the distance between the finger and eye [S1, unofficial]. It uses device orientation for disambiguation when multiple objects intersect [S1, unofficial].

### Head Crusher
A technique where objects lying between the user's index finger and thumb are selected [S1, unofficial].

### Sticky Finger
A technique that selects objects occluded by the tip of the user's index finger [S1, unofficial].

### Lifting Palm
A technique where users select objects by flattening their hand and positioning their palm so that it appears to be underneath the object [S1, unofficial].

### Framing Hands
A technique using both hands to define a bounding box around an object of interest, using the thumbs and index fingers [S1, unofficial].

### Icon Wall Interaction
Icons are drawn in the plane of the projection screen to allow both head-tracked and non-headtracked viewers to clearly view them at all times [S2, unofficial]. Interaction is performed by pointing at icons with a virtual laser pointer and clicking a button; check boxes change state on click, and dials are changed by clicking and twisting the hand [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of objects for naive intersection testing; can be optimized with spatial acceleration structures [G].
*   **Memory Complexity:** Depends on the scene representation [G].
*   **Strengths:** Intuitive for 2D-like selection in 3D; effective for stereoscopic displays when adapted to one-eyed cursor [S1, unofficial].
*   **Limitations:** Does not directly extend to 3D displays without adaptation (e.g., one-eyed cursor) [S1, unofficial].
*   **When to Use:** When selecting objects based on their 2D projection is sufficient or when adapting mouse-like interaction to stereoscopic displays [S1, unofficial].
*   **When Not to Use:** When precise 3D spatial selection is required without occlusion ambiguity, or when the user needs to select objects based on 3D proximity rather than 2D projection [S1, unofficial].

## Background
The technique was originally described for desktop environments where users position a mouse cursor over an object's projection on the image plane [S1, unofficial]. It was extended to stereoscopic displays by Ware and Lowther (1997) with the "one-eyed cursor" concept [S1, unofficial]. Occlusion selection variants, such as Head Crusher and Sticky Finger, were explored by Pierce et al. (1997) and Mine et al. (1997) for immersive 3D environments [S1, unofficial]. Icon Wall Interaction was demonstrated in the IEEE Visualization 2004 Contest for collaborative volume data exploration [S2, unofficial].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
[S2] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://vis.computer.org/vis2004contest/brown/, fetched 2026-10-28 (unofficial)
