# IDVR-Compositing

Also called: Importance-Driven Volume Rendering Compositing

## Overview
IDVR-Compositing is a post-local compositing step that assigns a view-dependent sparseness value to each object along a ray to modulate its visual prominence before global blending [S1, unofficial]. It solves the problem of displaying multiple objects with different importance levels by making occluded or less important objects sparse (transparent) while keeping important ones dense (visible) [S1, unofficial]. Unlike standard compositing which treats all samples equally, IDVR-Compositing modifies the color and opacity values based on an object's importance and its occlusion status within the image footprint [S1, unofficial]. Builds on [Reconstruction and Compositing Techniques](4646-reconstruction-and-compositing-techniques.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of local compositing results (color and opacity per object along a ray), importance values for each object, and a pre-computed image footprint for the current view direction [S1, unofficial].
*   **Output:** Modified color and opacity values ready for global compositing [S1, unofficial].

**Data Structures:**
*   **Footprint:** A data structure mapping image pixels to occlusion and visibility information for the current view direction [S1, unofficial]. This must be recalculated whenever the view direction changes [S1, unofficial].
*   **Sparseness:** A scalar $s \in [0, 1]$ assigned to each object per ray [S1, unofficial]. $s=1$ means the object is almost completely transparent; $s=0$ means it is completely visible [S1, unofficial]. Sparseness is loosely defined in terms of how much screen estate the object's display occupies [S1, unofficial].

**Steps:**
1.  **Create Footprint:** Generate a footprint of the image for the current view direction by determining which objects intersect each ray and their relative positions [S1, unofficial].
2.  **Assign Sparseness:** For each ray, assign a sparseness value to each object based on its importance and occlusion status within the footprint [S1, unofficial]. If an object is occluded by higher-importance objects, its sparseness increases; if it is unoccluded or has the highest importance, its sparseness decreases [S1, unofficial].
3.  **Modulate Values:** Modify the local compositing results by applying the sparseness value to the object's color and opacity contributions [S1, unofficial]. The exact modulation formula is not specified in the sources [S1, unofficial].
4.  **Global Compositing:** Blend the modified color and opacity values using the standard front-to-back compositing equation to produce the final image [S1, unofficial].

**Parameters:**
*   **Sparseness ($s$):** A value between $0$ and $1$ [S1, unofficial].
*   **Importance ($I$):** A scalar representing the visual priority of an object. Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def idvr_compositing(ray_objects, footprint, view_direction):
    """
    IDVR-Compositing step.
    ray_objects: list of dicts with 'id', 'importance', 'color', 'opacity'.
    footprint: data structure providing occlusion info for view_direction.
    view_direction: vec3, current camera view direction.
    Returns: list of dicts with modified 'color' and 'opacity'.
    """
    # Step 1: Create Footprint
    # The footprint must be recalculated whenever the view direction changes [S1, unofficial].
    # The sources do not specify the footprint creation algorithm.
    occlusion_map = {}

    modified_objects = []
    for obj in ray_objects:
        # Step 2: Assign Sparseness
        # Sparseness depends on importance and occlusion within the footprint [S1, unofficial].
        # The sources do not specify the exact sparseness assignment algorithm.
        sparseness = 0.5

        # Step 3: Modulate Values
        # Modify color and opacity based on sparseness [S1, unofficial].
        # The sources do not specify the exact modulation formula.
        alpha_prime = obj['opacity'] * (1.0 - sparseness)
        color_prime = obj['color'] * (1.0 - sparseness)

        modified_objects.append({
            'id': obj['id'],
            'color': color_prime,
            'opacity': alpha_prime
        })
    return modified_objects
```

## Subtopics

### Maximum Importance Projection (MImP)
A simple and fast approach to assigning sparseness values [S1, unofficial]. It is similar to Maximum Intensity Projection [S1, unofficial]. Along a ray, the object with the maximum importance value gets the lowest sparseness value ($0$), so it is displayed in the most dense way [S1, unofficial]. All other objects get the highest sparseness value ($1$), making them transparent or unrendered [S1, unofficial]. A disadvantage is that it can result in only a cylindrical countersink at the position of the most important object, obscuring surrounding details [S1, unofficial].

### Visibility Preserving Importance Compositing
A method that guarantees constant visibility of a focus object regardless of the thickness of the context volume part in front of it [S2]. It ensures a constant fraction of visual information for the focus object [S2]. The desired sparseness for the context object in front of the focus is denoted as $S_o$ [S2]. The context part in front of the focus is rendered separately using two-level volume rendering [S2]. All ray opacities of the occluding part are summed to compute the average per-ray opacity $\alpha_{avg}$ [S2]. The original accumulated opacity value is corrected such that the average per-ray opacity equals $S_o$ using the formula:
$$
\alpha_{accum\_new}(x) = \alpha_{accum}(x) \cdot \frac{S_o}{\alpha_{avg}}
$$
where $\alpha_{accum\_new}$ is the modified accumulated opacity, $\alpha_{accum}$ is the original density value, $S_o$ is the level of sparseness value of the context object, and $\alpha_{avg}$ is the average accumulated opacity value of the suppressed context part [S2]. Finally, a combination of both context parts takes place in the global compositing step [S2].

## Operating characteristics
*   **Time Complexity:** Depends on footprint creation and sparseness assignment [S1, unofficial]. MImP is described as very simple and fast [S1, unofficial]. VPImC requires separate rendering of the occluding part [S2].
*   **Memory Complexity:** Requires storage for the footprint and per-ray sparseness values [S1, unofficial].
*   **Strengths:** Enables view-dependent importance visualization, suppressing less important or occluded objects while preserving important ones [S1, unofficial]. VPImC ensures constant focus object visibility regardless of context thickness [S2].
*   **Limitations:** MImP can result in a cylindrical countersink at the most important object's position [S1, unofficial]. Footprint must be recalculated for every view direction change [S1, unofficial]. The exact modulation of color and opacity by sparseness is not fully specified [S1, unofficial].

## Background
IDVR-Compositing was introduced in the context of Importance-Driven Volume Rendering (IDVR) [S1, unofficial]. The concept of assigning sparseness values to objects based on importance and occlusion was developed to enhance feature visibility in volume visualization [S2].

## Sources
[S1] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
[S2] Importance-Driven Feature Enhancement in Volume Visualization, https://doi.org/10.1109/tvcg.2005.62, fetched 2026-11-05
