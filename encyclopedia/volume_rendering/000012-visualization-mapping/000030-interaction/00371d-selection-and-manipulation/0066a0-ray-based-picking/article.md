# Ray-based Picking


## Overview
Ray-based picking determines user selection intent by casting a geometric ray from the camera viewpoint or input device into the 3D scene [S1]. It maps 2D screen interactions or 3D hand poses to specific volumetric or geometric entities [G]. It is distinguished from siblings like [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md) by its reliance on precise geometric intersection rather than spatial indexing, and from [Object Manipulation](22032-object-manipulation.md) by its focus on identification rather than transformation [G].

## Shared principles
The core mechanism involves three steps: ray generation, intersection testing, and selection resolution [G].
1. **Ray Generation**: A ray $R(t) = O + tD$ is defined, where $O$ is the origin and $D$ is the direction vector [G].
2. **Intersection Testing**: The ray is tested against scene geometry to find valid intersections [G].
3. **Selection Resolution**: The system identifies the target based on intersection properties [G]. Common strategies include first-hit, opacity threshold, and maximum data value selection [S1].

## Subtopics

### [Image Plane Selection](7252-image-plane-selection.md)
Image plane selection projects 3D objects onto a 2D image plane, where a cursor defines a perpendicular ray to select the first intersected object. It extends desktop mouse interaction to 3D environments by using visual alignment or specific hand configurations as the selection mechanism. Unlike direct 3D cursors that specify X, Y, and Z coordinates explicitly, this method relies on the user's input device visually overlapping the target. Choose it when working with stereoscopic displays or gesture-based input where explicit 3D coordinates are unavailable.

### [3D Cell Picking with Trackball Camera](18645-3d-cell-picking-with-trackball-camera.md)
This method extends VTK's trackball camera to allow 3D coordinate picking via left mouse button click. It maps 2D screen events to 3D world coordinates by querying a `vtkCellPicker` against the default renderer, distinct from image-plane selection which operates strictly in 2D. Choose it when using VTK-based pipelines and needing direct 3D world coordinate extraction from 2D clicks.

### Contextual Picking
A picking method tailored to medical data in DICOM format that uses meta information to deduce intended anatomical parts and matches initial user-specified ray profile samples against the data curve along the viewing ray [S1]. Unlike WYSIWYP, it requires metadata and searches for features in the data rather than in the visible rendering (profile of accumulated opacity) [S1]. Choose it when working with structured medical volumes where anatomical metadata is available.

### Multi-View Ray Intersection Picking
A two-click method where the user clicks on the desired location from two different viewing directions, and the picked position is the (fuzzy) intersection of the two viewing rays [S1]. It requires the desired location to be visible from both viewing directions, whereas WYSIWYP provides picking with only one mouse click from one viewing direction [S1]. Choose it when high precision is required and the target is visible from multiple calibrated viewpoints.

## Background
Reference [24] provides techniques for selecting the maximum data value and opacity threshold-based picking [S1]. Voreen and Avizo use the first-hit approach [S1]. VTK and ParaView employ the opacity threshold method [S1]. Kohlmann et al. employ contextual picking tailored to DICOM metadata to deduce anatomical parts [S1]. Peng et al. propose a two-click method where the picked position is the intersection of two viewing rays [S1]. WYSIWYP improves upon Peng's method by providing picking in renderings of arbitrary data with only one mouse click from one viewing direction [S1]. Unlike techniques targeting real geometric objects, volume picking must handle semi-transparent, occluded data [S1].

## Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_pick(origin, direction, scene, strategy="first_hit"):
    intersections = []
    for obj in scene:
        t = intersect_ray_object(origin, direction, obj)
        if t is not None and t > 0:
            intersections.append((t, obj))
    if not intersections:
        return None
    if strategy == "first_hit":
        return min(intersections, key=lambda x: x[0])[1]
    elif strategy == "opacity_threshold":
        return intersections[0][1]
    elif strategy == "max_data_value":
        return max(intersections, key=lambda x: x[1].max_value())[1]
    return intersections[0][1]

def intersect_ray_object(origin, direction, obj):
    # Standard ray-AABB intersection test [G]
    t_min = max((obj.bbox_min[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf') for i in range(3))
    t_max = min((obj.bbox_max[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf') for i in range(3))
    t_hit = max(t_min)
    if t_hit <= min(t_max) and t_hit > 0:
        return t_hit
    return None
```

## Sources
[S1] WYSIWYP: What You See Is What You Pick, https://doi.org/10.1109/tvcg.2012.292, fetched 2026-11-05
