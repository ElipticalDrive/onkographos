# Tangible Volume Slicing (Tablet Plane)

Also called: Tablet-based slicing

## Overview
Tangible Volume Slicing (Tablet Plane) is a technique where a physical tablet acts as a tangible planar object that defines a slice plane through a volumetric dataset [S1]. It solves the problem of intuitively navigating and visualizing internal structures by allowing the user to directly manipulate the slice geometry in 3D space using the tablet's tracked pose [S1]. It sets itself apart from standard texture slicing by using the physical tablet itself as the direct control for the slice plane's pose, with results visible in real-time through a handheld window [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (scalar field), the real-time 6-DoF pose (position and orientation) of the physical tablet relative to the virtual reference object representing the data, and the pose of the handheld viewing window [S1].
*   **Output:** A real-time rendered 2D image of the slice intersecting the volume, displayed within the handheld window [S1].

**Data Structures:**
*   **Tablet Pose:** The position and orientation of the physical tablet in the global coordinate system [S1].
*   **Reference Object Pose:** The position and orientation of the volumetric dataset in the global coordinate system [S1].
*   **Slice Plane:** Defined by the tablet's local coordinate system, specifically its planar surface normal and origin [S1].

**Steps:**
1.  **Positioning:** Position the physical tablet and the virtual reference object relative to each other in 3D space [S1].
2.  **Compute Slice Plane:** Determine the slice plane equation based on the tablet's current tracked pose [S1].
3.  **Render Slice:** Intersect the computed slice plane with the volumetric dataset to extract the slice data and render it in real-time through the handheld window [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations [G]: trilinear_sample, transform_to_screen, rasterize, empty_2d_array

def render_tangible_slice(tablet_pose, ref_object_pose, volume_data, window_pose):
    # Step 1 & 2: Compute slice plane from tablet pose relative to data
    # Transform tablet pose into reference object's local coordinate system
    local_tablet_pose = ref_object_pose.inverse() @ tablet_pose
    # Extract plane parameters: origin and normal from local tablet pose
    slice_origin = local_tablet_pose[:3, 3]
    slice_normal = local_tablet_pose[:3, 2]
    local_x_axis = local_tablet_pose[:3, 0]
    local_y_axis = local_tablet_pose[:3, 1]

    # Step 3: Render slice
    slice_data = extract_slice_from_volume(volume_data, slice_origin, slice_normal, local_x_axis, local_y_axis)
    image = render_to_window(slice_data, window_pose)
    return image

def extract_slice_from_volume(volume, origin, normal, x_axis, y_axis):
    # [G] Standard slice extraction: define 2D grid aligned with tablet plane
    width, height = volume.resolution_x, volume.resolution_y
    grid = empty_2d_array(width, height)
    for y in range(height):
        for x in range(width):
            # [G] Map 2D pixel to 3D point on slice plane
            u = (x / width) * 2.0 - 1.0
            v = (y / height) * 2.0 - 1.0
            point_3d = origin + u * x_axis + v * y_axis
            # [G] Sample volume using trilinear interpolation
            grid[y, x] = trilinear_sample(volume, point_3d)
    return grid

def render_to_window(slice_data, window_pose):
    # [G] Standard rendering: transform slice to screen space and rasterize
    screen_coords = transform_to_screen(slice_data, window_pose)
    image = rasterize(screen_coords)
    return image
```

**Parameters:**
*   **Update Rate:** Real-time [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision in pose transformation may cause slice drift; use double-precision for tracking matrices [G].
*   **Boundaries:** Tablet pose outside the reference object's bounding box yields empty slices; clamp or handle gracefully [G].

## Subtopics

### Tangible Volume Slicing (Stylus Blade)
A technique where a virtual 'blade' is attached to the stylus to define a slice plane through the data volume, allowing the user to slice virtual data with a physical tool [S1]. It sets itself apart from the Tablet Plane variant by using a stylus instead of a tablet, offering a tool-based interaction metaphor [S1]. Steps: Attach a virtual blade geometry to the stylus's tracked pose; update the slice in real-time as the stylus moves; render the slice to give the impression of effectively slicing the virtual data with the physical tool [S1].

## Operating characteristics
*   **Time Complexity:** Real-time rendering is required [S1].
*   **Strengths:** Intuitive physical manipulation of the slice plane; direct mapping between user action and visual result [S1].

## Background
Originated from the work of Issartel et al. in 2014, presented in the paper "A portable interface for tangible exploration of volumetric data" [S1]. The technique was developed to bring new possibilities for creating and manipulating slice planes through the combination of a tablet and tangible objects [S1]. It is used in the context of portable interfaces for tangible exploration of volumetric data [S1].

## Sources
[S1] A portable interface for tangible exploration of volumetric data, https://doi.org/10.1145/2671015.2671130, fetched 2026-10-29
