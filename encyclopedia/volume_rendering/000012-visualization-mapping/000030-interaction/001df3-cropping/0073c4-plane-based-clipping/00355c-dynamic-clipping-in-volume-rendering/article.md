# Dynamic Clipping in Volume Rendering

Also called: Clipping in Volume Rendering, Dynamic Clipping Planes Setup

## Overview
Dynamic Clipping in Volume Rendering allows users to visualize the interior of a volume dataset by interactively resizing its bounding box via controller movement or widget manipulation [S1][S3, unofficial]. It solves the problem of isolating specific regions of interest within large 3D datasets without requiring the user to physically move inside the volume [S1][S4, unofficial]. Unlike static cropping masks, this method constructs a dynamic volume (typically up to 6 axis-aligned planes) that can be adjusted in real-time, functioning as a simple Constructive Solid Geometry (CSG) expression [S1][S3, unofficial]. It sets itself apart from siblings like [Axis Threshold Clipping](11577-axis-threshold-clipping.md) by operating on 3D volume primitives rather than projected 2D footprints, and from [Clipping Volumes](13345-clipping-volumes.md) by providing an interactive widget-based interface for real-time adjustment [S3, unofficial].

## How it works
The method restricts volume rendering to a specific region of interest using six clipping planes (X min/max, Y min/max, Z min/max) derived from user interaction with a cropping widget [S3, unofficial]. The implementation involves transforming these index-space bounds into world-space plane equations and applying them to the volume mapper.

### Inputs and Outputs
*   **Inputs**:
    *   Volume dataset (e.g., `vtkImageData`) with an index-to-world transformation matrix [S3, unofficial].
    *   User interaction input (e.g., VR controller position, mouse drag) defining the desired bounding box [S1][S4, unofficial].
    *   Optional: A geometry representing an irregular region of interest (ROI) for non-axis-aligned cropping [S6, unofficial].
*   **Outputs**:
    *   A rendered image where voxels outside the defined clipping volume are suppressed (transparent) [S1][S3, unofficial].

### Data Structures
*   **Clipping Planes**: Represented as a set of 6 planes. Each plane is defined by a normal vector $\mathbf{n}$ and an origin point $\mathbf{o}$ [S3, unofficial].
*   **Index-to-World Transform**: A $4 \times 4$ matrix (or quaternion for rotation) mapping voxel indices $(i, j, k)$ to world coordinates $(x, y, z)$ [S3, unofficial].
*   **Cropping State**: Stores the current bounds $[i_{min}, i_{max}, j_{min}, j_{max}, k_{min}, k_{max}]$ in index space [S3, unofficial].

### Steps
1.  **Initialize Rendering Pipeline**:
    *   Create the volume mapper and volume actor [S3, unofficial].
    *   Set sample distance (e.g., `1.0`) and interpolation type (e.g., linear) [S2, S3, unofficial].
    *   Configure transfer functions (color and opacity) [S2, S3, unofficial].
    *   Example parameters:
        *   Color Transfer Function: Points at `(0, 85/255, 0, 0)`, `(95, 0.9765, 0.9647, 0.9333)`, `(225, 0, 0.6, 0.2)`, `(255, 1, 0, 0)` [S2, S3, unofficial].
        *   Opacity Transfer Function: Points at `(0.0, 0.0)`, `(255.0, 1.0)` [S2, S3, unofficial].
        *   Shading: Diffuse `0.7`, Ambient `0.2`, Specular `0.3`, Specular Power `8.0` [S2, S3, unofficial].

2.  **Define Clipping Bounds**:
    *   **Interactive Widget Method**:
        *   Register an image cropping widget with the widget manager [S3, unofficial].
        *   On user interaction (e.g., pressing a VR controller button and moving the arm, or dragging a widget handle), update the widget state to reflect new index-space bounds $[i_{min}, i_{max}, j_{min}, j_{max}, k_{min}, k_{max}]$ [S1][S3, unofficial].
    *   **Programmatic Method**:
        *   Set `clip_min` and `clip_max` arrays (e.g., `[0.0, 0.0, 0.0]` and `[1.0, 1.0, 1.0]` in normalized coordinates) [S4, unofficial].

3.  **Transform Bounds to World-Space Planes**:
    *   Retrieve the rotation component from the image's index-to-world transformation matrix [S3, unofficial].
    *   For each axis, define the origin and normal in index space:
        *   Min planes: Origin at `indexToWorld([iMin, jMin, kMin])`, Normal pointing in negative axis direction.
        *   Max planes: Origin at `indexToWorld([iMax, jMax, kMax])`, Normal pointing in positive axis direction.
    *   Transform the axis-aligned normals to world space using the rotation matrix [S3, unofficial].
    *   Construct 6 `vtkPlane` objects (or equivalent) with the transformed normals and origins [S3, unofficial].

4.  **Apply Clipping Planes to Mapper**:
    *   Remove any existing clipping planes from the volume mapper [S3, unofficial].
    *   Add the 6 new world-space clipping planes to the mapper [S3, unofficial].
    *   Mark the mapper as modified to trigger a pipeline update [S3, unofficial].

5.  **Alternative: Voxel Value Masking (for Irregular Shapes)**:
    *   If the clipping region is concave or irregular, geometric clipping may be insufficient [S6, unofficial].
    *   Generate a geometry representing the ROI [S6, unofficial].
    *   For every voxel in the volume data stack, test if its spatial position belongs to the geometry [S6, unofficial].
    *   If a voxel belongs to the geometry (to be cropped out), modify its value to a "background" color (assumed transparent) [S6, unofficial].
    *   Pack the updated voxel values into a new texture and push it to the shaders [S6, unofficial].
    *   Perform regular volume rendering on the modified texture [S6, unofficial].

6.  **Alternative: Hardware-Accelerated Image-Space Clipping**:
    *   Position hardware clip planes such that only non-contributing particles are discarded by the rasterizer [S5, unofficial].
    *   In the fragment program, during density computation, check if the sampling position $\mathbf{p}$ is outside the cut planes [S5, unofficial].
    *   If $\mathbf{p}$ is outside the cut planes, set the computed density to zero [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_dynamic_clipping(volume_mapper, image_data, widget_state):
    """
    Applies dynamic clipping planes to a volume mapper based on widget state.
    
    Args:
        volume_mapper: The volume rendering mapper object.
        image_data: The volume dataset with index-to-world transform.
        widget_state: Object containing current cropping planes in index space.
    """
    # 1. Get index-space bounds from widget
    # Returns [iMin, iMax, jMin, jMax, kMin, kMax]
    ijk_bounds = widget_state.get_cropping_planes()
    
    # 2. Get rotation from index-to-world transform
    # Assuming image_data has a method to get the 4x4 transform matrix
    transform_matrix = image_data.get_index_to_world_matrix()
    rotation_quat = get_rotation_quaternion(transform_matrix)
    
    # Helper to rotate a vector
    def rotate_vector(vec):
        return transform_quat_vector(vec, rotation_quat)
    
    # 3. Define origins in world space
    # Origin for min planes
    origin_min = image_data.index_to_world([ijk_bounds[0], ijk_bounds[2], ijk_bounds[4]])
    # Origin for max planes
    origin_max = image_data.index_to_world([ijk_bounds[1], ijk_bounds[3], ijk_bounds[5]])
    
    # 4. Construct 6 planes
    planes = []
    
    # X min: Normal points in -X direction
    planes.append(create_plane(normal=rotate_vector([-1, 0, 0]), origin=origin_min))
    # X max: Normal points in +X direction
    planes.append(create_plane(normal=rotate_vector([1, 0, 0]), origin=origin_max))
    
    # Y min: Normal points in -Y direction
    planes.append(create_plane(normal=rotate_vector([0, -1, 0]), origin=origin_min))
    # Y max: Normal points in +Y direction
    planes.append(create_plane(normal=rotate_vector([0, 1, 0]), origin=origin_max))
    
    # Z min: Normal points in -Z direction
    planes.append(create_plane(normal=rotate_vector([0, 0, -1]), origin=origin_min))
    # Z max: Normal points in +Z direction
    planes.append(create_plane(normal=rotate_vector([0, 0, 1]), origin=origin_max))
    
    # 5. Apply to mapper
    volume_mapper.remove_all_clipping_planes()
    for plane in planes:
        volume_mapper.add_clipping_plane(plane)
    
    # 6. Trigger update
    volume_mapper.modified()

def apply_voxel_masking_cropping(volume_data, roi_geometry):
    """
    Alternative method for irregular cropping by modifying voxel values.
    
    Args:
        volume_data: Array of voxel values.
        roi_geometry: Geometry defining the region to crop out.
    """
    # 1. Create a copy of the volume data
    new_volume_data = copy(volume_data)
    
    # 2. Iterate over all voxels
    for voxel in volume_data:
        # 3. Test if voxel position is inside ROI geometry
        if is_inside_geometry(voxel.position, roi_geometry):
            # 4. Set value to background (transparent)
            new_volume_data[voxel.index] = BACKGROUND_VALUE
            
    # 5. Push new texture to shader
    upload_texture(new_volume_data)
```

### Parameters
*   **Sample Distance**: Controls the step size between samples along the ray. Default/Example: `1.0` [S2, S3, unofficial].
*   **Clip Min/Max**: Numpy arrays representing the minimum and maximum corners of the volume clipping box in index or normalized space. Example: `[0.0, 0.0, 0.0]` and `[1.0, 1.0, 1.0]` [S4, unofficial].
*   **Transfer Function Points**:
    *   Color: `(0, 85/255, 0, 0)`, `(95, 0.9765, 0.9647, 0.9333)`, `(225, 0, 0.6, 0.2)`, `(255, 1, 0, 0)` [S2, S3, unofficial].
    *   Opacity: `(0.0, 0.0)`, `(255.0, 1.0)` [S2, S3, unofficial].

### Edge Cases and Pitfalls
*   **Sharpness of Cuts**: Using hardware clip planes alone can result in no sharp cuts because the kernel is evaluated for the complete particle footprints, and the missing contribution of clipped particles leads to wrong density results [S5, unofficial]. To achieve correct volumetric clipping, the clipping check should be performed in the fragment program during density computation, setting density to zero if the sampling position is outside the cut planes [S5, unofficial].
*   **Performance**: Voxel value masking is slower compared to double-pass methods, with a delay of 2-3 seconds considered acceptable [S6, unofficial].
*   **Coordinate Systems**: Ensure correct transformation from index space to world space, especially when the volume is rotated [S3, unofficial].

## Subtopics

### [Axis Threshold Clipping](11577-axis-threshold-clipping.md)
Axis Threshold Clipping is a culling technique for 3D Gaussian Splatting that discards Gaussians whose projected screenspace bounding quad exceeds a maximum axis length threshold $\tau_\lambda$. It solves the performance bottleneck on mobile hardware where Gaussians with means outside the view frustum but large splat sizes inside the frustum are unnecessarily processed. It differs from general volume clipping methods like [Clipping Volumes](13345-clipping-volumes.md) by operating on the projected 2D footprint of splats rather than 3D volume primitives, and from [Interactive Box Clipping](17032-interactive-box-clipping.md) by using a single scalar threshold on the quad dimensions rather than arbitrary plane intersections [G].

### [Clipping Volumes](13345-clipping-volumes.md)
Clipping volumes restrict rendering to a specific region of space defined by a set of planar half-spaces, allowing internal structures to be revealed by discarding geometry outside the defined volume. Unlike static cropping masks, this method constructs a dynamic volume (up to 6 planes) that can be combined via intersection or union logic, functioning as a simple Constructive Solid Geometry (CSG) expression.

### [Integrated Rendering Environment for Volume Clipping and Measurement](16921-integrated-rendering-environment-for-volume-clipping-and-mea.md)
This method provides a rendering framework that integrates 3D widgets with volume clipping and volume rendering to enable immersive exploration and quantitative measurement (area, distance, angle) of 3D medical images. It solves the problem that standard volume rendering algorithms (ray casting, splatting, shear warp) produce only a 2D projection image without intermediate depth information, making it difficult to correctly display clipping planes and widgets in 3D space alongside the volume. It sets itself apart from siblings like [Axis Threshold Clipping](11577-axis-threshold-clipping.md) and [Clipping Volumes](13345-clipping-volumes.md) by explicitly reconstructing depth information from the 2D projection to allow correct occlusion handling between the rendered volume and interactive 3D widgets.

### [Interactive Box Clipping](17032-interactive-box-clipping.md)
Interactive Box Clipping is a method for dynamically restricting volume rendering to a specific 3D region using a manipulable bounding box widget. It solves the problem of isolating anatomical or structural features within a large volume dataset by generating six clipping planes from the widget's geometry and applying them to the volume mapper in real-time. It differs from [Axis Threshold Clipping](11577-axis-threshold-clipping.md) by allowing arbitrary orientation and position of the clipping region, and from [Clipping Volumes](13345-clipping-volumes.md) by providing a direct, interactive widget-based interface rather than static parameter adjustment.

### Hardware-Accelerated Volumetric Clipping in Image-Space Ray Casting
This variant uses hardware clip planes to discard non-contributing particles early in the rasterization pipeline, but performs the final density check in the fragment program to ensure correct volumetric clipping [S5, unofficial]. It differs from standard geometric clipping by addressing the issue of incomplete particle footprints leading to density errors [S5, unofficial].

### Voxel Value Masking for Scissors Cropping
This technique crops volume rendering to irregular or concave shapes by modifying the input voxel data (texture) before rendering, rather than using geometric clipping or double-pass rendering [S6, unofficial]. It is more robust than double-pass methods with irregular mesh shapes but is slower, with a 2-3 second delay considered acceptable [S6, unofficial].

## Operating characteristics
*   **Time Complexity**: Real-time for axis-aligned clipping using hardware-accelerated planes or mapper-level clipping [S3, unofficial]. Slower (2-3 seconds) for voxel value masking due to CPU-side voxel processing [S6, unofficial].
*   **Memory Complexity**: Depends on the volume dataset size. Voxel masking requires a copy of the volume data or a modified texture [S6, unofficial].
*   **Strengths**: Intuitive interaction for revealing interior structures [S1]. Supports both axis-aligned and irregular shapes (via masking) [S6, unofficial].
*   **Limitations**: Hardware clipping alone may produce incorrect density results if not handled in the fragment shader [S5, unofficial]. Voxel masking is not real-time [S6, unofficial].
*   **When to Use**: When users need to inspect the interior of a volume dataset in VR or interactive environments [S1]. When irregular clipping shapes are required [S6, unofficial].
*   **When Not to Use**: When real-time performance is critical and the clipping region is complex (use geometric clipping instead of masking) [S6, unofficial].

## Background
Dynamic clipping in volume rendering originated from the need to inspect complex volume datasets in immersive environments without requiring the user to be inside the volume [S1]. It has been implemented in various frameworks, including VTK.js for web-based visualization [S3, unofficial] and VR environments using HTC Vive controllers [S1]. The method has evolved to support both axis-aligned bounding boxes and more complex irregular shapes through techniques like voxel masking [S6, unofficial].

## Sources
[S1] Rendering and Interacting With Volume Models in Immersive Environments, https://doi.org/10.2312/ceig.20181153, fetched 2026-10-26
[S2] SuhailaAhmed/Volume-Rendering, https://github.com/SuhailaAhmed/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S3] osama51/VTK-Volume-Rendering, https://github.com/osama51/VTK-Volume-Rendering, fetched 2026-10-27 (unofficial)
[S4] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
[S5] Interactive Image-Space Volume Visualization for Dynamic Particle Simulations, https://openalex.org/W2284871597, fetched 2026-10-30 (unofficial)
[S6] [feature] Volume rendering scissors cropping, https://github.com/FNNDSC/ami/issues/218, fetched 2026-10-26 (unofficial)
