# Camera Intrinsics Simplification — FOV from Intrinsics, Field of View Calculation, Simplified Camera Intrinsics, Square Pixel Camera Model, get_fov

Also called: Camera Zoom Methods, Dome, FisheyeLens

## Overview
This method provides utilities to manipulate the field of view (FOV) width of a camera model, specifically by adjusting the width of the FOV without changing the camera's physical position [S1]. It addresses the need for dynamic view control in volume rendering and visualization, particularly for dome-based presentations or virtual reality applications [S1]. Unlike standard perspective cameras that might simulate zoom by moving the camera closer to the focus, this approach strictly reduces the angular width of the view, maintaining the camera's location fixed relative to the scene focus [S1].

## How it works
The method exposes specific functions to control the FOV width iteratively or directly [S1]. It is designed to work with lens models that support arbitrary FOV angles, such as fisheye or dome projections [S1].

**Inputs and Outputs:**
- **Inputs:** Camera object, target FOV width (in degrees), or iteration parameters [S1].
- **Outputs:** Updated camera state with modified FOV; flat pixel images reshaped to the target resolution [S1].

**Data Structures:**
The camera object contains a `Lens` property which controls the geometric projection [S1]. For dome/fisheye models, the lens stores the current FOV width [S1].

**Steps:**
1. **Direct Width Change:** Call `set_width(fov_width)` to immediately set the horizontal FOV to `fov_width` degrees [S1].
2. **Zoom:** Call `zoom(fov_width)` to change the FOV width [S1].
3. **Iterative Zoom:** Call `iter_zoom(fov_width)` to iteratively change the width of the FOV [S1].
4. **Image Retrieval:** Retrieve the rendered image. The output is a flat pixel image that must be reshaped to the specified resolution [S1].

**Formulas:**
The relationship between the FOV width and the projection is handled internally by the lens model [S1]. The sources do not provide a specific formula for the dome projection geometry, only that it supports arbitrary FOV [S1].

**Parameters:**
- `fov_width`: The desired horizontal field of view in degrees [S1].
- `disparity`: (For StereoSphericalLens) Controls the difference between the two images for stereo viewing. Default is 3 pixels [S1].

**Edge Cases and Pitfalls:**
- **Zoom Misconception:** Zooming does not move the camera closer to the focus; it only reduces the width of the field of view [S1].
- **Image Reshaping:** The images returned by the dome/fisheye camera are flat pixel images that must be reshaped to the resolution [S1].
- **Arbitrary FOV:** The method is appropriate for viewing an arbitrary field of view, which can exceed 180 degrees (e.g., 194.6 degrees for the Hayden planetarium) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def set_camera_fov(camera, fov_width):
    """Sets the horizontal field of view of the camera."""
    camera.set_width(fov_width)

def zoom_camera(camera, fov_width):
    """Changes the width of the FOV."""
    camera.zoom(fov_width)

def iter_zoom_camera(camera, fov_width):
    """Iteratively changes the width of the FOV."""
    camera.iter_zoom(fov_width)

def render_dome(camera, resolution):
    """Renders a dome/fisheye view and reshapes the output."""
    raw_image = camera.render()
    image = raw_image.reshape(resolution)
    return image
```

## Subtopics

### DSAC Modification
A modification to the DSAC algorithm to support different focal lengths for the image x-axis and y-axis, as the original DSAC supports only a single focal length [S2, unofficial]. Parameters include setting the threshold of inlier number to 5,000 and the threshold of reprojection error to be within 6 pixels [S2, unofficial].

### SphericalLens
Produces a cylindrical-spherical projection suitable for YouTube 360-degree videos [S1].

### StereoSphericalLens
Identical to SphericalLens but produces two images from nearby camera positions for virtual reality movies, displayable in head-tracking devices (e.g., Oculus Rift) or mobile YouTube app with Google Cardboard [S1]. The difference between the two images is controlled by the `disparity` parameter, which defaults to 3 pixels [S1].

### FisheyeLens
Appropriate for viewing an arbitrary field of view, typically used for dome-based presentations [S1]. The Hayden planetarium has a field of view of 194.6 degrees [S1]. Returns flat pixel images that should be reshaped to the resolution [S1].

## Operating characteristics
- **Performance:** Not given in the sources.
- **Strengths:** Allows for viewing an arbitrary field of view, typically used for dome-based presentations [S1]. Zooming does not move the camera closer to the focus; it only reduces the width of the field of view [S1].
- **Limitations:** Returns flat pixel images that should be reshaped to the resolution [S1].
- **When to use:** Dome-based presentations and virtual reality applications [S1].

## Background
The methods described originate from the yt project's 3D Visualization and Volume Rendering documentation [S1]. The DSAC modification is described in the context of ZeroGS: Training 3D Gaussian Splatting from Unposed Images [S2, unofficial].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
