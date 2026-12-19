# Camera Intrinsics Simplification — FOV from Intrinsics, Field of View Calculation, Simplified Camera Intrinsics, Square Pixel Camera Model, get_fov

Also called: Camera Zoom Methods, Dome, FisheyeLens

## Overview
This method provides utilities to manipulate the field of view (FOV) width of a camera model by adjusting the angular width without changing the camera's physical position [S1]. It addresses dynamic view control in volume rendering, particularly for dome-based presentations and virtual reality applications [S1]. Unlike standard perspective cameras that simulate zoom by moving closer to the focus, this approach strictly reduces the view's angular width while keeping the camera location fixed relative to the scene focus [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A camera object and a target FOV width [S1].
- **Outputs:** An updated camera state and flat pixel images that must be reshaped to the target resolution [S1].

**Data Structures:**
Cameras possess `Lens` objects that control the geometric projection [S1].

**Steps:**
1. Call `set_width()` to immediately change the FOV width [S1].
2. Call `zoom()` to change the FOV width [S1].
3. Call `iter_zoom()` to iteratively change the FOV width [S1].
4. Render the scene to obtain flat pixel images, which must be reshaped to the specified resolution [S1].

**Formulas:**
The sources do not provide explicit formulas for the dome or fisheye projection geometry [S1].

**Parameters:**
The specific parameter names and units for FOV width are not given in the sources [S1]. The `disparity` parameter for stereo variants defaults to 3 pixels [S1].

**Edge Cases and Pitfalls:**
- **Zoom Misconception:** Zooming does not move the camera closer to the focus; it only reduces the width of the field of view [S1].
- **Image Reshaping:** Dome and fisheye outputs are flat pixel images that must be reshaped to the resolution [S1].
- **Arbitrary FOV:** Arbitrary FOV angles are supported, such as 194.6 degrees for the Hayden planetarium [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def set_width(camera, fov_width):
    """Immediately change the width of the FOV."""
    camera.set_width(fov_width)

def zoom(camera, fov_width):
    """Change the width of the FOV."""
    camera.zoom(fov_width)

def iter_zoom(camera, fov_width):
    """Iteratively change the width of the FOV."""
    camera.iter_zoom(fov_width)

def render_and_reshape(camera, resolution):
    """Render the scene and reshape flat pixel images to the target resolution."""
    raw_image = camera.render()
    return raw_image.reshape(resolution)
```

## Subtopics

### DSAC Modification
Modifies the DSAC algorithm to support different focal lengths for the x and y axes, unlike the original single-focal-length version [S2, unofficial]. Used for camera pose registration with a reprojection error threshold within 6 pixels [S2, unofficial].

### SphericalLens
Produces a cylindrical-spherical projection suitable for YouTube 360-degree videos [S1].

### StereoSphericalLens
Identical to SphericalLens but renders two images from nearby camera positions for VR head-tracking devices or mobile cardboard viewers [S1]. Chosen when stereo disparity is needed, controlled by the `disparity` parameter (default 3 pixels) [S1].

### FisheyeLens
Appropriate for arbitrary FOV viewing, typically used for dome-based presentations [S1]. Chosen when wide or extreme angles are required, such as the 194.6-degree FOV of the Hayden planetarium [S1]. Outputs flat pixel images requiring reshaping [S1].

## Operating characteristics
- **Performance:** Not given in the sources [S1].
- **Strengths:** Supports arbitrary FOV angles for dome presentations and maintains a fixed camera position during zoom operations [S1].
- **Limitations:** Requires manual reshaping of flat pixel outputs to the target resolution [S1].
- **When to use:** Dome-based presentations and virtual reality applications [S1].

## Background
The methods originate from the yt project's 3D Visualization and Volume Rendering documentation [S1]. The DSAC modification is described in the context of the ZeroGS training pipeline [S2, unofficial].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
