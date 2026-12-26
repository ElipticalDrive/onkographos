# Four-View Hologram Compositor

Also called: FourViewCompositor, Pepper's Ghost volumetric display rendering

## Overview
The Four-View Hologram Compositor is a rendering technique that projects four synchronized perspective views of a 3D scene onto a four-sided acrylic pyramid to create a floating volumetric image via the Pepper's Ghost illusion [S1, unofficial]. It differs from lenticular or light-field systems by using physical reflection parity rather than angular sampling, requiring independent rotation and mirroring of each view to match the geometry of the pyramid's reflective surfaces [S1, unofficial].

## How it works
The method generates four perspective views from cameras arranged in a circle around the scene center, renders them to separate texture targets, and composites them onto a single screen using textured quads with specific transformations to align with the physical pyramid [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: A 3D scene graph (objects, lights), camera parameters (elevation, FOV), and calibration data (pyramid scale, global rotation, per-view scale, rotation, and position offsets) [S1, unofficial].
*   **Outputs**: A single 2D bitmap displayed on a screen, which serves as the light source for the holographic pyramid [S1, unofficial].

### Data Structures
The implementation uses the following structures [S1, unofficial]:

1.  **ViewSlot**: Represents one of the four views [S1, unofficial].
    *   `name`: Enum `ViewName` ('front', 'right', 'back', 'left') [S1, unofficial].
    *   `camera`: A `PerspectiveCamera` instance [S1, unofficial].
    *   `target`: A `WebGLRenderTarget` with `RGBAFormat`, `LinearFilter`, and a depth buffer [S1, unofficial].
    *   `quad`: A `Mesh` using `PlaneGeometry` [S1, unofficial].
    *   `material`: A `MeshBasicMaterial` with `AdditiveBlending`, `transparent: true`, `depthTest: false`, and `depthWrite: false` [S1, unofficial].

2.  **VIEW_LAYOUT**: A constant mapping view names to their geometric properties [S1, unofficial]:
    *   `front`: azimuth $0$, dir $[0, -1]$
    *   `right`: azimuth $\pi/2$, dir $[1, 0]$
    *   `back`: azimuth $\pi$, dir $[0, 1]$
    *   `left`: azimuth $-\pi/2$, dir $[-1, 0]$

### Parameters
*   `elevation`: Camera elevation angle above the object in degrees. Default: $12^\circ$ [S1, unofficial].
*   `fov`: Field of view for the perspective cameras in degrees. Default: $42^\circ$ [S1, unofficial].
*   `pyramid.scale`: Global scaling factor for the pyramid geometry [S1, unofficial].
*   `view.scale`: Per-view scaling factor [S1, unofficial].
*   `view.rotation`: Per-view rotation offset [S1, unofficial].
*   `mirrorX`, `mirrorY`: Boolean flags for texture mirroring [S1, unofficial].

### Steps

1.  **Initialize Cameras and Targets**: Create four `PerspectiveCamera` instances and four `WebGLRenderTarget` instances [S1, unofficial]. Configure targets with `RGBAFormat`, `LinearFilter`, and depth buffers [S1, unofficial].
2.  **Position Cameras**: For each view in `VIEW_LAYOUT`:
    *   Calculate horizontal distance: $d_{\text{horiz}} = \cos(\text{elevation}) \times \text{distance}$ [S1, unofficial].
    *   Calculate vertical height: $d_{\text{vert}} = \sin(\text{elevation}) \times \text{distance}$ [S1, unofficial].
    *   Set camera position:
        $$
        \begin{aligned}
        x &= \sin(\text{azimuth}) \times d_{\text{horiz}} \\
        y &= d_{\text{vert}} \\
        z &= \cos(\text{azimuth}) \times d_{\text{horiz}}
        \end{aligned}
        $$
    *   Call `lookAt(target)` and `updateProjectionMatrix()` [S1, unofficial].
3.  **Create Composite Quads**: For each view, create a `Mesh` with `PlaneGeometry` and `MeshBasicMaterial` (AdditiveBlending, transparent, no depth test/write) [S1, unofficial]. These quads will display the rendered views [S1, unofficial].
4.  **Render Views**: For each frame:
    *   For each `ViewSlot`:
        *   Set the renderer's render target to the slot's `target` [S1, unofficial].
        *   Clear the renderer [S1, unofficial].
        *   Render the scene using the slot's `camera` [S1, unofficial].
    *   Set the renderer's render target back to the screen (previous target) [S1, unofficial].
    *   Clear the renderer [S1, unofficial].
    *   Render the `compositeScene` (containing the four quads) using an orthographic `compositeCamera` [S1, unofficial].
5.  **Calibrate Composite Quads**: Apply calibration to each quad's position, scale, rotation, and texture mirroring [S1, unofficial]:
    *   Calculate base size: $s_{\text{base}} = \min(\text{width}, \text{height}) / 2$ [S1, unofficial].
    *   Calculate global rotation from calibration data [S1, unofficial].
    *   For each slot:
        *   Rotate the view direction vector by the global rotation [S1, unofficial].
        *   Scale by $s_{\text{base}} \times \text{pyramid.scale} \times \text{view.scale}$ [S1, unofficial].
        *   Add position offsets to determine quad position [S1, unofficial].
        *   Set quad scale to $(s, s, 1)$ where $s$ is the calculated size [S1, unofficial].
        *   Set quad rotation.z to $\text{globalRot} + \text{view.rotation}$ [S1, unofficial].
        *   Apply texture mirroring:
            *   Set `tex.repeat` to $(-1, 1)$ or $(1, -1)$ based on `mirrorX`/`mirrorY` flags [S1, unofficial].
            *   Set `tex.offset` to $(1, 0)$ or $(0, 1)$ to compensate for the repeat flip [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PI = math.pi
VIEW_LAYOUT = {
    'front': {'azimuth': 0.0, 'dir': (0.0, -1.0)},
    'right': {'azimuth': PI / 2.0, 'dir': (1.0, 0.0)},
    'back': {'azimuth': PI, 'dir': (0.0, 1.0)},
    'left': {'azimuth': -PI / 2.0, 'dir': (-1.0, 0.0)}
}

def init_system(width, height, distance, elevation_deg, fov_deg):
    cameras = []
    targets = []
    quads = []
    for name, layout in VIEW_LAYOUT.items():
        # Create camera and target
        cam = {'fov': fov_deg, 'position': (0.0, 0.0, 0.0)}
        target = {'width': width, 'height': height, 'format': 'RGBA'}
        quad = {'position': (0.0, 0.0, 0.0), 'scale': (1.0, 1.0, 1.0), 'rotation_z': 0.0,
                'tex_repeat': (1.0, 1.0), 'tex_offset': (0.0, 0.0)}

        # Position camera
        elev_rad = math.radians(elevation_deg)
        d_horiz = math.cos(elev_rad) * distance
        d_vert = math.sin(elev_rad) * distance
        az = layout['azimuth']
        cam['position'] = (math.sin(az) * d_horiz, d_vert, math.cos(az) * d_horiz)
        # lookAt(target) and updateProjectionMatrix() are standard camera ops

        cameras.append(cam)
        targets.append(target)
        quads.append(quad)
    return cameras, targets, quads

def render_frame(scene, cameras, targets, quads, calibration, width, height):
    # 1. Render four views
    for i in range(4):
        # Set render target to targets[i], clear framebuffer, render scene with cameras[i]
        pass

    # 2. Composite
    # Set render target to screen, clear framebuffer
    base_size = min(width, height) / 2.0
    global_rot = calibration['global_rotation']

    for i in range(4):
        view_cal = calibration['views'][i]
        layout = VIEW_LAYOUT[view_cal['name']]

        # Rotate view direction vector by global rotation
        dir_vec = layout['dir']
        cos_r = math.cos(global_rot)
        sin_r = math.sin(global_rot)
        rotated_dir = (dir_vec[0] * cos_r - dir_vec[1] * sin_r,
                       dir_vec[0] * sin_r + dir_vec[1] * cos_r)

        # Scale and offset
        scale_factor = base_size * calibration['pyramid_scale'] * view_cal['scale']
        pos = (rotated_dir[0] * scale_factor + view_cal['offset'][0],
               rotated_dir[1] * scale_factor + view_cal['offset'][1], 0.0)

        quads[i]['position'] = pos
        quads[i]['scale'] = (scale_factor, scale_factor, 1.0)
        quads[i]['rotation_z'] = global_rot + view_cal['rotation']

        # Apply texture mirroring
        if view_cal['mirrorX']:
            quads[i]['tex_repeat'] = (-1.0, quads[i]['tex_repeat'][1])
            quads[i]['tex_offset'] = (1.0, quads[i]['tex_offset'][1])
        else:
            quads[i]['tex_repeat'] = (1.0, quads[i]['tex_repeat'][1])
            quads[i]['tex_offset'] = (0.0, quads[i]['tex_offset'][1])

        if view_cal['mirrorY']:
            quads[i]['tex_repeat'] = (quads[i]['tex_repeat'][0], -1.0)
            quads[i]['tex_offset'] = (quads[i]['tex_offset'][0], 1.0)
        else:
            quads[i]['tex_repeat'] = (quads[i]['tex_repeat'][0], 1.0)
            quads[i]['tex_offset'] = (quads[i]['tex_offset'][0], 0.0)

    # Render composite scene with orthographic camera
    pass
```

### Edge Cases and Pitfalls
*   **Opaque Quads**: Using opaque quads for compositing causes the last drawn view to paint black corners over adjacent views, creating visible rectangular bites [S1, unofficial]. This is solved by using `AdditiveBlending`, as the scene renders emissive marks on black, and black adds nothing, allowing overlapping corners to contribute zero [S1, unofficial].
*   **Mirroring vs. Culling**: Mirroring via negative scale breaks backface culling [S1, unofficial]. Therefore, texture mirroring is achieved via `tex.repeat` and `tex.offset` rather than mesh scaling [S1, unofficial].
*   **Scissor Passes**: Scissor viewport passes cannot rotate or mirror views independently, which is required because the reflection parity through the acrylic is not knowable in advance [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: The cost is four scene passes plus one composite pass [S1, unofficial].
*   **Memory Complexity**: Requires memory for four render targets (width $\times$ height $\times$ 4 bytes per pixel for RGBA) [S1, unofficial].
*   **Measured Performance**: Holds 60 fps comfortably on a phone because the scene consists of a handful of additive primitives [S1, unofficial].
*   **Strengths**: No headset or glasses required; viewable from every side; real-time interaction via hand gestures [S1, unofficial].
*   **Limitations**: Requires a physical acrylic pyramid; limited to scenes that fit within the pyramid's field of view; performance depends on the complexity of the 3D scene rendered in four passes [S1, unofficial].
*   **When to Use**: When a physical, glasses-free volumetric display is desired for presentations, education, or interactive installations [S1, unofficial].
*   **When Not to Use**: Not given in the sources.

## Background
The Four-View Hologram Compositor is based on the Pepper's Ghost illusion, adapted for modern mobile devices and 3D models [S1, unofficial]. It was implemented as part of the `hologram-system` project by Ojasra Kulkarni, which integrates hand tracking via MediaPipe and WebSocket communication to control the rendered views in real time [S1, unofficial]. The system is designed for applications in engineering, medical imaging, product presentation, and education [S1, unofficial].

## Sources
[S1] ojasra0kulkarni/hologram-system, https://github.com/ojasra0kulkarni/hologram-system, fetched 2026-10-26 (unofficial)
