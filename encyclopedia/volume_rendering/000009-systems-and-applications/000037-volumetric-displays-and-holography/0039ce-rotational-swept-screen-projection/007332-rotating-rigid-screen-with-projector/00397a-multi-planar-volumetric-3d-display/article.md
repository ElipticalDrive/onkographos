# Multi-planar volumetric 3D display

Also called: Swept-Volume, Swept Volume Display, Swept-screen volumetric display, Swept Volumetric Display Rendering, Swept volume-type volumetric display, Mechanical/Persistence of Vision (Swept Volume) Display

## Overview
Multi-planar volumetric 3D display is a rendering technique for volumetric displays that generates true 3D content by physically sweeping a 2D surface (diffuser or screen) at high speed while projecting 2D image slices onto it [S1, S2][S4, unofficial]. Persistence of vision fuses the time-sequence of these spatially separated slices into a perceived 3D volume viewable without glasses [S1][S4, unofficial]. Unlike conventional 2D screens that rely on brain interpretation of depth cues, this method displays voxels physically at their spatial positions, emitting light omni-directionally to provide full and continuous motion parallax [S2, S3]. It is distinguished from its siblings by its specific implementation of sweeping a physical screen (rotating, oscillating, or translating) to form a stack of spatial images, whereas other methods may use static lenses, oscillating screens with different mechanics, or slit apertures [S1, S2][S4, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scene definition (voxel array, function, or mesh with vertices/triangles) and mechanical actuation parameters (frequency, phase, amplitude) [S1, S2].
*   **Output:** A stream of 2D image frames sent to a high-speed projector, synchronized with the screen's motion [S1, S2].

**Data Structures:**
*   **Scene Representation:**
    *   *Voxel-based:* 3D array or function $V(x,y,z)$ [S1].
    *   *Mesh-based:* List of vertices and triangles [S1].
*   **Slice Buffer:** A 2D image buffer (e.g., 980×720 px or 1280×800 px) containing the projected slice for the current screen position [S1]. For color, multiple slices may be multiplexed into a single frame or packed into a color image [S1][S6, unofficial].
*   **Actuation Signal:** A periodic signal (e.g., sinusoidal) defining the screen position $z(t)$ over time [S1].

**Numbered Steps:**
1.  **Scene Slicing:** The 3D scene is sliced along planes perpendicular to the sweep axis (Z-axis) [S1, S2]. The number of slices $N$ per sweep cycle depends on the screen speed and projector frame rate [S1, S2].
2.  **Slice Rendering:**
    *   *For Voxel Scenes:* Each pixel in the 2D slice is directly sampled from the corresponding voxel in the 3D array at the current slice depth [S1].
    *   *For Mesh Scenes (Hollow):* A fragment shader renders pixels as pure white if the pixel's 3D position lies between the sliced depth boundaries; otherwise, pixels are discarded [S1].
    *   *For Mesh Scenes (Solid):* The z-clipping minimum value is set to the slice depth, and only back-facing triangles are rendered in pure white to fill the object's interior cutout [S1].
3.  **Color Multiplexing (Optional):** If color is required, depth resolution is sacrificed [S1]. For example, odd slices are projected blue and even slices are projected red, or binary patterns are time-multiplexed for color bitplanes [S1].
4.  **Synchronization:** The rendering system synchronizes with the mechanical actuator to ensure slices are projected at the correct spatial positions [S1].
    *   *Actuator-Sync:* The system samples the actuation signal, checks its phase, extrapolates the diffuser position for the next $N$ slices, renders them, and sends them packed as a color image to the projector [S1].
    *   *Projector-Sync:* The projector's vertical sync (vsync) signal is used to keep the actuation signal in a phase-locked loop [S1]. The actuation signal frequency must be a divider of the vsync frequency (e.g., 15 Hz actuation with 120 Hz vsync) [S1].
5.  **Projection:** The high-speed projector displays the 2D slice patterns onto the moving screen [S2][S6, unofficial]. The screen intercepts these projections at different Z-positions, forming a stack of spatial image layers [S2][S6, unofficial].
6.  **Perception:** The viewer perceives the stack of slices as a continuous 3D volume due to persistence of vision [S1][S4, unofficial].

**Formulas and Parameters:**
*   **Projector Frame Rate:** $F_{projector} = N \times F_{display}$, where $N$ is the number of slices per sweep and $F_{display}$ is the desired visual refresh rate [S1].
    *   *Example:* 100 slices at 30 Hz requires 3000 Hz projector rate [S1].
    *   *Example:* Voxon VX1 projects 192 slices at 15 Hz (2880 Hz) [S1].
*   **Sweep Frequency:** Must be higher than 24 Hz to ensure proper temporal integration and avoid flicker [S2].
*   **Rotation Speed:** Typically 900+ rpm for rotating systems (e.g., Perspecta) [S4, S5, unofficial].
*   **Visual Refresh Rate:** For a rotating screen sweeping the volume twice per revolution, $F_{visual} = 2 \times F_{rotation}$ [S6, unofficial]. At 900 rpm (15 Hz), the refresh rate is 30 Hz [S6, unofficial].
*   **Voxel Brightness:** The brightness of each voxel is divided by the number of slices per frame due to additive light projection [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_swept_volume(scene, actuation_signal, projector, screen):
    """
    Renders a 3D scene onto a swept volumetric display.
    Args:
        scene: 3D scene data (voxel array or mesh).
        actuation_signal: Object providing get_phase() and get_next_phase().
        projector: Object with project(frame) method.
        screen: Object with get_position(t, phase) method.
    """
    # Configuration from evidence [S1][S6, unofficial]
    N_slices = 192
    F_display = 15  # Hz
    F_projector = N_slices * F_display  # 2880 Hz

    # Synchronization setup [S1]
    phase = actuation_signal.get_phase()

    for frame in range(N_slices):
        # Extrapolate screen position for this slice [S1]
        t_offset = frame / F_projector
        z_position = screen.get_position(t_offset, phase)

        # Render slice based on scene type [S1]
        if scene.type == "voxel":
            # Direct sampling from 3D array at slice depth
            slice_frame = scene.voxels[:, :, int(z_position)]
        elif scene.type == "mesh":
            # Solid rendering: clip z-min to z_position, render back-facing triangles white
            slice_frame = render_backfacing_triangles_white(scene.mesh, z_min=z_position)

        # Color multiplexing (optional) [S1]
        if frame % 2 == 0:
            slice_frame = set_channel(slice_frame, channel="red", value=255)
        else:
            slice_frame = set_channel(slice_frame, channel="blue", value=255)

        # Project the slice [S2][S6, unofficial]
        projector.project(slice_frame)

        # Update phase for next frame [S1]
        phase = actuation_signal.get_next_phase()

def render_backfacing_triangles_white(mesh, z_min):
    # Standard rasterization: discard pixels outside z_min, render back-facing triangles as white
    return white_image

def set_channel(frame, channel, value):
    # Standard image processing: set specified RGB channel to value
    return frame
```

**Edge Cases and Pitfalls:**
*   **Mechanical Limits:** Mechanical motion limits scale, introduces acoustic noise, and requires safety enclosures [S4, S5, unofficial].
*   **Resolution vs. Size:** Scaling to larger displays is difficult due to the engineering challenge of moving large platforms rapidly over long distances [S5, unofficial].
*   **Brightness Loss:** Voxel brightness is divided by the number of slices per frame [S4, unofficial].
*   **Additive Light:** Dense imagery shifts toward white as multiple projected slices combine in the viewer's perception [S5, unofficial].
*   **Video Capture:** Reliability suffers when the display refresh rate is out of sync with the camera's frame rate [S5, unofficial].
*   **Precision:** Synchronization errors cause slice overlay artifacts; precise phase tracking is critical [S1].

## Subtopics

### [Line Patterns and 2D/3D Projection](10357-line-patterns-and-2d-3d-projection.md)
A signal modulation technique that projects variable 1D patterns along the viewing line through the display volume by timing laser pulses. It provides depth context without the occlusion of full 3D shapes, serving as the 3D analog to the 0D dot used on 2D screens.

### [Oscillating Swept Volume Display](15668-oscillating-swept-volume-display.md)
The Oscillating Swept Volume Display is a swept volume display that replaces linear or continuous rotation with an undulating (back-and-forth) motion to reduce mechanical jerk at the sweep endpoints. It builds on [Multi-planar volumetric 3D display](8515-multi-planar-volumetric-3d-display.md) by projecting 2D image patterns onto a moving screen to form a stack of spatial images along the Z-axis, but uses sinusoidal oscillation instead of linear translation or continuous rotation.

### [Moving Slit Display](22581-moving-slit-display.md)
The Moving Slit Display is a multi-planar volumetric 3D display technique that projects multiplexed 2D image columns onto a display screen using a laterally moving slit aperture to form a sequence of partial images. It is distinguished from its siblings by replacing static lenses or oscillating screens with a physical slit that scans across a high-speed display (typically a CRT) to sequentially reveal columns of different views.

### [Moving Lenticular Sheet](22666-moving-lenticular-sheet.md)
A multiview display technique that uses a physically moving lenticular sheet module at high speed to steer the viewing direction of images on a high-speed display screen. It sets itself apart from static lenticular displays by actively scanning viewing angles through mechanical motion, and from [Oscillating Swept Volume Display](15668-oscillating-swept-volume-display.md) by using a refractive lens array rather than a reflective or emissive screen surface to direct light.

### Theta-Parallax-Only Display
A multiview 3D display exploiting directional light steering of a special rotating flat screen to form a 360° viewable 3D image [S6, unofficial]. The rotating flat screen consists of three layers: top and bottom diffusers, and a middle directional light steering layer [S6, unofficial]. All light projected from the bottom is reflected toward one side of the view [S6, unofficial]. Screen rotation scans displayed images 360° around the device [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The Perspecta system generated 100-million-voxel imagery with a 10-inch diameter and 360° FOV at 30 Hz visual refresh [S6, unofficial]. The Voxon VX1 projected 192 slices at 2880 Hz with 980×720 px resolution [S1].
*   **Scaling:** Scaling to larger sizes is challenging due to mechanical constraints and the need for brighter projectors [S5, unofficial].
*   **Strengths:** True 3D space formation, full motion parallax, no glasses required, physiological depth cues [S2, S3].
*   **Limitations:** Mechanical noise, safety concerns, limited resolution due to brightness division, difficulty in video capture, and limited scalability [S4, S5, unofficial].
*   **When to Use:** Medical visualization, general 3D display applications requiring continuous motion parallax and real-space image formation [S3].
*   **When Not to Use:** When large-scale, high-resolution, silent operation is required, or when video capture synchronization is critical [S5, unofficial].

## Background
The multi-planar volumetric 3D display technique was developed by Favalora and co-workers at Actuality Systems [S6, unofficial]. The Perspecta system, a canonical example, was documented in IEEE Computer (2005) and projected 198 slices onto a diffuser rotating at 900+ rpm to generate a 10-inch-diameter 360° volume [S4, S6, unofficial]. The modern commercial descendant is the Voxon VX1 from Voxon Photonics, which uses a high-speed DLP projector synchronized to a reciprocating screen [S4, unofficial]. The technology is used in medical visualization and general 3D display applications where continuous motion parallax and real-space image formation are required [S3].

## Sources
[S1] FlexiVol: a Volumetric Display with an Elastic Diffuser to Enable Reach-Through Interaction, https://doi.org/10.1145/3706598.3714315, fetched 2026-10-26
[S2] A volumetric 3D display based on a DLP projection engine, https://doi.org/10.1016/j.displa.2012.11.001, fetched 2026-10-27
[S3] Displaying three-dimensional medical visualization studies on volumetric screen, https://doi.org/10.48146/odusobiad.1625654, fetched 2026-10-26
[S4] What is A Volumetric Display?, https://www.mobilepixels.us/pages/what-is-a-volumetric-display?srsltid=AYCX9vK8xrsJpADuue0kuBQrGLoGaAlKbDhSUiAQBf97hCstLFLUkQ-f, fetched 2026-10-27 (unofficial)
[S5] Volumetric Displays | Survey of Alternative Displays, https://blair-neal.gitbook.io/survey-of-alternative-displays/alternative-displays/volumetric, fetched 2026-10-27 (unofficial)
[S6] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
