# Multi-planar volumetric 3D display

Also called: Swept-Volume, Swept Volume Display, Swept-screen volumetric display, Swept Volumetric Display Rendering, Swept volume-type volumetric display, Mechanical/Persistence of Vision (Swept Volume) Display

## Overview
Multi-planar volumetric 3D display is a rendering technique that generates true 3D content by physically sweeping a 2D surface (diffuser or screen) at high speed while projecting 2D image slices onto it [S1, S2][S4, unofficial]. Persistence of vision fuses these discrete spatial slices into a continuous 3D volume viewable without glasses [S1][S4, unofficial]. Unlike conventional 2D displays that rely on brain interpretation of depth cues, this method places voxels at their actual spatial positions, emitting light omni-directionally to provide full motion parallax [S2, S3]. It is distinguished from its siblings by its specific implementation of mechanical motion (rotation, oscillation, or translation) combined with high-speed projection to create a stack of spatial image planes [S2][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scene defined as either a voxel grid (3D array/function) or a mesh (vertices/triangles) [S1].
*   **Output:** A sequence of 2D image patterns projected onto a moving screen, perceived as a 3D volume [S1, S2].

**Data Structures:**
*   **Scene Representation:**
    *   *Voxel-based:* A 3D array or function mapping $(x, y, z)$ to intensity/color [S1].
    *   *Mesh-based:* List of vertices and triangles [S1].
*   **Slice Buffer:** A 2D image buffer (e.g., 980×720px or 1280×800px) [S1][S6, unofficial]. For color multiplexing, multiple slices are packed into a single RGB frame (e.g., 24 slices packed into a 24-bit RGB image) [S1].
*   **Synchronization State:** Current phase of the actuation signal or projector vertical sync (vsync) [S1].

**Parameters:**
*   $N$: Number of 2D slices projected per sweep cycle (e.g., 198 for Perspecta, 100-200 typical) [S1][S4, S6, unofficial].
*   $F_{display}$: Visual refresh rate (e.g., 30 Hz) [S1][S6, unofficial].
*   $F_{projector}$: Projector frame rate, calculated as $F_{projector} = N \times F_{display}$ (e.g., 3000 Hz for 100 slices at 30 Hz) [S1].
*   $F_{sweep}$: Screen sweep frequency, must be $> 24$ Hz to avoid flicker [S2].
*   Rotation speed: $\ge 900$ rpm for rotational systems [S4, S5, unofficial].

**Steps:**

1.  **Scene Slicing:**
    *   If voxel-based: Extract 2D slices directly from the 3D array at specific $z$-depths corresponding to the screen's physical positions [S1].
    *   If mesh-based:
        *   *Hollow rendering:* Use a fragment shader to render pixels as pure white if the pixel's 3D position is between the sliced depth bounds; otherwise discard [S1].
        *   *Solid rendering:* Set the z-clipping minimum value to the slice depth and render only back-facing triangles in pure white to fill the object's interior [S1].

2.  **Color Multiplexing (Optional):**
    *   To achieve color, lose depth resolution by multiplexing colors in space. For example, project odd slices as blue and even slices as red [S1].
    *   Alternatively, reduce projected images to binary patterns and multiply the effective frame rate by the number of color bitplanes (e.g., Voxon VX1 projects 192 slices at 15 Hz using binary patterns) [S1].

3.  **Synchronization:**
    *   *Actuator-driven sync:* Sample the actuation signal before each frame. Check the phase of the signal, extrapolate the diffuser position for the next $N$ slices, render the slices, and pack them into a color image for the projector [S1].
    *   *Projector-driven sync:* Use the projector's vertical sync (vsync) signal to keep the actuation signal in a phase-locked loop. The actuation signal frequency must be a divider of the vsync frequency (e.g., 15 Hz actuation with 120 Hz vsync) [S1].

4.  **Projection:**
    *   Project the 2D image patterns onto the moving screen using a high-speed projector (e.g., DLP) [S2][S6, unofficial].
    *   Ensure the screen intercepts the projections at different positions along the Z-axis, forming a stack of spatial image layers [S2][S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_planar_volume(scene, num_slices, visual_refresh_rate, sync_mode, actuator_signal, projector_vsync):
    """
    Renders a multi-planar volumetric display.
    """
    # Projector frame rate must be N * visual_refresh_rate [S1]
    projector_frame_rate = num_slices * visual_refresh_rate
    
    while True:
        # Synchronization
        if sync_mode == 'actuator':
            # Sample actuation signal before each frame [S1]
            current_phase = actuator_signal()
            # Extrapolate diffuser position for the next N slices [S1]
            # (Implementation depends on actuator mechanics; not fully specified in sources)
            slice_positions = extrapolate_actuator_positions(current_phase, num_slices)
        elif sync_mode == 'projector':
            # Wait for vsync to keep actuation signal in phase-locked loop [S1]
            wait_for_vsync(projector_vsync)
            slice_positions = get_stable_slice_positions(num_slices)
            
        # Render and pack slices
        packed_frame = create_packed_frame(scene, slice_positions)
        
        # Send packed frame to projector [S1]
        send_to_projector(packed_frame, projector_frame_rate)

def create_packed_frame(scene, slice_positions):
    packed_image = create_empty_image()
    for i, z_pos in enumerate(slice_positions):
        if scene.is_voxel_based():
            # Direct extraction from voxel grid [S1]
            slice_data = extract_voxel_slice(scene, z_pos)
        else:
            if scene.render_mode == 'hollow':
                # Render pixels as pure white if 3D position is between sliced depth bounds, else discard [S1]
                slice_data = render_with_z_clip(scene, z_min=z_pos, z_max=z_pos, color='white', discard_outside=True)
            elif scene.render_mode == 'solid':
                # Set z-clipping minimum to slice depth, render only back-facing triangles in pure white [S1]
                slice_data = render_with_z_clip(scene, z_min=z_pos, z_max=float('inf'), color='white', cull_front=True)
        
        # Color multiplexing: odd slices blue, even slices red [S1]
        if i % 2 == 0:
            packed_image = set_color_channel(packed_image, slice_data, 'red')
        else:
            packed_image = set_color_channel(packed_image, slice_data, 'blue')
    return packed_image
```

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
*   **Time Complexity:** Rendering is $O(N \times R \times C)$ per frame, where $N$ is the number of slices, and $R \times C$ is the resolution [S1]. The projector must update at $N \times F_{display}$ Hz [S1].
*   **Memory Complexity:** Requires storage for the 3D scene and the current slice buffer [S1].
*   **Measured Performance:** The Perspecta system generated 100 million voxels in a 10-inch diameter volume with 198 slices at 900+ rpm, achieving a 30 Hz visual refresh rate [S6, unofficial]. The Voxon VX1 projected 192 slices at 15 Hz (2880 Hz projector rate) with 980×720px resolution [S1].
*   **Scaling:** Mechanical motion limits scale and resolution; moving large platforms rapidly presents significant engineering challenges [S4, S5, unofficial].
*   **Strengths:** True 3D space formation, full continuous motion parallax, no glasses required [S2, S3].
*   **Limitations:** Voxel brightness is divided by the number of slices per frame [S4, unofficial]. Additive light projection causes dense imagery to shift toward white [S5, unofficial]. Mechanical noise and safety concerns [S4, unofficial]. Video capture reliability suffers if display refresh rate is out of sync with camera frame rate [S5, unofficial].

## Background
Multi-planar volumetric displays were developed by Favalora and co-workers at Actuality Systems, resulting in the Perspecta display [S6, unofficial]. The Perspecta system was a 100-million-voxel swept screen volumetric display generating 10-inch-diameter volume-filling imagery with a full 360° field of view [S6, unofficial]. It used a high-speed DLP projector and a rotating double helix screen [S6, unofficial]. Another notable implementation is the Voxon VX1 by Voxon Photonics, which uses a high-speed DLP projector synchronized to a reciprocating screen [S4, S5, unofficial]. These displays are used in medical visualization and general 3D display applications where continuous motion parallax and real-space image formation are required [S3][S4, unofficial].

## Sources
[S1] FlexiVol: a Volumetric Display with an Elastic Diffuser to Enable Reach-Through Interaction, https://doi.org/10.1145/3706598.3714315, fetched 2026-10-26
[S2] A volumetric 3D display based on a DLP projection engine, https://doi.org/10.1016/j.displa.2012.11.001, fetched 2026-10-27
[S3] Displaying three-dimensional medical visualization studies on volumetric screen, https://doi.org/10.48146/odusobiad.1625654, fetched 2026-10-26
[S4] What is A Volumetric Display?, https://www.mobilepixels.us/pages/what-is-a-volumetric-display?srsltid=AYCX9vK8xrsJpADuue0kuBQrGLoGaAlKbDhSUiAQBf97hCstLFLUkQ-f, fetched 2026-10-27 (unofficial)
[S5] Volumetric Displays | Survey of Alternative Displays, https://blair-neal.gitbook.io/survey-of-alternative-displays/alternative-displays/volumetric, fetched 2026-10-27 (unofficial)
[S6] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
