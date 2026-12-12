# Varifocal Mirror Display

Also called: Sher's method, Variable Focal Length Mirror, Variable Focal Length Mirror Display, Variable-mirror-based 3D display, Varifocal Mirror, Varifocal Mirror 3D Display, Vibrating Mirror Display

## Overview
The Varifocal Mirror Display is a volumetric display system that generates a true 3D image in space by reflecting a sequence of 2D images from a vibrating circular mirror with variable focal length [S1, unofficial][S3, unofficial]. It solves the problem of mental reconstruction required by stacked 2D displays by using retinal integration to fuse rapidly changing images into a continuous volume [S1, unofficial][S2, unofficial]. It is distinguished from sibling methods like [Rotational Swept-Screen Projection](8589-rotational-swept-screen-projection.md) by using a deformable mirror driven by audio signals rather than a mechanically rotating physical screen, and from [Galvanometer Scanner Volume Rendering](5277-galvanometer-scanner-volume-rendering.md) by using temporal multiplexing of static frames rather than continuous beam scanning [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A sequence of 2D tomographic images (frames) corresponding to depth slices, synchronized with the mirror's vibration phase [S1, unofficial].
*   **Output:** A virtual 3D image floating in space in front of the viewer, viewable by multiple observers within a limited solid angle [S2, unofficial][S3, unofficial].

**Data Structures**
*   **Refresher Buffer:** A memory structure storing the display list of 3D points [S2, unofficial]. Each point is defined by its $(x, y)$ screen coordinates and its desired depth $z$ [G]. The scheduling of points in this buffer determines their apparent depth [S2, unofficial].
*   **Frame Sequence:** A list of 2D images, one for each depth slice, displayed in synchrony with the mirror's motion [S1, unofficial].

**System Layout**
The hardware consists of a high-speed point-plotting CRT (or monitor) pointed at a flexible circular mirror [S3, unofficial]. The mirror is an aluminized membrane stretched over the cone of a loudspeaker (woofer) [S1, unofficial]. The woofer is driven by an audio signal to vibrate the mirror [S2, unofficial][S3, unofficial].

**Parameters**
*   **Drive Frequency:** 30 Hz audio signal [S2, unofficial].
*   **Frame Rate:** 30 frames per second (synchronized with the 30 Hz drive) [S2, unofficial].
*   **Display Volume:** Maximum $25 \times 25 \times 25$ cm [S2, unofficial].
*   **Resolution:** 128x128 points per frame [S2, unofficial].
*   **Position Accuracy:** Points must be displayed within 0.1 inches of their desired position to appear correct [S2, unofficial].

**Algorithm Steps**
1.  **Initialize System:** Attach the flexible circular mirror to the front of the woofer [S3, unofficial]. Connect the monitor to the woofer's audio input or a synchronized controller [G].
2.  **Drive Mirror:** Apply a 30 Hz sinusoidal audio signal to the woofer [S2, unofficial]. This causes the mirror to vibrate, continuously changing its curvature and thus its focal length [S3, unofficial].
3.  **Synchronize Display:** Display the tomographic images from the refresher buffer onto the CRT one at a time [S1, unofficial]. The timing of each frame must be synchronized with the phase of the mirror's vibration [S2, unofficial].
4.  **Map Depth to Timing:** Schedule each 3D point in the display list such that it is displayed when the mirror's focal length corresponds to the point's desired depth $z$ [S2, unofficial]. The position of the mirror (curvature) determines the apparent depth of the reflected point [S2, unofficial].
5.  **Reflect and Fuse:** The viewer observes the reflection of the CRT screen on the vibrating mirror [S2, unofficial]. Due to the variable focal length, different points appear at different physical locations in space [S3, unofficial]. The human eye fuses the rapidly changing 2D images (30 fps) into a single 3D image via retinal integration [S1, unofficial][S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time

# Constants from evidence
DRIVE_FREQUENCY_HZ = 30
FRAME_RATE = 30
MAX_VOLUME_CM = 25
RESOLUTION = 128
POSITION_TOLERANCE_INCHES = 0.1

class Point3D:
    def __init__(self, x, y, z):
        self.x = x  # Screen coordinate
        self.y = y  # Screen coordinate
        self.z = z  # Desired depth in volume

def build_refresher_buffer(points_3d, total_frames=FRAME_RATE):
    """
    Schedules 3D points into frames based on their depth z.
    Maps depth range [0, MAX_VOLUME_CM] to frame indices [0, total_frames-1].
    """
    buffer = [[] for _ in range(total_frames)]
    for point in points_3d:
        # Clamp depth to valid range
        z_clamped = max(0.0, min(point.z, MAX_VOLUME_CM))
        frame_index = int((z_clamped / MAX_VOLUME_CM) * total_frames)
        frame_index = min(frame_index, total_frames - 1)
        buffer[frame_index].append(point)
    return buffer

def draw_point_on_crt(frame_buffer, point, resolution=RESOLUTION):
    """
    Plots a point onto the CRT frame buffer at (x, y).
    Assumes a simple 2D array representation for the CRT screen.
    """
    # Convert logical coordinates to screen indices (simplified)
    x_idx = int(point.x * resolution)
    y_idx = int(point.y * resolution)
    x_idx = max(0, min(x_idx, resolution - 1))
    y_idx = max(0, min(y_idx, resolution - 1))
    frame_buffer[y_idx][x_idx] = 1  # Mark pixel as lit

def render_loop(refresher_buffer, monitor, mirror_driver):
    """
    Main display loop synchronized to the 30 Hz drive.
    """
    frame_duration = 1.0 / FRAME_RATE
    current_frame = 0

    while True:
        # 1. Get frame data scheduled for this depth slice
        current_points = refresher_buffer[current_frame]

        # 2. Clear CRT buffer for new frame
        crt_buffer = [[0] * RESOLUTION for _ in range(RESOLUTION)]

        # 3. Plot all points scheduled for this frame
        for point in current_points:
            draw_point_on_crt(crt_buffer, point)

        # 4. Send frame to monitor/CRT
        monitor.display(crt_buffer)

        # 5. Wait for next frame to maintain 30 Hz synchronization
        time.sleep(frame_duration)

        current_frame = (current_frame + 1) % FRAME_RATE
```

**Edge Cases and Pitfalls**
*   **Transparency/Occlusion:** All images are transparent; the depth cue of interposition (occlusion) is missing [S2, unofficial]. Hidden line removal has no meaning, which can cause confusion with high information content [S2, unofficial].
*   **Color Limitations:** Color images are impossible because a color point-plotting CRT with sufficiently fast phosphor decay to eliminate smear is not available [S2, unofficial]. The display is limited to monochrome [S2, unofficial].
*   **Resolution Limits:** Limited by the size of the mirror and the updating rate of the images, as the mirror must vibrate [S3, unofficial].
*   **Position Accuracy:** Points must be displayed within 0.1 inches of their desired position to appear correct [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The system runs at a fixed 30 fps [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Maximum display volume is $25 \times 25 \times 25$ cm with 128x128 resolution per frame [S2, unofficial].
*   **Strengths:** Provides inherent binocular disparity and head motion parallax [S2, unofficial]. Viewable by several observers over a range of distances within a limited solid angle [S2, unofficial].
*   **Limitations:** Lack of occlusion cues limits usability for complex scenes [S2, unofficial]. Monochrome only [S2, unofficial]. Limited by mirror size and vibration rate [S3, unofficial].

## Background
The variable focal length mirror was first introduced by J.C. Muirhead in 1960 [S2, unofficial]. It was soon after used to create a 3-D display device [S2, unofficial]. A known implementation is the Mayo Clinic True Three-Dimension Machine [S2, unofficial][S3, unofficial]. The method is also referred to as Sher's method, after Sher who proposed a similar system using a vibrating circular mirror and a high-speed monitor [S3, unofficial].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
[S3] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
