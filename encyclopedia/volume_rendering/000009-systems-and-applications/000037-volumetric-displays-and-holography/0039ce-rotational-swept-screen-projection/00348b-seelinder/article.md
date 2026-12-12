# Seelinder

Also called: Cylindrical 3D display with parallax barrier, Cylindrical Parallax Barrier Display, Rotating LED array volumetric display with parallax barrier

## Overview
Seelinder is a 360° autostereoscopic volumetric display that generates a horizontal parallax barrier (HPO) viewing area using a rotating cylindrical parallax barrier and a 1D LED array [S1, unofficial][S2, unofficial]. It solves the physical limitation of mounting a full 360° array of LED sources by rotating a single linear array synchronously with a slotted cylindrical barrier [S1, unofficial]. Unlike static parallax barrier displays, Seelinder creates multiple viewpoints in 360 degrees by scanning light rays as the slit and LED positions change relative to each other [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Not given in the sources.
*   **Output:** A 3D volumetric image visible from any position surrounding the device (outward viewing) or inside it (inward viewing) [S1, unofficial].

**Data Structures:**
The hardware consists of two primary rotating components:
1.  **Cylindrical Parallax Barrier:** A cylinder with vertical slits [S2, unofficial].
2.  **LED Array:** A 1D linear array of LEDs [S2, unofficial].
Key design parameters include the barrier interval, the aperture width, the width of the LEDs, and the distance between the LEDs and the barriers [S1, unofficial].

**Numbered Steps:**
1.  **Synchronization Setup:** The LED array and the cylindrical parallax barrier rotate together at a constant angular velocity [S1, unofficial]. In the standard "outward viewing" configuration, the barrier is outer and LEDs are inner [S1, unofficial]. In the "inward viewing" variant, the viewer is inside the cylinder, barriers are inner, LEDs are outer, and both rotate together [S1, unofficial].
2.  **Viewpoint Mapping:** The 360° horizontal field of view is divided into discrete viewing zones (views) [S1, unofficial]. In each viewing location (zone), the system displays an appropriate view of a 3D image corresponding to the viewer’s location [S1, unofficial].
3.  **Image Generation:** For each rotation angle, the system determines which LED in the 1D array is aligned with which slit in the barrier [S2, unofficial]. The LED array displays the 2D image slice corresponding to the viewer's current angular position relative to the barrier slits [S1, unofficial].
4.  **Light Ray Scanning:** As the assembly rotates, the relative motion between the slits and the LEDs scans light rays across the horizontal plane [S2, unofficial]. This scanning reproduces multiple viewpoints in 360 degrees [S2, unofficial].
5.  **Temporal Integration:** The persistence of vision blends the discrete 2D slices projected through the moving slits into a continuous 3D volume [G]. The refresh rate must be sufficient to maintain image stability [G].

**Formulas:**
*   **Angular Parallax Interval:** The prototype achieves an angular parallax interval of less than 1° [S1, unofficial].
*   **Pixel Viewing Angle:** Each pixel has a viewing angle of 60°, which is divided into over 70 views [S1, unofficial].

**Parameters (Prototype Values):**
*   **Diameter:** 200 mm [S1, unofficial].
*   **Height:** 256 mm [S1, unofficial].
*   **Resolution:** 1254 circumferential pixels, 256 vertical pixels [S1, unofficial].
*   **Refresh Rate:** 30 Hz [S1, unofficial].
*   **Views:** Over 70 views [S1, unofficial].
*   **Key Design Parameters:** Barrier interval, aperture width, LED width, and distance between LEDs and barriers [S1, unofficial].

**Pitfalls:**
*   **Misalignment:** Precise timing between the screen's angular position and the image update is critical [G]. Misalignment between screen position and projected frame index results in Z-depth distortion [G].
*   **Physical Limits:** The number of LEDs is physically limited by the 1D array size; rotation is required to cover 360° [S1, unofficial].
*   **Viewing Zone Accuracy:** Each viewing location (zone) must receive the appropriate view corresponding to the viewer's location [S1, unofficial]. Incorrect mapping causes crosstalk or incorrect depth perception [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time

# Seelinder Control Logic
# Constants from prototype [S1, unofficial]
DIAMETER_MM = 200
HEIGHT_MM = 256
CIRCUMFERENTIAL_PIXELS = 1254
VERTICAL_PIXELS = 256
REFRESH_HZ = 30
NUM_VIEWS = 70  # "over 70" [S1, unofficial]
PIXEL_VIEWING_ANGLE_DEG = 60

# Hardware state
rotation_angle_deg = 0.0
angular_velocity_deg_per_sec = 360.0  # Example: 1 rotation per second

# Input data structure
# view_data[view_index][led_index] stores intensity for each LED in each view
view_data = []

def update_display(viewer_angle_deg):
    global rotation_angle_deg
    frame_duration_sec = 1.0 / REFRESH_HZ

    while True:
        # Update rotation angle for this frame
        rotation_angle_deg = (rotation_angle_deg + angular_velocity_deg_per_sec * frame_duration_sec) % 360.0

        # Determine which viewing zone the stationary viewer occupies
        view_index = int(viewer_angle_deg / (360.0 / NUM_VIEWS)) % NUM_VIEWS

        # Update LEDs based on current rotation and viewer position
        # The exact optical mapping between LED index, slit position, and view index
        # is not specified in the sources [S1, unofficial][S2, unofficial].
        for led_idx in range(VERTICAL_PIXELS):
            intensity = view_data[view_index][led_idx]
            # Hardware call to set LED brightness [G]
            pass

        # Wait for the next refresh cycle
        time.sleep(frame_duration_sec)
```

## Subtopics

### Inward Viewing Seelinder
A variant where the viewer is inside a large-size cylinder, barriers are inside, and LEDs are outside. Both rotate together [S1, unofficial]. What sets it apart from the outward variant is the reversed spatial arrangement of barriers and emitters. When to choose it: Not given in the sources. Link: [Inward Viewing Seelinder](inward-viewing-seelinder.md).

### Outward Viewing Seelinder
The standard design where viewers surround the outside of the device. Barriers are outer, LEDs are inner [S1, unofficial]. What sets it apart from the inward variant is the external viewer positioning. When to choose it: Not given in the sources. Link: [Outward Viewing Seelinder](outward-viewing-seelinder.md).

## Operating characteristics
*   **Refresh Rate:** 30 Hz [S1, unofficial].
*   **Resolution:** 1254 × 256 pixels [S1, unofficial].
*   **Prototype Dimensions:** 200 mm diameter, 256 mm height [S1, unofficial].
*   **Strengths:** Provides 360° autostereoscopic viewing without glasses; overcomes the physical limitation of mounting a full 360° LED array by using rotation [S1, unofficial].
*   **Limitations:** Limited by the number of views (over 70) and angular parallax interval (< 1°) [S1, unofficial]. Requires precise synchronization between rotation and image update [G].
*   **When to use:** When a 360° autostereoscopic display is needed for a small-scale prototype or specific installation [G].
*   **When not to use:** When high resolution or large scale is required, as the rotating mechanism adds complexity and potential mechanical failure points [G].

## Background
Seelinder was proposed by Endo et al. in 2010 [S1, unofficial][S2, unofficial]. It is an example of extending the field of view of autostereoscopic displays to 360° using a rotating cylindrical parallax barrier and LED arrays [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S2] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
