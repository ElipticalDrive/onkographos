# 2D Full-Color LED Array Rotational Display

Also called: Berlin 1979 system, LED Array Volumetric Display, Multivox Volumetric Display System, Rotating LED Array Volumetric Display, Rotational Volumetric Display, Schipper design

## Overview
A volumetric display that generates 3D images by rotating a 2D full-color LED array around a central axis, updating the array synchronously with the rotation angle to sweep out a volume [S2, unofficial][S3, unofficial]. Unlike projection-based siblings, it uses self-emissive pixels on the rotating screen, eliminating the need for external projectors or synchronization with electron beams/lasers [S3, unofficial]. It differs from the [Rotating Volumetric Display](22105-rotating-volumetric-display.md) by explicitly utilizing a 2D planar LED matrix rather than 1D lines or single emitters [S2, unofficial][S3, unofficial].

## How it works
**Inputs:** 3D voxel data (or point cloud); rotation speed (RPM); LED panel resolution [G].
**Outputs:** Volumetric image visible in free space [G].

**Data Structures:**
*   **Voxel Buffer:** A 3D array representing the scene, stored in shared memory accessible by the driver [S1, unofficial].
*   **LED Panel Layout:** Defined in `src/driver/gadgets/gadget_<name>.h`, specifying GPIO mappings and addressing mode (ABCDE or ABC shift register) for HUB75 panels [S1, unofficial].
*   **Frame Buffer:** A 2D array of color values corresponding to the LED panel resolution, updated per rotation slice [G].

**Steps:**
1.  **Initialization:** Configure GPIO for memory-mapped access [S1, unofficial]. Set `BCM_BASE` to the base address for the specific Raspberry Pi model (e.g., Pi 4) [S1, unofficial]. Initialize the HUB75 LED panels [S1, unofficial].
2.  **Synchronization:** Detect rotation angle using a photodiode or sensor [S1, unofficial]. The reference system uses a single GPIO pin: high signal for 180° rotation, low for the other 180° [S1, unofficial].
3.  **Coordinate Mapping:** For each desired slice of the 3D volume, map the 3D world coordinates of voxels to 2D screen coordinates $(x, y)$ on the LED panel and a specific frame index corresponding to the current rotation angle [G].
4.  **Image Update:** Update the LED panel with the 2D slice data [S1, unofficial][S3, unofficial]. The system updates 512 display images per rotation to create the volumetric image [S3, unofficial].
5.  **Timing Control:** Control the timing of x-y addressing of the light emitter array and the rotation of the panel to form 3D images [S2, unofficial]. The resolution is a function of the number and density of LEDs, rotation speed, and LED pulse rate [S2, unofficial].

**Formulas:**
*   **Resolution:** $R = f(N, D, \omega, f_{\text{pulse}})$ where $N$ is number of LEDs, $D$ is density, $\omega$ is rotation speed, and $f_{\text{pulse}}$ is LED pulse rate [S2, unofficial].
*   **Slices per Rotation:** $S = 512$ (typical value in reference implementation) [S3, unofficial].

**Parameters:**
*   **Images per rotation:** 512 [S3, unofficial].
*   **Rotation Speed:** Several hundred RPM [S1, unofficial].
*   **Hardware:** Raspberry Pi 4 embedded in the spinning hardware [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **GPIO Compatibility:** The code assumes Raspberry Pi 4 [S1, unofficial]. Using different Pi models requires changing `BCM_BASE` and is untested [S1, unofficial].
*   **Synchronization:** Precise timing between screen position and image update is critical. Misalignment results in Z-depth distortion [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def main():
    BCM_BASE = 0xFE000000  # Memory-mapped GPIO base for Raspberry Pi 4 [S1, unofficial]
    panel_width, panel_height = 64, 64  # HUB75 panel dimensions [S1, unofficial]
    slices_per_rotation = 512  # [S3, unofficial]
    voxel_buffer = allocate_shared_3d_buffer()  # [G]
    frame_buffer = allocate_2d_buffer(panel_width, panel_height)  # [G]
    sync_pin = 17  # GPIO pin for photodiode [S1, unofficial]

    while True:
        # 2. Synchronization: Read photodiode state [S1, unofficial]
        angle_state = read_gpio(sync_pin)
        rotation_progress = integrate_rotation_state(angle_state)  # [G]
        
        # Calculate slice index
        slice_index = int(rotation_progress * slices_per_rotation) % slices_per_rotation
        
        # 3. Coordinate Mapping: Extract 2D slice from 3D voxel buffer [G]
        map_voxel_slice_to_frame(frame_buffer, voxel_buffer, slice_index, rotation_progress)
        
        # 4. Image Update: Drive HUB75 panels with ABCDE or ABC shift addressing [S1, unofficial]
        drive_led_panel(frame_buffer)
        
        # 5. Timing Control: Maintain synchronization with rotation speed [S2, unofficial]
        wait_for_next_slice_interval()

def read_gpio(pin):
    return memory_mapped_read(BCM_BASE + pin)  # [G]

def integrate_rotation_state(state):
    # Integrates high/low states to compute continuous 0.0-1.0 progress [G]
    return 0.0  # [G]

def map_voxel_slice_to_frame(frame, voxels, slice_idx, progress):
    # Maps 3D voxel coordinates to 2D panel coordinates based on rotation angle [G]
    for y in range(panel_height):
        for x in range(panel_width):
            angle = (x / panel_width) * 2 * math.pi
            z = slice_idx / slices_per_rotation * max_depth
            frame[y, x] = voxels[z][y][x] if z < len(voxels) else (0, 0, 0)  # [G]

def drive_led_panel(frame):
    # Writes frame data to HUB75 panels via GPIO [G]
    for y in range(panel_height):
        for x in range(panel_width):
            write_led_row(y, frame[y, x])  # [G]

def wait_for_next_slice_interval():
    # Delays to match rotation speed and frame rate [G]
    time.sleep(1.0 / (rotation_rpm / 60.0 * slices_per_rotation))  # [G]
```

## Subtopics

### [Spinning Volumetric Display Control Pipeline](20579-spinning-volumetric-display-control-pipeline.md)
Converts text-based volumetric patterns into polar coordinates, packs them into a serial data stream, and transmits them to an Arduino to drive a spinning 3D LED volumetric display. It builds on [2D Full-Color LED Array Rotational Display](7246-2d-full-color-led-array-rotational-display.md) by pre-computing static patterns optimized for low-bandwidth serial transmission to embedded controllers.

## Operating characteristics
*   **Time Complexity:** $O(S \cdot W \cdot H)$ per rotation, where $S$ is slices per rotation, $W$ and $H$ are panel dimensions [G].
*   **Memory Complexity:** $O(V)$ for voxel buffer, where $V$ is total voxels [G].
*   **Performance:** Prototype with 500 mm screen diameter capable of displaying 3D images with 150 million voxels [S2, unofficial].
*   **Strengths:** Self-emissive, no external projector needed, 360° viewing [S3, unofficial].
*   **Limitations:** Resolution limited by LED density and rotation speed [S2, unofficial]. Requires precise synchronization [G].
*   **When to use:** When self-emissive volumetric display is required without external optics [G].
*   **When not to use:** When high resolution is needed beyond LED density limits or when precise color accuracy is critical (LED color gamut limitations) [G].

## Background
Designed by Schipper [119], one of the earliest volumetric 3D displays [S2, unofficial]. In 1979, Berlin [120] developed an innovative approach using an optical link and replaced light emitters with a high-speed LED matrix to solve high-bandwidth data transmission problems [S2, unofficial]. The system uses LED arrays rotated to sweep out a 3D volume [S2, unofficial]. A modern implementation, Multivox, uses two HUB75 LED panels controlled by a Raspberry Pi 4 [S1, unofficial].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
