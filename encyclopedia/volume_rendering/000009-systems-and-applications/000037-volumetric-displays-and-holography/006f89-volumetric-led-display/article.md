# Volumetric LED Display

Also called: 3D Volume LED Display, Aoshow 3D Volumetric LED Display, Suspended LED volumetric display, Voxel Array: LED Matrix

## Overview
A Volumetric LED Display creates 3D images floating in physical space by arranging individually addressable LEDs in a 3D volume [S1, unofficial]. Unlike flat screens that offer a fixed frontal perspective, this method allows viewing from all angles by utilizing suspended, independently controllable LED strings [S3, unofficial]. It trades visual fidelity for multi-angle access, as the opaque nature of LEDs introduces occlusion and cross-illumination issues [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D animation data specifying voxel positions and color values [S3, unofficial].
*   **Output:** Illuminated LEDs forming a 3D image in physical space [S3, unofficial].

**Data Structures:**
The hardware consists of modules mounted on the ceiling [S3, unofficial]. Each module suspends a set of LED strings [S3, unofficial].
*   **Module:** Contains up to 100 independently controllable LED strings [S3, unofficial].
*   **LED String:** A linear array of LEDs [S3, unofficial].
*   **LED:** An individually addressable light source [S1, unofficial].
*   **Voxel Grid:** The logical 3D coordinate system $(x, y, z)$ mapped to physical LED positions [S3, unofficial].

**Layout and Parameters:**
*   **Spacing:** LEDs are spaced at a fixed interval $d$ in all directions (x, y, z). A prototype uses $d = 5$ cm [S3, unofficial].
*   **String Length:** Maximum string length $L_{max} = 10$ meters [S3, unofficial].
*   **String Count:** A module may contain up to 100 LED strings [S3, unofficial].
*   **Resolution:** A prototype achieved an $8 \times 8 \times 8$ grid, totaling 512 voxels [S2, unofficial].

**Numbered Steps:**
1.  **Mapping:** System software maps the 3D animation data to the specific spatial positions of each LED in the physical array [S3, unofficial].
2.  **Transmission:** Color data is transmitted to the hardware controller via Art-Net or HDMI protocols [S3, unofficial].
3.  **Illumination:** LEDs illuminate at their mapped positions to form the 3D image [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volumetric_led(voxel_data, led_grid):
    """
    Renders 3D voxel data to a physical LED grid.
    
    Args:
        voxel_data: List of tuples (x, y, z, r, g, b) representing active voxels.
        led_grid: Dictionary mapping (x, y, z) coordinates to LED objects.
                  Values are LED objects with methods: set_color(r, g, b), turn_off().
    
    Returns:
        None. Updates the state of the LEDs.
    """
    # Step 1: Initialize all LEDs to off state [G]
    for led in led_grid.values():
        led.turn_off()

    # Step 2: Map voxel data to LED positions
    for (x, y, z, r, g, b) in voxel_data:
        # Check if a physical LED exists at this position
        if (x, y, z) in led_grid:
            led = led_grid[(x, y, z)]
            # Step 3: Illuminate the LED
            led.set_color(r, g, b)
        else:
            # Voxel position has no corresponding LED; data is ignored
            pass

    # Note: Transmission via Art-Net or HDMI is handled by the hardware driver
    # outside of this logical rendering step [S3, unofficial].
```

**Edge Cases and Pitfalls:**
*   **Voxel Occlusion:** Because LEDs are opaque, LEDs in the foreground block the view of LEDs in the background from certain angles [S2, unofficial].
*   **Cross Illumination:** Light from one LED may scatter and illuminate neighboring LEDs or the surrounding space, reducing contrast and color accuracy [S2, unofficial].
*   **Resolution Limits:** High-resolution systems are challenging to implement due to manufacturing constraints and the physical size of LEDs [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, S3, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, S2, S3, unofficial].
*   **Measured Performance:** A prototype achieved an $8 \times 8 \times 8$ grid (512 voxels) [S2, unofficial]. Commercial modules use 5 cm spacing [S3, unofficial].
*   **Scaling:** Not given in the sources [S1, S2, S3, unofficial].
*   **Strengths:** True 3D viewing from all angles; no special glasses required; physically tangible imagery [S3, unofficial].
*   **Limitations:** Low visual fidelity compared to flat displays [S1, unofficial]; limited resolution due to LED size and spacing [S2, unofficial]; occlusion and cross-talk artifacts [S2, unofficial].
*   **When to use:** Not given in the sources [S1, S2, S3, unofficial].
*   **When not to use:** Not given in the sources [S1, S2, S3, unofficial].

## Background
The concept of using 3D matrices of LEDs for volumetric display has been explored by various research groups [S2, unofficial]. An $8 \times 8 \times 8$ voxel prototype was developed by Wyatt at MIT [S2, unofficial]. Commercial implementations include the LEDPulse Dragon displays [S1, unofficial] and the Aoshow 3D Volumetric LED Display, which uses suspended LED strings mounted on ceiling modules [S3, unofficial].

## Sources
[S1] Volumetric Displays | Survey of Alternative Displays, https://blair-neal.gitbook.io/survey-of-alternative-displays/alternative-displays/volumetric, fetched 2026-10-27 (unofficial)
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] 这款 3D 体积式 LED 显示屏如何让图像悬浮在半空中_哔哩哔哩_bilibili, https://www.bilibili.com/zh-Hans/video/BV13thU6TEET/, fetched 2026-10-30 (unofficial)
