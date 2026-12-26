# Holographic 3D display system based on sensitized photorefractive polymer

Also called: PRP holographic imaging system, University of Arizona PRP Holographic Video Display, sensitized photorefractive polymer display

## Overview
This method implements a dynamic holographic 3D display system that utilizes sensitized photorefractive polymer (PRP) material to record and reconstruct computer-generated holograms (CGH) [S1, unofficial]. It solves the traditional dichotomy between static printed holography and dynamic CGH by enabling image refreshment every 2 seconds, effectively blurring the boundary between the two categories [S1, unofficial]. Unlike liquid-crystal-based volumetric displays, this system relies on the nonlinear optical properties of PRP to store holographic fringes in a bulk volume, allowing for high-brightness reconstruction visible under ambient room light [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Computer-generated holographic data for a 3D scene; coherent laser light at $\lambda = 532$ nm; incoherent color LEDs for reconstruction [S1, unofficial].
*   **Output:** A reconstructed 3D holographic image displayed on a physical PRP screen (e.g., 4 in. $\times$ 4 in.) [S1, unofficial].

**Data Structures**
The display volume is organized as a 2D grid of "hogels" (holographic elements) [S1, unofficial].
*   **Hogel Resolution:** Each hogel occupies a physical area of 1 mm [S1, unofficial].
*   **Hogel Count:** Horizontal Parallax Only (HPO) requires 100 hogels; full parallax requires $100 \times 100 = 10,000$ hogels [S1, unofficial].
*   **Storage Layout:** Holographic information is stored as refractive index modulations distributed throughout the bulk PRP volume, not confined to a surface layer [S1, unofficial].

**Numbered Steps**
1.  **Beam Splitting:** A coherent laser beam at 532 nm is split into an object beam and a reference beam using a beam splitter [S1, unofficial].
2.  **CGH Modulation:** The object beam is modulated with the computer-generated holographic interference pattern of the 3D scene using a Spatial Light Modulator (SLM) [S1, unofficial].
3.  **Fourier Transformation:** The modulated object beam undergoes a Fourier transform [S1, unofficial].
4.  **Interference and Recording:** The Fourier-transformed object beam interferes with the reference beam within the volume of the photorefractive polymer [S1, unofficial].
5.  **Spatial Multiplexing (Raster Scanning):** The system addresses the entire display volume using a spatial multiplexing raster scanning method [S1, unofficial].
6.  **Hogel Writing:** Each individual hogel is written using a single nanosecond laser pulse (6 ns, 200 mJ) [S1, unofficial].
7.  **Full-Color Multiplexing:** To achieve full color, an angular multiplexing scheme records up to three holograms (Red, Green, Blue) simultaneously at different angles [S1, unofficial]. The object beams for these colors are separated by 5° [S1, unofficial].
8.  **Reconstruction:** The 3D image is viewed by illuminating the PRP screen with incoherent color LEDs incident at the Bragg angle [S1, unofficial].
9.  **Erasure:** The hologram fades naturally after a couple of minutes due to dark decay, or is erased immediately by recording a new 3D image [S1, unofficial].

**Formulas**
*   Interference intensity at position $(x,y)$: $I(x,y) = |E_{\text{obj}}(x,y) + E_{\text{ref}}(x,y)|^2$ [G].
*   Hogel grid dimensions: $N_x = \lfloor W_{\text{screen}} / d_{\text{hogel}} \rfloor$, $N_y = \lfloor H_{\text{screen}} / d_{\text{hogel}} \rfloor$ [G].

**Parameters**
*   **Laser Wavelength:** $\lambda = 532$ nm [S1, unofficial].
*   **Laser Pulse Energy:** 200 mJ [S1, unofficial].
*   **Laser Pulse Duration:** 6 ns [S1, unofficial].
*   **Laser Repetition Rate:** 50 Hz [S1, unofficial].
*   **Angular Separation (Full Color):** 5° between object beams for Red, Green, and Blue channels [S1, unofficial].
*   **Refresh Time:** 2 seconds per frame for a 4 in. $\times$ 4 in. screen [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time

def record_prp_frame(screen_width_mm, screen_height_mm, hogel_size_mm, pulse_energy_j, pulse_duration_s, rep_rate_hz):
    # Hogel grid dimensions from source [S1, unofficial]
    cols = int(screen_width_mm / hogel_size_mm)
    rows = int(screen_height_mm / hogel_size_mm)
    hogel_positions = [(r, c) for r in range(rows) for c in range(cols)]

    # Optical parameters [S1, unofficial]
    wavelength_nm = 532
    angular_separation_deg = 5.0
    color_channels = ["Red", "Green", "Blue"]

    # Full-color angular multiplexing: record R, G, B simultaneously [S1, unofficial]
    for color in color_channels:
        # Object beam angle offset for angular multiplexing
        object_angle = color_channels.index(color) * angular_separation_deg

        # Raster scanning addresses the entire display volume [S1, unofficial]
        for row, col in hogel_positions:
            # 1. Modulate object beam with CGH data for current hogel
            modulated_beam = apply_slm_pattern(row, col, object_angle)

            # 2. Fourier transform the modulated beam
            fourier_beam = compute_fourier_transform(modulated_beam)

            # 3. Interfere with reference beam in PRP volume
            interference_pattern = compute_interference(fourier_beam, reference_angle=0.0)

            # 4. Write hogel with single nanosecond pulse [S1, unofficial]
            # Source specifies 6 ns pulse, 200 mJ, 50 Hz
            record_pulse(
                volume="PRP_screen",
                position=(row * hogel_size_mm, col * hogel_size_mm),
                energy_j=pulse_energy_j,
                duration_s=pulse_duration_s,
                pattern=interference_pattern
            )

            # Enforce repetition rate for sequential raster scan
            time.sleep(1.0 / rep_rate_hz)

    return "Frame recorded"

def apply_slm_pattern(row, col, angle_deg):
    # SLM updates holographic fringe pattern per hogel address [G]
    return {"amplitude": 1.0, "phase": 0.0}

def compute_fourier_transform(modulated_beam):
    # Standard 2D FFT operation [G]
    return {"kx": 0.0, "ky": 0.0}

def compute_interference(object_beam, reference_angle):
    # Interference intensity calculation [G]
    return 1.0

def record_pulse(volume, position, energy_j, duration_s, pattern):
    # Physical recording: polymer refractive index modulates at position [G]
    pass
```

**Edge Cases and Pitfalls**
*   **Refresh Rate Limitation:** The system refreshes at 0.5 Hz (2 seconds per frame), which is significantly slower than the standard 30 fps video rate [S1, unofficial].
*   **Alignment Sensitivity:** Full-color reconstruction requires precise alignment of diffractive beams for different colors; recording R, G, and B simultaneously with a 5° separation ensures this alignment [S1, unofficial].
*   **Material Transparency:** The PRP is mostly transparent in the visible spectrum, which is necessary for viewing but requires sufficient laser energy (200 mJ) for effective recording [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Recording a 4 in. $\times$ 4 in. screen takes 2 seconds [S1, unofficial].
*   **Memory/Storage:** The hologram is stored physically in the PRP volume; no digital memory is required for the display itself, only for the CGH generation on the SLM [S1, unofficial].
*   **Performance:** The image is clearly visible under ambient room light [S1, unofficial].
*   **Strengths:** Blurs the line between static printing and dynamic CGH; high brightness; full-color capability via angular multiplexing; works in ambient light [S1, unofficial].
*   **Limitations:** Slow refresh rate (2 s/frame vs 30 fps); requires complex optical setup (lasers, SLM, beam splitters); limited to specific material properties (PRP) [S1, unofficial].
*   **When to use:** Applications requiring high-quality, ambient-light-visible 3D holograms where high frame rates are not critical (e.g., museum displays, static art installations) [S1, unofficial].
*   **When not to use:** Real-time interactive applications requiring >30 fps [S1, unofficial].

## Background
This system was developed by Blanche et al. at the University of Arizona [S1, unofficial]. It represents a significant step toward dynamic holography by introducing sensitized photorefractive polymer (PRP) materials that can refresh images rapidly compared to traditional photopolymer or silver halide prints [S1, unofficial]. The technology emerged from the need to combine the high fidelity of printed holography with the flexibility of computer-generated holography [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
