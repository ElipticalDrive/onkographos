# Cathode Ray Volumetric Display

Also called: Blundell implementation, Cathode Ray Sphere, Hirsch 1958 design, ITT Labs 1960 system, Ketchpel concept, Rotating Screen 3D Display with CRT

## Overview
The Cathode Ray Volumetric Display (CRVD), also known as the Cathode Ray Sphere (CRS), generates voxels by irradiating a fluorescent screen coated on a rotating plane with an electron beam [S2, unofficial]. It creates a true 3D volume of light without glasses by using temporal integration of discrete 2D slices projected onto a rapidly rotating surface [S1, unofficial]. It differs from sibling swept-screen systems (e.g., [Rotating Rigid Screen with Projector](22705-rotating-rigid-screen-with-projector.md)) by using direct electron beam excitation of phosphor rather than optical projection, enabling high-intensity voxels in a vacuum environment [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D voxel data defining the target image; rotation speed $\omega$ of the screen; electron beam deflection coordinates $(x, y)$; beam intensity $I$ [G].
*   **Output:** A visible 3D volume of light emitted from the rotating phosphor screen [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array $V[x, y, z]$ where $x, y$ are screen coordinates and $z$ is the radial distance from the rotation axis [G].
*   **Beam Control Signal:** A time-varying signal mapping rotation angle $\theta(t)$ to beam deflection $(x(t), y(t))$ and intensity $I(t)$ [G].

**Numbered Steps:**
1.  **Screen Rotation:** A flat, phosphor-coated screen rotates around a central axis at a constant angular velocity $\omega$ inside a vacuum chamber [S1, unofficial][S2, unofficial].
2.  **Beam Deflection:** An electron gun generates a beam that is deflected by magnetic or electrostatic fields to strike a specific point $(x, y)$ on the rotating screen [S2, unofficial].
3.  **Synchronization:** The beam deflection and intensity are synchronized with the screen's angular position $\theta(t) = \omega t$ [S1, unofficial]. The beam strikes the target $(x, y)$ precisely when the screen rotates to align the physical point with the desired radial depth $z$ [S1, unofficial].
4.  **Voxel Generation:** The electron beam excites the phosphor coating, causing it to emit light at the struck location and form a single voxel [S2, unofficial].
5.  **Temporal Integration:** As the screen rotates, the beam addresses multiple 2D slices at different radial distances. Persistence of vision blends these discrete slices into a continuous 3D volume [S1, unofficial][S2, unofficial].

**Formulas:**
*   **Angular Position:** $\theta(t) = \omega t$, where $\omega$ is angular velocity in rad/s and $t$ is time in seconds [G].
*   **Radial Mapping:** For a flat screen rotating around its center, the radial distance $r = \sqrt{x^2 + y^2}$ from the axis corresponds directly to the voxel depth $z$ [G].
*   **Beam Timing:** The beam must be active at deflection $(x, y)$ when the screen angle $\theta$ places the physical point $(x, y)$ at the target radial depth $z$ [G].

**Parameters:**
*   **Rotation Speed:** The screen rotates at high speed; a 1994 CRS proposal operated at 15 Hz [S2, unofficial].
*   **Phosphor Decay Rate:** Must balance brightness and slice separation; image quality is directly affected by the interaction between phosphor decay rate and rotation speed [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Phosphor Decay vs. Rotation Speed:** Slow decay blurs adjacent slices; fast decay reduces brightness [S1, unofficial].
*   **Vacuum Integrity & Enclosure:** The system requires a vacuum for electron beam travel; view clarity depends on the glass enclosure [S1, unofficial].
*   **Screen Translucency:** View quality depends on screen translucency; opacity obscures internal voxels, transparency reduces contrast [S1, unofficial].
*   **Dead Zones:** Electron beams cannot be emitted in all directions simultaneously, creating blind spots; multiple beams from different directions can mitigate this [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def crvd_render(voxel_grid, rotation_speed_hz, phosphor_decay_ms):
    """
    Generates beam control signals for a flat rotating screen Cathode Ray Volumetric Display.
    
    Args:
        voxel_grid: 3D array or dict mapping (x, y) to intensity, 
                    where radial depth z = sqrt(x^2 + y^2).
        rotation_speed_hz: Screen rotation frequency in Hz.
        phosphor_decay_ms: Phosphor persistence time in milliseconds.
    """
    omega = 2.0 * math.pi * rotation_speed_hz
    T = 1.0 / rotation_speed_hz
    dt = 0.0001  # Time step for signal generation
    beam_signals = []

    t = 0.0
    while t < T:
        theta = omega * t
        # Iterate over defined screen coordinates (x, y)
        for x, y in voxel_grid.keys():
            r = math.sqrt(x**2 + y**2)
            # Radial distance r maps directly to voxel depth z
            z = r
            # Retrieve target intensity for this voxel
            target_intensity = voxel_grid[(x, y)]
            # Apply exponential phosphor decay model [G]
            decay_factor = math.exp(-dt / (phosphor_decay_ms * 0.001))
            intensity = target_intensity * decay_factor
            # Record synchronized beam command
            beam_signals.append({
                'time': t,
                'deflection_x': x,
                'deflection_y': y,
                'intensity': intensity
            })
        t += dt
    return beam_signals
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels and rotation speed; the beam must be updated at a high frequency to match the rotation [G].
*   **Memory Complexity:** Depends on the voxel grid size and beam control signal buffer [G].
*   **Measured Performance:** A 1994 CRS proposal operated at 15 Hz [S2, unofficial].
*   **Scaling:** Limited by vacuum chamber size and electron beam deflection precision [G].
*   **Strengths:** High brightness and contrast due to direct phosphor excitation; true volumetric display without glasses [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires vacuum; complex synchronization; limited depth resolution due to radial mapping constraint; phosphor decay issues; safety hazards from high voltage and X-rays [S1, unofficial][S2, unofficial].

## Background
The concept was proposed by Hirsch in 1958 [S1, unofficial]. It was reported by Aviation Week as developed by ITT Labs in 1960 [S1, unofficial]. The Cathode Ray Sphere (CRS) concept was originally developed by Ketchpel in the 1960s and later implemented by Blundell [S1, unofficial][S2, unofficial]. Blundell et al. provided a comprehensive classification of volumetric display systems in 2000, including this method [S2, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S2] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
