# Cathode Ray Volumetric Display

Also called: Blundell implementation, Cathode Ray Sphere, Hirsch 1958 design, ITT Labs 1960 system, Ketchpel concept, Rotating Screen 3D Display with CRT

## Overview
The Cathode Ray Volumetric Display (CRVD), also known as the Cathode Ray Sphere (CRS), generates voxels by irradiating a fluorescent screen coated on a rotating plane with an electron beam [S2, unofficial]. It creates a true three-dimensional volume of light without glasses by using temporal integration of discrete two-dimensional slices projected onto a rapidly rotating surface [S1, unofficial]. It differs from sibling swept-screen systems (e.g., [Rotating Rigid Screen with Projector](22705-rotating-rigid-screen-with-projector.md)) by using direct electron beam excitation of phosphor rather than optical projection, enabling high-intensity voxels in a vacuum environment [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Three-dimensional voxel data defining the target image; rotation speed $\omega$ of the screen; electron beam deflection coordinates $(x, y)$; beam intensity $I$ [G].
*   **Output:** A visible three-dimensional volume of light emitted from the rotating phosphor screen [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A three-dimensional array $V[x, y, z]$ where $x, y$ are screen coordinates and $z$ is the radial distance from the rotation axis [G].
*   **Beam Control Signal:** A time-varying signal mapping rotation angle $\theta(t)$ to beam deflection $(x(t), y(t))$ and intensity $I(t)$ [G].

**Numbered Steps:**
1.  **Screen Rotation:** A flat, phosphor-coated screen rotates around a central axis at a constant angular velocity $\omega$ inside a vacuum chamber [S1, unofficial][S2, unofficial].
2.  **Beam Deflection:** An electron gun generates a beam that is directed to strike a specific point on the rotating screen [S1, unofficial].
3.  **Synchronization:** The beam deflection and intensity are synchronized with the screen's angular position $\theta(t) = \omega t$ [S1, unofficial]. The beam strikes the target $(x, y)$ precisely when the screen rotates to align the physical point with the desired radial depth $z$ [S1, unofficial].
4.  **Voxel Generation:** The electron beam excites the phosphor coating, causing it to emit light at the struck location and form a single voxel [S2, unofficial].
5.  **Temporal Integration:** As the screen rotates, the beam addresses multiple two-dimensional slices at different radial distances [S1, unofficial]. Persistence of vision blends these discrete slices into a continuous three-dimensional volume [S2, unofficial].

**Formulas:**
*   **Angular Position:** $\theta(t) = \omega t$, where $\omega$ is angular velocity in rad/s and $t$ is time in seconds [G].
*   **Radial Mapping:** For a flat screen rotating around its center, the radial distance $r = \sqrt{x^2 + y^2}$ from the axis corresponds directly to the voxel depth $z$ [G].
*   **Beam Timing:** The beam must be active at deflection $(x, y)$ when the screen angle $\theta$ places the physical point $(x, y)$ at the target radial depth $z$ [G].

**Parameters:**
*   **Rotation Speed:** The screen rotates at high speed; a 1994 CRS proposal operated at 15 Hz [S2, unofficial].
*   **Phosphor Decay Rate:** Must balance brightness and slice separation; image quality is directly affected by the interaction between phosphor decay rate and rotation speed [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Phosphor Decay vs. Rotation Speed:** Image quality is affected by the interaction between the phosphor decay rate and the speed of the rotation of the screen [S1, unofficial].
*   **Vacuum Integrity & Enclosure:** The system requires a vacuum for electron beam travel; view clarity depends on the glass enclosure [S1, unofficial].
*   **Screen Translucency:** The view of this rotating multiplanar surface depends on the clarity of the glass enclosure and the translucency of the rotating screen [S1, unofficial].
*   **Dead Zones:** Electron beams cannot be emitted in all directions simultaneously, creating blind spots; multiple beams from different directions can mitigate this [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_beam_commands(voxels, rotation_speed_hz):
    """
    Generates synchronized beam commands for one rotation period.
    
    Args:
        voxels: list of tuples (x, y, intensity) representing target voxels.
        rotation_speed_hz: Screen rotation frequency in Hz.
        
    Returns:
        List of beam commands sorted by time, each containing time offset,
        deflection coordinates, and intensity.
    """
    omega = 2.0 * math.pi * rotation_speed_hz
    period = 1.0 / rotation_speed_hz
    commands = []
    
    for x, y, intensity in voxels:
        # Calculate radial distance from rotation axis
        r = math.sqrt(x**2 + y**2)
        # Calculate angle of the voxel relative to the rotation axis
        angle = math.atan2(y, x)
        # Calculate time offset when the screen point aligns with the fixed beam
        # Note: Exact deflection mechanics (magnetic/electrostatic) are not specified in the sources.
        time_offset = (angle / (2.0 * math.pi)) * period
        # Normalize time to [0, period)
        time_offset = time_offset % period
        commands.append({
            'time': time_offset,
            'deflection_x': x,
            'deflection_y': y,
            'intensity': intensity
        })
        
    # Sort commands by time to generate the sequential control signal
    commands.sort(key=lambda cmd: cmd['time'])
    return commands
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** A 1994 CRS proposal operated at 15 Hz [S2, unofficial].
*   **Scaling:** Limited by vacuum chamber size and electron beam deflection precision [G].
*   **Strengths:** High brightness and contrast due to direct phosphor excitation; true volumetric display without glasses [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires a vacuum for electron beam travel; requires complex synchronization between beam and rotation; image quality is affected by phosphor decay rate versus rotation speed [S1, unofficial].

## Background
The concept was proposed by Hirsch in 1958 [S1, unofficial]. It was reported by Aviation Week as developed by ITT Labs in 1960 [S1, unofficial]. The Cathode Ray Sphere (CRS) concept was originally developed by Ketchpel in the 1960s and later implemented by Blundell [S1, unofficial][S2, unofficial]. Blundell et al. provided a comprehensive classification of volumetric display systems in 2000, including this method [S2, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S2] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
