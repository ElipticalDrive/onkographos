# Particle Sprite Rendering

Also called: Billboard Rendering, Point Sprite Rendering, Particle System Renderer

## Overview
Particle Sprite Rendering displays 3D data points as members of a particle system without surface fitting or interpolation, using animation for depth cues [S1, unofficial]. It differs from surface rendering by not mapping data points onto a surface, avoiding surface fitting overhead and interpolation bias [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Radar Cross Section (RCS) data points containing phi, theta, radial distance, return strength, and polarity [S1, unofficial].
*   **Output:** A sequence of frames stored in Utah Raster Toolkit (RLE) format [S1, unofficial].

**Data Structures**
*   **Particle List:** A dynamic linked list storing particles and their respective centroid [S1, unofficial].
*   **Centroid:** Defined by a user-specified origin in world coordinates and a shape (e.g., spherical) [S1, unofficial].
*   **View Volume:** Defined by Viewer Position (PRP), Camera Looking Direction (CW), View Plane Normal (VPN), and View Up Vector (VUP) [S1, unofficial].

**Numbered Steps**
1.  **Initialization:** All particles start at the same time [S1, unofficial]. The starting position is determined by the centroid shape and coordinate system (spherical or cartesian) [S1, unofficial]. For RCS data, particles start at a sphere around the centroid with radius zero [S1, unofficial].
2.  **Time Step Loop:**
    1.  **Check for Spawning:** Iterate through the particle list for new particles [S1, unofficial]. If spawning, generate the new system and add it to the linked list [S1, unofficial].
    2.  **Check for Death:** If a particle is dead, mark it and ignore it in subsequent steps [S1, unofficial].
    3.  **Move Particle:** Update particle position based on velocity [S1, unofficial]. Velocity is determined by the strength of the RCS return [S1, unofficial].
    4.  **Render Particles:** Render the current state of the particle system [S1, unofficial].
    5.  **Increment Time Step:** Advance the simulation time [S1, unofficial].

**Formulas**
*   **Particle Position:** Derived from RCS data phi and theta, with radial distance starting at zero [S1, unofficial].
*   **Particle Alpha:** $\alpha = \text{clamp}(1.0 - \text{distanceFromCenter} \times 2.0, 0.0, 1.0) \times uParticleAlpha$, where `distanceFromCenter` is the distance from the center of the point sprite [S2, unofficial].
*   **Particle Color (Modulated by Shadow Opacity):** $\text{color} = (1.0 - vOpacity \times 0.75) \times uParticleColor$, where `vOpacity` is the shadow opacity and `uParticleColor` is the base color [S2, unofficial].
*   **Output Premultiplied Alpha Color:** $\text{FragColor} = \text{vec4}(\text{color} \times \alpha, \alpha)$ [S2, unofficial].

**Parameters**
*   **Centroid Shape:** Spherical (chosen for RCS to represent the center of a spherical coordinate system) [S1, unofficial].
*   **Coordinate System:** Spherical or Cartesian [S1, unofficial].
*   **Clipping:** World limits including front and back [S1, unofficial].
*   **Memory Requirement:** At least 16 megabytes [S1, unofficial].
*   **Filtering (Polarity Specific):**
    *   **W Polarity:** Low pass filter at 20 dBsm, High pass filter at 65 dBsm. Particle color: Red [S1, unofficial].
    *   **HH Polarity:** High pass and low pass filter limits set to 0. Particle color: Blue [S1, unofficial].
    *   **HV and VH Polarity:** High pass and low pass filter limits set to 0. Particle color: Green [S1, unofficial].
    *   **Multi-Polarity:** Low pass filter set to 0, High pass filter set to 70 [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Particle:
    def __init__(self, position, velocity, color):
        self.position = position
        self.velocity = velocity
        self.color = color
        self.alive = True

def particle_system_loop(data_points, centroid_origin, coordinate_system, time_step):
    particles = []  # Dynamic linked list
    for dp in data_points:
        # 1. Check for spawning
        if coordinate_system == 'spherical':
            phi, theta = dp.phi, dp.theta
            r = 0.0
            pos = (
                centroid_origin[0] + r * math.sin(theta) * math.cos(phi),
                centroid_origin[1] + r * math.sin(theta) * math.sin(phi),
                centroid_origin[2] + r * math.cos(theta)
            )
        else:
            pos = centroid_origin
        velocity = dp.strength
        color = get_color_by_polarity(dp.polarity)
        particles.append(Particle(pos, velocity, color))

    # 2. Check for death
    for p in particles:
        if not p.alive:
            continue
        # 3. Move particle
        p.position = (
            p.position[0] + p.velocity * time_step,
            p.position[1],
            p.position[2]
        )
        # 4. Render particles
        render_particle(p)
    # 5. Increment time step
    return particles

def get_color_by_polarity(polarity):
    if polarity == 'W': return (1.0, 0.0, 0.0)
    if polarity == 'HH': return (0.0, 0.0, 1.0)
    if polarity in ('HV', 'VH'): return (0.0, 1.0, 0.0)
    return (1.0, 1.0, 1.0)

def render_particle(p):
    # Wu antialiased line rendering: increment one pixel at a time along major axis.
    # For each increment, two pixels are drawn bracketing the axis.
    # Intensity determined by distance from actual line.
    # Fragment shader alpha: alpha = clamp(1.0 - distanceFromCenter * 2.0, 0.0, 1.0) * uParticleAlpha
    # Fragment shader color: color = (1.0 - vOpacity * 0.75) * uParticleColor
    # Output: FragColor = vec4(color * alpha, alpha)
    pass
```

**Edge Cases and Pitfalls**
*   **Random Placement:** Random particle placement is not used for RCS data because data is mapped to specific locations [S1, unofficial].
*   **Static Images:** Static images lack sufficient cues for the volumetric nature of the data. This is addressed by animating the development over time and allowing view rotation while growing [S1, unofficial].
*   **Resolution Loss:** Significant loss of resolution occurs when transferring images to tape and displaying on NTSC monitors, causing blurring. Lack of standard aspect ratios in NTSC monitors alters the look of data, potentially hiding areas or falsely indicating large returns [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly defined in sources. Rendering time was approximately 95 seconds per frame for the final data set [S1, unofficial].
*   **Memory Complexity:** At least 16 megabytes of memory required [S1, unofficial].
*   **Measured Performance:** Rendering a final data set required 10 minutes to load data files. The final video tape lasted 3 minutes, took 1900 separate images, and required 6 hours to record [S1, unofficial].
*   **Strengths:** Minimal filtering and data manipulation; no surface fitting overhead; no interpolation bias; animation provides additional 3D cues [S1, unofficial].
*   **Limitations:** Not designed for interactive display; significant resolution loss on NTSC monitors; aspect ratio sensitivity [S1, unofficial].
*   **When to Use:** When displaying robust, vectorized data sets (like RCS) where volumetric nature needs to be conveyed through animation and minimal data manipulation is desired [S1, unofficial].

## Background
*   **Origin:** Based on the description by Reeves [Ree 83] [S1, unofficial].
*   **History:** The code was written in AT&T C++ version 2.1 [S1, unofficial]. The system was designed with portability and flexibility as primary considerations [S1, unofficial]. It was used for viewing Radar Cross Section (RCS) data in three dimensions [S1, unofficial].
*   **Usage:** Used for generating frame-by-frame depictions of environments for video recording and playback, providing additional 3D cues for data analysis [S1, unofficial].

## Sources
[S1] DTIC ADA258905: Methods for Viewing Radar Cross Section Data in Three Dimensions, https://archive.org/details/DTIC_ADA258905, fetched 2026-10-26 (unofficial)
[S2] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
