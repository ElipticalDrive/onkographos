# Fog Animation
Also called: Solid Space Animation: Moving Point

## Overview
Fog Animation is a procedural technique for animating gaseous volumes by perturbing the sampling point through a "solid space" before evaluating noise functions, creating upward-swirling, wispy cloud-like filaments [S1, unofficial]. It differs from its parent, [Procedural Volume Rendering with Noise Perturbation](1370-procedural-volume-rendering-with-noise-perturbation.md), by explicitly constructing a time-varying helical trajectory for the sampling point and using turbulence to modulate transparency rather than just density [S1, unofficial]. It is distinct from Gardner’s noise-based animation, which varies mathematical texturing parameters in textured planes/ellipsoids, and from Ebert and Parent’s surface-based animation, which positions evolving planes at scene boundaries [S2].

## How it works
**Inputs and Outputs:**
- Input: Sampling point `pnt` (xyz), current animation frame number `frame_num` (int).
- Output: Direction vector `direction` (xyz), resulting transparency `*transp` (float).

**Data Structures and Parameters:**
- `xyz_td`: A vector structure with fields `x`, `y`, `z` of type `float` or `double` [S1, unofficial].
- Constants used for the reference images: `SWIRL_FRAMES = 126`, `SWIRL_AMOUNT = 2\pi/126`, `RAD1 = 0.5`, `RAD2 = 2.0`, `DOWN_AMOUNT = 0.01` [S1, unofficial].
- `M_PI`: Mathematical constant $\pi$ [S1, unofficial].

**Steps:**
1. **Perturb the Point:** Add a base drift and turbulence to the x-coordinate: `pnt.x += 2.0 + turbulence(pnt, .1)` [S1, unofficial]. Evaluate a noise function at the current point: `tmp = noise_it(pnt)` [S1, unofficial]. Add a base drift and noise to the y-coordinate: `pnt.y += 4 + tmp` [S1, unofficial]. Add a base drift and negative noise to the z-coordinate: `pnt.z += -2 - tmp` [S1, unofficial].
2. **Calculate Helical Path Components:** Compute the angle for the current frame: `theta = (frame_num % SWIRL_FRAMES) * SWIRL_AMOUNT` [S1, unofficial]. Compute the circular components of the helix: `cyl.x = RAD1 * cos(theta)` and `cyl.z = RAD2 * sin(theta)` [S1, unofficial].
3. **Calculate Direction Vector:** Combine the perturbed point with the helical offset and a downward drift: `direction.x = pnt.x + cyl.x`, `direction.y = pnt.y - frame_num * DOWN_AMOUNT`, `direction.z = pnt.z + cyl.z` [S1, unofficial].
4. **Calculate Transparency:** Evaluate turbulence at the direction vector with a small scale: `*transp = turbulence(direction, .015)` [S1, unofficial]. Apply a non-linear transformation to shape the transparency curve: `*transp = 1.0 - (*transp) * (*transp) * .275` [S1, unofficial]. Apply a cubic power to darken the result and enhance contrast: `*transp = (*transp) * (*transp) * (*transp)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z

def fog_animation(pnt: Vec3, frame_num: int) -> tuple[Vec3, float]:
    # Constants used for reference images [S1, unofficial]
    SWIRL_FRAMES = 126
    SWIRL_AMOUNT = 2.0 * math.pi / SWIRL_FRAMES
    RAD1 = 0.5
    RAD2 = 2.0
    DOWN_AMOUNT = 0.01

    # Step 1: Perturb the point [S1, unofficial]
    pnt.x += 2.0 + turbulence(pnt, 0.1)
    tmp = noise_it(pnt)
    pnt.y += 4.0 + tmp
    pnt.z += -2.0 - tmp

    # Step 2: Calculate helical path components [S1, unofficial]
    theta = (frame_num % SWIRL_FRAMES) * SWIRL_AMOUNT
    cyl_x = RAD1 * math.cos(theta)
    cyl_z = RAD2 * math.sin(theta)

    # Step 3: Calculate direction vector [S1, unofficial]
    direction_x = pnt.x + cyl_x
    direction_y = pnt.y - frame_num * DOWN_AMOUNT
    direction_z = pnt.z + cyl_z
    direction = Vec3(direction_x, direction_y, direction_z)

    # Step 4: Calculate transparency [S1, unofficial]
    transp = turbulence(direction, 0.015)
    transp = 1.0 - (transp * transp * 0.275)
    transp = transp * transp * transp

    return direction, transp

# [G] turbulence and noise_it are procedural noise functions; implementation details are not provided in the sources.
def turbulence(point: Vec3, scale: float) -> float:
    return 0.0

def noise_it(point: Vec3) -> float:
    return 0.0
```

**Edge Cases and Pitfalls:**
- **Precision:** The linear growth of `direction.y` via `frame_num * DOWN_AMOUNT` may exceed floating-point precision over very long animations [G].
- **Noise Consistency:** `turbulence` and `noise_it` must be deterministic and consistent across frames to avoid flickering [G].

## Subtopics

### Marble Forming with Heat
A variant that simulates the heating and cooling of marble veins [S1, unofficial]. It calculates a `glow_percent` based on `frame_num`, `start_frame`, `end_frame`, and `heat_length` [S1, unofficial]. If outside the heat range, `glow_percent=0` [S1, unofficial]. In the start heating phase, `glow_percent= 1.0 - ease( ((start_frame+heat_length/2-frame_num))/ heat_length, 0.4, 0.6)` [S1, unofficial]. In the end cooling phase, `glow_percent = ease( ((frame_num-(end_frame-heat_length/2))/ heat_length), 0.4, 0.6)` [S1, unofficial]. Otherwise, `glow_percent=1.0` [S1, unofficial]. It calculates `turb_percent` and `displacement` as in Moving Marble, but applies ease-in/ease-out to `turb_percent`: `turb_percent=ease(turb_percent, 0.3, 0.7)` [S1, unofficial]. It calculates `x = pnt.y + turb_percent*3.0*turbulence(pnt, .0125) - displacement`, then `x = sin(x*M_PI)` and `m_color=marble_color(x)` [S1, unofficial]. Finally, it blends the color with glow: `glow_percent= .5* glow_percent`, then `m_color.r= glow_percent*(1.0)+ (1-glow_percent)*m_color.r`, `m_color.g= glow_percent*(0.4)+ (1-glow_percent)*m_color.g`, `m_color.b= glow_percent*(0.8)+ (1-glow_percent)*m_color.b` [S1, unofficial].

### Moving Marble
A variant that moves a marble texture along a helical path [S1, unofficial]. It calculates `displacement`: if `frame_num < start_frame`, `displacement=0`; if `frame_num >= end_frame`, `displacement= 3`; otherwise, `displacement = 3*turb_percent` [S1, unofficial]. It calculates `x = pnt.x + turb_percent*3.0*turbulence(pnt, .0125) - displacement`, then `x = sin(x*M_PI)` and returns `marble_color(x)` [S1, unofficial]. It calculates helical path parameters: `theta =(frame_num%SWIRL_FRAMES)*SWIRL_AMOUNT`, `cos_theta = RAD1 * cos(theta) + 0.5`, `sin_theta = RAD2 * sin(theta) - 2.0`, `down = (float)frame_num*DOWN_AMOUNT+2.0` [S1, unofficial]. It adds randomness: `tmp = fast_noise(pnt)`, `tmp2 = tmp*1.75` [S1, unofficial]. It calculates the helical path: `hel_path.y = cos_theta2 + tmp`, `hel_path.x = (- down) + tmp2`, `hel_path.z = sin_theta2 - tmp2` [S1, unofficial]. It adds the direction to the point: `XYZ_ADD(direction, pnt, hel_path)` [S1, unofficial]. It calculates `x = pnt.y + 3.0*turbulence(direction, .0125)`, then `x = sin(x*M_PI)`, and returns `marble_color(x)` [S1, unofficial]. Parameters: `SWIRL_FRAMES` produces path swirling every 126 frames, `SWIRL_AMOUNT` controls the speed of the swirling effect [S1, unofficial].

### Gardner Noise-Based Animation
A procedural animation method achieving animation of modeled clouds by varying mathematical texturing parameters in textured plane/ellipsoids with time [S2].

### Ebert and Parent Surface/Volume Animation
Two methods for animating modeled texture gases: surface-based and volume-based [S2]. Surface-based: Position planes at scene boundaries with evolving parameters to provide transparency and motion to the containing fluid [S2]. Volume-based: Move each point in the fluid along a set path to generate swirling gases [S2].

## Operating characteristics
- **Time Complexity:** O(1) per sample, dominated by the number of noise evaluations [S1, unofficial].
- **Memory Complexity:** O(1) auxiliary memory [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Produces visually appealing, swirling, wispy effects suitable for clouds and smoke [S1, unofficial].
- **Limitations:** The animation is procedural and not physically based [S1, unofficial].
- **When to Use:** Real-time rendering of clouds, smoke, or fire where physical accuracy is not required [S1, unofficial].
- **When Not to Use:** When physically accurate fluid dynamics are needed [S1, unofficial].

## Background
The technique is part of a broader family of procedural animation methods for volumetric data [S1, unofficial]. It is similar to Gardner’s technique for producing images of clouds, except that it uses turbulence to control transparency instead of Fourier synthesis [S1, unofficial]. Gardner’s method achieves animation by varying mathematical texturing parameters in textured planes/ellipsoids with time [S2]. Ebert and Parent proposed surface- and volume-based methods for animating modeled texture gases [S2].

## Sources
[S1] Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures, https://www.researchgate.net/profile/David-Ebert-4/publication/2786953_Procedural_Modeling_Animation_and_Rendering_of_Gases_Fluids_and_Textures/links/00b7d51a73e42a3c4e000000/Procedural-Modeling-Animation-and-Rendering-of-Gases-Fluids-and-Textures.pdf, fetched 2026-10-31 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
