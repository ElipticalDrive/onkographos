# Oscillating Diffuser Volumetric Display

Also called: Voxon volumetric display, moving projection surface display, oscillating diffuser display

## Overview
An oscillating diffuser volumetric display is a 360-degree system that uses a vertically oscillating diffuser screen synchronized with a projection system to create a full volumetric object via retinal persistence [S1]. It is distinguished from rotational swept-screen systems by its linear vertical motion [S1]. While it allows multi-user viewing from various angles, it is limited to "ghosted content" because the large field of view prevents true occlusion between different parts of the image [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D virtual scene or animation; a synchronization signal from the diffuser actuator or projector [S1, S2].
*   **Output:** A projected 2D image stream on the oscillating diffuser, perceived by the viewer as a 3D volume [S1].

**Data Structures:**
*   **Frame Buffer:** A standard 24-bit RGB image [S2]. In specific implementations, multiple binary slices are packed into this single frame [S2].
*   **Synchronization Signal:** A periodic signal driving the actuator, sampled to determine phase and extrapolate diffuser position [S2].

**Steps:**
1.  **Oscillation:** Drive a diffuser screen to oscillate vertically at a high frequency [S1].
2.  **Synchronization:** Update the projection system synchronously with the diffuser's position [S1]. Synchronization is handled by either:
    *   Actuator-triggered: The renderer samples the actuation signal phase before each frame, extrapolates the diffuser position for the upcoming slices, renders the content, and sends it [S2].
    *   Projector-triggered: The actuator is driven at the same frequency as the projector frame rate, with drift correction applied [S2].
3.  **Projection:** Display 2D slices onto the moving diffuser [S2].
4.  **Perception:** The viewer perceives a floating 3D object due to retinal persistence, with the high oscillation frequency making the screen appear generally transparent [S1].

**Parameters:**
*   **Oscillation Frequency:** High enough to prevent flicker and screen visibility [S1]. Not given in the sources.
*   **Frame Rate:** Driven at the same frequency as the actuator in projector-triggered mode, but requires active synchronization to correct drift [S2].

**Pitfalls:**
*   **Occlusion:** True volumetric occlusion is impossible because the image is diffused over a large field of view, limiting the display to "ghosted content" [S1].
*   **Synchronization Drift:** Even with matched frequencies, phase drift occurs between the actuator and projector, requiring active synchronization [S2].

## Subtopics

### FlexiVol Rendering Pipeline
A rendering method for a swept volumetric display using an elastic diffuser [S2]. It differs from standard implementations by packing multiple binary slices into a single color frame to increase data throughput [S2].
*   **Definition:** A virtual scene is sliced along planes, and these slices are projected at high speed onto the oscillating diffuser [S2].
*   **Steps:**
    1.  Slice the virtual scene along planes [S2].
    2.  Combine several slices into a single color image [S2].
    3.  Send the combined color image to the projector via HDMI or Display Port [S2].
    4.  Project the slices at high speed onto the oscillating diffuser [S2].
*   **Parameters:**
    *   Number of slices packed per frame: 24 [S2].
    *   Color depth per slice: Binary (1-bit per channel implied by 24 slices packed into 24-bit RGB) [S2].
*   **Layout:** A regular 24-bit RGB image where 24 binary slices are packed [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Efficient for displaying animated objects or figures [S1]. The high oscillating frequency precludes the diffuser from being seen, leading to general transparency [S1].
*   **Strengths:** 360-degree viewing; multi-user capability [S1].
*   **Limitations:** No true occlusion between objects; limited to "ghosted content" [S1].
*   **When to use:** When multi-user 360-degree visibility is required and true occlusion is not critical [S1].
*   **When not to use:** When true volumetric occlusion is required [S1].

## Background
The concept was developed to allow efficient 360-degree display of volumetric objects, particularly for animated figures, enabling group viewing [S1]. The commercial product Voxon is a notable example of this technology [S1]. Research by Jones et al. proposed using a holographic rotating diffuser to address the occlusion limitation, generating 288 images on a 360° horizontal field of view [S1]. More recent research has explored elastic diffusers (e.g., elastane, latex, silicone) to improve mechanical and optical properties [S2].

## Sources
[S1] Multi-user volumetric 360° display based on retro-reflective transparent surfaces, https://doi.org/10.1364/oe.409181, fetched 2026-10-26
[S2] Direct Interaction with a Reach-through Volumetric Display that uses an Elastic Diffuser, https://doi.org/10.1145/3772363.3799374, fetched 2026-10-29
