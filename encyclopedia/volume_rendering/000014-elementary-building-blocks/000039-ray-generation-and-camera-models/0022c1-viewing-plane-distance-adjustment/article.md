# Viewing Plane Distance Adjustment

Also called: Divergence minimization, Ray Divergence Reduction via Viewing Plane Distance

## Overview
Viewing Plane Distance Adjustment minimizes aliasing artifacts caused by ray divergence by increasing the distance between the viewer's eye and the viewing plane, thereby reducing the angle between neighboring rays [S1, unofficial]. It sets the viewing plane and data volume at a specific distance from the eye to ensure that diverging rays adequately sample adjacent pixels, addressing the geometric problem where rays may fail to sample neighboring pixels due to excessive divergence [S1, unofficial]. This method builds on [Ray generation and camera models](770-ray-generation-and-camera-models.md) by explicitly controlling the perspective projection geometry to improve sampling density.

## How it works
**Inputs and Outputs**
*   **Input:** The current distance between the viewer's eye and the viewing plane, and the desired maximum allowable divergence angle between neighboring rays [S1, unofficial].
*   **Output:** The adjusted distance of the viewing plane and data volume from the viewer's eye [S1, unofficial].

**Data Structures**
No specific complex data structures are required beyond standard scalar variables for distance and angle [G].

**Steps**
1. Determine the current distance $d$ between the viewer's eye and the viewing plane [S1, unofficial].
2. Calculate the angle of divergence $\alpha$ between neighboring rays based on the current distance $d$ and the pixel pitch or field of view [G].
3. If $\alpha$ exceeds the desired threshold, increase the distance $d$ [S1, unofficial].
4. As $d$ increases, the angle of divergence $\alpha$ decreases [S1, unofficial].
5. As $d$ approaches infinity, the ray divergence approaches zero [S1, unofficial].
6. Position the viewing plane and the data volume at the new distance $d$ [S1, unofficial].

**Formulas**
While an explicit formula for the angle is not provided in the source, the relationship is described qualitatively [S1, unofficial]:
$$ \lim_{d \to \infty} \alpha(d) = 0 $$
Where:
*   $d$: Distance between the viewer's eye and the viewing plane [S1, unofficial].
*   $\alpha$: Angle of divergence between neighboring rays [S1, unofficial].

**Parameters**
*   **Typical Distance:** In a cited example, a $512 \times 512$ pixel image plane was set at a distance of 5000 units from the viewer's eye [S1, unofficial].
*   **Resulting Divergence:** With the above configuration, the maximum divergence between neighboring rays was $0.016^\circ$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Infinite Distance:** As distance approaches infinity, divergence approaches zero, but practical rendering systems have finite bounds [G].
*   **Aliasing:** If the distance is too small, rays may not sample adjacent pixels, causing aliasing artifacts [S1, unofficial].
*   **Precision:** The source notes a potential typo in the original text regarding ray sampling, but clarifies that the core principle is adjusting the viewing plane location to minimize divergence [S1, unofficial].

## Subtopics

### Geometric Phase Lens Viewing Distance Reduction
A flat field lens exploiting spatial anisotropy to gather diffracted light and reduce the minimum viewing distance required for pixel overlap [S2]. It is chosen when a slim-panel holographic display requires a reduced viewing distance without using bulky conventional lenses [S2]. The minimum viewing distance is calculated as $D = 0.5 \times L / \tan(\theta/2)$, where $D$ is the minimum viewing distance, $L$ is the horizontal display length, and $\theta$ is the viewing angle [S2]. A Geometric Phase Lens (GPL) with 98% diffraction efficiency across the visible spectrum can achieve a 25× reduction in viewing distance (e.g., from ~25 m to ~1 m for a 10-inch display at 0.25° viewing angle) using a 1 m focal length lens [S2].

### High-Diffraction Order Separation
Avoids aliasing by using smaller pixels to increase separation between diffraction order replicas, ensuring they do not overlap in the observation plane [S3]. It is chosen when pixelated structures of Spatial Light Modulators (SLMs) cause interfering higher frequency angle replicas [S3]. The angle of the $m$-th diffraction order is $\theta_{\text{om}} = \sin^{-1}(m\lambda/\Lambda)$, where $\Lambda$ is the period of the diffraction grating (pixel period $\Delta p$) and $m$ is the index of the diffraction order [S3]. To avoid overlap of the first order ($m=1$), the condition $\tan(\theta_{\text{o1}}) > S_{\text{Rec}}/D_R$ must be met, where $S_{\text{Rec}} = S_H + 2\tan(\theta_{\max})D_R$ is the reconstruction size, $S_H$ is the hologram size, $\theta_{\max}$ is the maximum viewing angle, and $D_R$ is the distance between the SLM and the holographic reconstruction plane [S3]. The required pixel period to avoid overlap is $\Delta p < \lambda / [2\sin(\tan^{-1}(S_{\text{Rec}}/D_R))]$ [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Adjusting the distance to 5000 units for a 512x512 plane resulted in a maximum divergence of 0.016° [S1, unofficial].
*   **Strengths:** Effectively minimizes aliasing caused by ray divergence by reducing the angle between neighboring rays [S1, unofficial].
*   **Limitations:** Requires moving the viewing plane and data volume further away, which may impact scene composition or require larger coordinate spaces [G].
*   **When to use:** When ray divergence causes sampling artifacts where rays fail to sample adjacent pixels [S1, unofficial].

## Background
The method addresses the geometric issue where diverging rays from a perspective camera fail to adequately sample the volume data near the viewing plane, leading to aliasing [S1, unofficial]. The technique involves adjusting the location of the viewing plane and data volume relative to the viewer's eye [S1, unofficial].

## Sources
[S1] DTIC ADA202661: Volumetric Rendering Techniques for the Display of Three-Dimensional Aerodynamic Flow Field Data, https://archive.org/details/DTIC_ADA202661, fetched 2026-10-26 (unofficial)
[S2] Slim-panel holographic video display, https://doi.org/10.1038/s41467-020-19298-4, fetched 2026-10-26
[S3] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26
