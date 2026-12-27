# Voronoi-Based Foveated Volume Rendering
Also called: Voronoi Foveated Rendering
## Overview
Voronoi-Based Foveated Volume Rendering adapts sampling density and reconstruction to the human visual system's acuity fall-off, using gaze tracking to shift a pre-computed sampling mask and reconstructing images via Voronoi-based natural neighbor interpolation [S1]. It sets itself apart from standard foveated techniques by mathematically aligning the sampling strategy (Voronoi cells) with the reconstruction kernel (natural neighbor interpolation), ensuring symmetry between ray placement and interpolation, while explicitly addressing peripheral undersampling artifacts through temporal smoothing [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volume texture, user gaze position from an eye-tracking system, screen resolution, and visual acuity model parameters [S1].
*   **Outputs:** Rendered 2D image [S1].

**Data Structures:**
1.  **Sampling Mask:** A 2D texture with dimensions at least twice the screen resolution in both axes [S1]. This size accommodates gaze-dependent translation while keeping the high-density foveal region centered [S1].
2.  **Neighbor Index Texture:** A 2D texture storing the indices of neighboring Voronoi cells for each sample point [S1].
3.  **Weight Texture:** A 2D texture storing the weights for natural neighbor interpolation corresponding to the neighbors [S1].
4.  **Ray List:** A sorted list of sampling rays, pre-sorted by Morton order (Z-curve) to optimize spatial locality and caching behavior during runtime [S1].

**Numbered Steps:**
1.  **Pre-compute Sampling Mask:** Use the Weighted Linde-Buzo-Gray (LBG) algorithm to generate a sampling mask based on the visual acuity fall-off [S1]. Iteratively adjust ray positions to minimize error between the cost function $T_r$ and the area $A_r$ occupied by each ray [S1]. Apply three adjustment cases per iteration: (1) move/relax if $T_r \in [A_r - \epsilon, A_r + \epsilon]$, (2) split if $T_r > A_r + \epsilon$, (3) delete if $T_r < A_r - \epsilon$ [S1]. Repeat until error falls below a threshold or ray count stabilizes [S1].
2.  **Compute Neighbors and Weights:** Calculate Voronoi cells for the generated ray positions [S1]. For each ray, determine its natural neighbors and compute interpolation weights [S1]. Store indices in the Neighbor Index Texture and weights in the Weight Texture [S1].
3.  **Sort Rays:** Sort the sampling rays according to Morton order (Z-curve) to improve cache locality [S1].
4.  **Track Gaze and Shift Mask:** Acquire user gaze from a stationary eye-tracking system [S1]. Translate the pre-computed sampling mask texture so the high-density foveal region aligns with the current gaze position [S1].
5.  **Volume Raycasting:** Cast rays through the 3D volume using perspective projection [S1]. Adjust sample spacing along rays proportional to the acuity fall-off function, adapting density in image and object space [S1]. Sample density values using trilinear interpolation [S1]. Perform front-to-back compositing with a post-classification model and linear transfer functions [S1]. Apply acceleration: local Phong illumination (central difference gradients), early ray termination, and empty space skipping [S1].
6.  **Reconstruct Image:** For each pixel, retrieve the corresponding sample from the shifted mask [S1]. Use the pre-computed Neighbor Index and Weight textures to perform natural neighbor interpolation of the sparsely sampled ray values [S1].
7.  **Apply Temporal Smoothing:** Average the current frame with $n$ previous frames to attenuate peripheral undersampling artifacts [S1]. Skip this step during image-altering changes (e.g., camera manipulation, transfer function modifications) to prevent motion blur [S1].

**Formulas:**
*   Minimum Angle of Resolution (MAR) models visual acuity fall-off:
    $$ \text{MAR} = \omega_0 + m \cdot e $$
    where $\omega_0$ is the smallest resolvable angle, $e$ is eccentricity in degrees, and $m$ is the slope [S1].
*   LBG iteration hysteresis stabilizes bounds:
    $$ A_r \cdot \left(1 \pm \frac{\epsilon_0 + i \cdot \epsilon_\Delta}{2}\right) $$
    where $i$ is the iteration index, $\epsilon_0 = 0.5$, and $\epsilon_\Delta = 0.1$ [S1].

**Parameters:**
*   Temporal smoothing frame count $n = 8$, averaging between $n$ previous frames [S1].
*   Sampling mask size is at least twice the screen resolution [S1].
*   Eye-tracker sampling rate: 1200 Hz (stationary system) [S1].

**Edge Cases and Pitfalls:**
*   **Undersampling Artifacts:** Low peripheral sampling density causes artifacts near fine structures [S1]. Mitigated by temporal smoothing, as peripheral vision is highly sensitive to contrast changes and movement [S1].
*   **Transition Artifacts:** Rapid eye movements can cause noticeable sharp-to-blurry transitions if screen update lags [S1]. Temporal smoothing hides this transition [S1].
*   **Motion Blur:** Applying temporal smoothing during interactive changes introduces unwanted motion blur [S1]. The method avoids this by not applying smoothing during image-altering operations [S1].
*   **Eye-Tracker Latency:** Low sampling rate trackers may cause lag, but the temporal smoothing filter provides robustness to this latency [S1].

## Subtopics

### [Temporal Smoothing for Foveated Rendering](6465-temporal-smoothing-for-foveated-rendering.md)
A temporal filter applied to peripheral vision regions to attenuate artifacts caused by low sampling density, while also providing implicit anti-aliasing and hiding sharp-to-blurry transitions during rapid eye movements. It sets itself apart from spatial-only foveated methods by leveraging temporal coherence to smooth undersampling artifacts without increasing per-frame computational cost, though it is disabled during interactive changes to prevent motion blur.

## Operating characteristics
*   **Performance:** The method substantially improves rendering performance with barely perceptible changes in visual quality [S1].
*   **Complexity:** Pre-processing is offline [S1]. Runtime complexity is dominated by volume raycasting and texture lookups for interpolation [S1]. Pre-computed weights and indices make reconstruction efficient [S1].
*   **Strengths:** High performance gains; mathematically symmetric sampling/reconstruction; handles peripheral undersampling artifacts effectively; robust to eye-tracker latency [S1].
*   **Limitations:** Requires eye-tracking hardware; temporal smoothing introduces latency and is disabled during interactive changes; pre-computation is dataset and resolution dependent [S1].
*   **When to use:** Real-time volume visualization where performance is critical and user gaze can be tracked, particularly for large datasets or high resolutions [S1].
*   **When not to use:** When interactive camera/data manipulation is frequent (due to smoothing latency), or when eye-tracking hardware is unavailable [S1].

## Background
The method was presented by Bruder et al. [S1]. It builds on the principles of foveated rendering, which adapts rendering quality to the human visual system's fall-off in visual acuity [S1]. The approach specifically addresses the challenges of volume raycasting, which prevents the direct transfer of many traditional foveated rendering techniques [S1]. It utilizes the Linde-Buzo-Gray algorithm for sampling and natural neighbor interpolation for reconstruction, concepts rooted in computational geometry and signal processing [S1].

## Sources
[S1] Voronoi-Based Foveated Volume Rendering, https://doi.org/10.2312/evs.20191172, fetched 2026-10-26
