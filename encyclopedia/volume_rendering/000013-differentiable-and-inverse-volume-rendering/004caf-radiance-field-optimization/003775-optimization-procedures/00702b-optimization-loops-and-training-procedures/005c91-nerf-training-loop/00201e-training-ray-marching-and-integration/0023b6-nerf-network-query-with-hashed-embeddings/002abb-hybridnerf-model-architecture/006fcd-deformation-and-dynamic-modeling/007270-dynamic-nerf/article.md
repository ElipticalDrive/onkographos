# Dynamic NeRF

Also called: DynamicNeRF

## Overview
Dynamic NeRF is a variation of NeRF designed to operate on dynamic 3D objects by explicitly considering rigid and non-rigid motion of the target [S1, unofficial]. It constructs a 3D model based on a camera moving around the object [S1, unofficial]. It sets itself apart from static NeRF by introducing time as an explicit input and employing deformation or flow fields to handle motion, distinguishing it from siblings like [D-MiSo](6877-d-miso.md) which focus on mesh coupling or [Neural Scene Flow Fields (NSFF)](21905-neural-scene-flow-fields-nsff.md) which emphasizes scene flow fields [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of images captured from different viewpoints at various time steps $t$. Time $t$ is provided as an extra input to deal with motion [S1, unofficial].
*   **Output:** Volume density $\sigma$, color $c$, and forward/backward 3D scene flow vectors for a spatiotemporal query $(x, t, d)$ [S2, unofficial].

**Data Structures:**
The method consists of two deep neural networks [S1, unofficial]:
1.  **Static/Canonical Network:** Learns to encode 2D scenes into a canonical 3D representation [S1, unofficial].
2.  **Dynamic/Deformation Network:** Learns to map canonical representations to deformed scenes based on the time input $t$ [S1, unofficial].

**Steps:**
1.  **Network Architecture:** Initialize two neural networks. The first network models the static background and non-moving elements. The second network handles moving objects, taking 3D position $x$ and time $t$ as inputs [S2, unofficial].
2.  **Query Processing:** For a ray sampled at time $t$, query the dynamic network to predict volume density $\sigma$, color $c$, forward 3D scene flow $v_f$, and backward 3D scene flow $v_b$ at the current spatial location [S2, unofficial].
3.  **Flow Prediction:** The flow vectors describe the displacement of a point in 3D space from one time step to the next, capturing the dynamic essence of the scene [S2, unofficial].
4.  **Temporal Warping:** Use the predicted flow vectors to warp radiance fields from adjacent time instances [S2, unofficial].
5.  **Rendering:** Perform volume rendering using the density and color values, integrating along the ray [S2, unofficial].

**Parameters:**
*   **Time Input:** An extra input of time is required to deal with motion [S1, unofficial].
*   **Compute Cost:** The method has a 2.5 times higher compute cost than standard NeRF [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Motion Discontinuities:** Sharp motion discontinuities can cause artifacts. Data-driven priors such as geometric consistency and single-view depth terms are often required to learn correct scene geometry, especially for dynamic regions [S2, unofficial].
*   **Static vs. Dynamic Separation:** In scenes with both static and dynamic elements, the separation between the static and dynamic networks must be robust to prevent interference [S2, unofficial].

## Subtopics

### DMRF
DMRF establishes a two-way coupling between meshes and NeRF, allowing the updating of radiance and throughput along a cast ray with an arbitrary number of bounces [S2, unofficial]. It addresses the color space discrepancy between path tracing and standard NeRF by training NeRF with high dynamic range (HDR) images, enabling more accurate light transport simulation [S2, unofficial]. It also presents a strategy for estimating light sources and casting shadows on NeRF [S2, unofficial].

### V4D
V4D employs a dual voxel format for density and texture fields, processed by a small MLP [S2, unofficial]. It incorporates a lookup table refinement module for pixel-level enhancements with minimal computational overhead [S2, unofficial]. It also introduces conditional positional encoding to improve performance with negligible computational costs [S2, unofficial].

### MSTH
MSTH represents dynamic scenes as a weighted combination of 3D and 4D hash encodings, with weights determined by a learnable mask guided by uncertainty estimation [S2, unofficial]. This method reduces hash collision rates and enables compact representation, allowing rapid optimization and convergence [S2, unofficial].

## Operating characteristics
*   **Compute Cost:** 2.5 times higher than standard NeRF [S1, unofficial].
*   **Strengths:** Explicitly handles rigid and non-rigid motion; can model complex dynamic scenes from single monocular videos [S2, unofficial].
*   **Limitations:** High computational cost [S1, unofficial].
*   **When to Use:** When reconstructing dynamic objects with significant motion from multi-view or single-view video data [G].
*   **When Not to Use:** For static scenes where standard NeRF is sufficient and more efficient [G].

## Background
Dynamic NeRF (D-NeRF) was introduced to address the limitations of algorithms designed for static 3D modeling, which did not account for changing attitudes and lighting conditions experienced by moving objects [S1, unofficial]. It explicitly considers rigid and non-rigid motion in constructing 3D models [S1, unofficial]. The method was motivated by the need to model objects like resident space objects (RSOs) where motion is a key factor [S1, unofficial].

## Sources
[S1] 3D Reconstruction of Non-cooperative Resident Space Objects using Instant NGP-accelerated NeRF and D-NeRF, https://doi.org/10.48550/arxiv.2301.09060, fetched 2026-10-26 (unofficial)
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
