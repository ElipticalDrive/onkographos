# LISA
## Overview
LISA is a part-based implicit neural representation method designed for modeling human hands [S1]. It approximates human hands as a collection of rigid parts and employs the MANO parametric model [S2]. Unlike monolithic NeRF approaches, LISA decouples geometry and appearance by using Signed Distance Fields (SDFs) for shape description and a separate color field for rendering [S2]. It differs from siblings such as [Unified Volumetric Avatar (UVA)](13784-unified-volumetric-avatar-uva.md), [HumanNeRF](13842-humannerf.md), [HumanNeRF-SE](15640-humannerf-se.md), and [Dynamic Semantic Human NeRF](21763-dynamic-semantic-human-nerf.md) by explicitly modeling hand topology via rigid parts and SDFs rather than continuous volumes or full-body representations [S2].
## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D query points $\mathbf{q}$ and skeletal posture parameters [S2].
*   **Outputs:** Signed Distance Field value $d(\mathbf{q})$ for geometry and color $\mathbf{c}(\mathbf{q})$ for appearance [S1][S2].
**Data Structures:**
*   **MANO Model:** A parametric hand model providing skeletal hierarchy and mesh topology [S2]. The MANO shape parameters $\beta$ are implicitly described by the skeletal posture rather than learned as independent variables [S2].
*   **MLPs:** Multi-Layer Perceptrons that take query points as input to predict geometry via SDFs and color [S1].
*   **Exact layouts, fields, sizes, and bit packing:** Not given in the sources.
**Steps:**
1.  **Pose-Driven Shape Definition:** The skeletal posture defines the spatial configuration of the hand's rigid parts [S2]. The shape parameters $\beta$ are implicitly determined by this posture [S2].
2.  **Query Processing:** For each 3D query point $\mathbf{q}$, the point is fed into the MLPs [S1].
3.  **Geometry Prediction:** The MLPs predict the geometry, specifically the SDF value representing the distance from $\mathbf{q}$ to the hand surface [S2].
4.  **Color Prediction:** The MLPs predict the color field for realistic appearance [S2].
5.  **Rendering:** The predicted SDF and color fields are integrated along rays using standard volume rendering equations [G]. Physical constraints are introduced during optimization to prevent hand-object penetration [S2].
**Formulas:**
*   Geometry: $d = \text{MLP}_{geo}(\mathbf{q})$ [S1].
*   Color: $\mathbf{c} = \text{MLP}_{color}(\mathbf{q})$ [S1].
*   Shape Constraint: $\beta$ is implicitly described by skeletal posture [S2].
**Parameters:**
*   MANO model parameters (joint angles) [S2].
*   MLP hyperparameters: Not given in the sources.
*   Typical values: Not given in the sources.
**Edge Cases and Pitfalls:**
*   **Penetration:** Hand-object intersection can occur without explicit constraints. LISA introduces physical constraints during optimization to avoid penetration [S2].
*   **Part Boundaries:** The hand is modeled as a collection of rigid parts, requiring MLPs to predict geometry and color across these parts [S1].
## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** High-fidelity hand geometry via SDF; realistic appearance via learned color field; anatomical plausibility via MANO [S2].
*   **Limitations:** Not given in the sources.
*   **When to use:** When modeling hands from image sequences of human avatars [S1].
*   **When not to use:** Not given in the sources.
## Background
LISA was introduced in April 2022 as a method specifically targeting the modeling of human hands [S1]. It emerged from the broader research area of neural radiance fields for 3D avatars, distinguishing itself by approximating hands as a collection of rigid parts rather than a continuous volume [S1]. It builds upon the MANO parametric hand model, using it to implicitly describe shape parameters via skeletal posture [S2]. This approach addresses the complexity of hand topology and the need for realistic appearance in hand avatars [S2].
## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
