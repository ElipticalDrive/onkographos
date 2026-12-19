# Gaussian Head Avatar (GHA)
## Overview
Gaussian Head Avatar (GHA) is a neural rendering method for dynamic head avatars that predicts 3D Gaussian positions based on facial expression and head pose, alongside a color MLP [S1][S2, unofficial]. It distinguishes itself from sibling methods like Gaussian Avatars by using MLPs and a deformation module to predict Gaussian positions rather than optimizing per-triangle Gaussians constrained to a parametric mesh [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Facial expression parameters, head pose parameters, and base 3D coordinates $\mathbf{p}_{base}$ from a parametric face model [S1][S2, unofficial].
*   **Outputs:** Deformed 3D Gaussian positions (means) $\boldsymbol{\mu}$ and color attributes $\mathbf{c}$ [S1][S2, unofficial].

**Data Structures:**
*   **Position MLP and Deformation Module:** A combined network structure that maps expression, pose, and base coordinates to deformed Gaussian means [S1][S2, unofficial].
*   **Color MLP:** A network that predicts color attributes for each Gaussian [S1][S2, unofficial].

**Steps:**
1.  **Position Prediction:** Input the facial expression parameters, head pose parameters, and base coordinates $\mathbf{p}_{base}$ into the position-predicting MLP and deformation module to compute the final 3D Gaussian mean $\boldsymbol{\mu}$ [S1][S2, unofficial].
    *   $\boldsymbol{\mu} = \text{Deform}(\text{MLP}_{\text{pos}}(\text{pose}, \text{expr}, \mathbf{p}_{base}))$ [S1][S2, unofficial].
2.  **Color Prediction:** The color MLP predicts the color $\mathbf{c}$ of each Gaussian, though its exact input variables are not detailed in the sources [S1][S2, unofficial].
3.  **Rendering:** Render the scene using 3D Gaussian Splatting with the predicted $\boldsymbol{\mu}$, $\mathbf{c}$, and other attributes (opacity, scale, rotation) [G].

**Parameters:**
*   **MLP Architecture:** Not given in the sources [S1][S2, unofficial].
*   **Gaussian Attributes:** Scale, rotation, and opacity are typically learned or predicted, but specific mechanisms are not detailed in the provided notes [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources [S1][S2, unofficial].

## Subtopics

### [Gaussian Head Avatar](17304-gaussian-head-avatar.md)
A variant that integrates a super-resolution network to enhance fidelity rather than relying solely on direct attribute optimization.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:** Not given in the sources [S1][S2, unofficial].
*   **Limitations:** Not given in the sources [S1][S2, unofficial].

## Background
GHA was introduced as an alternative to Gaussian Avatars, which optimizes Gaussians constrained to triangles of a FLAME model [S1][S2, unofficial]. GHA uses MLPs to predict Gaussian positions based on facial expression and head pose [S1][S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
