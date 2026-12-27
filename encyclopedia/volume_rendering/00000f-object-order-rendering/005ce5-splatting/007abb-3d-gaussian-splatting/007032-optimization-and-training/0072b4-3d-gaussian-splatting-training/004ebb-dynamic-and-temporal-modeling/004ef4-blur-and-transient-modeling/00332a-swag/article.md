# SWAG

Also called: SWAG: Unsupervised Transient Gaussian Splatting, Unsupervised Transient Gaussians

## Overview
SWAG is a method for unsupervised transient Gaussian splatting that extends 3D Gaussian Splatting (3DGS) by conditioning Gaussians on learned appearance embeddings and training unsupervised transient Gaussians to ignore occluders [S1][S2, unofficial]. It yields state-of-the-art results on diverse photo scenes by mitigating transient effects that typically degrade reconstruction quality in casual captures [S1][S2, unofficial].

## How it works
SWAG builds on [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md) [G].

**Inputs and Outputs:**
*   **Input:** A set of images from a casual capture session [G].
*   **Output:** A set of 3D Gaussians representing the static scene geometry and appearance, with transient elements (occluders, people, moving objects) suppressed [S1][S2, unofficial].

**Data Structures:**
The method maintains the standard 3DGS Gaussian representation: position $\mathbf{x}$, covariance $\mathbf{\Sigma}$ (or rotation $\mathbf{R}$ and scale $\mathbf{s}$), opacity $\alpha$, and spherical harmonic coefficients for color $\mathbf{c}$ [G]. Additionally, it introduces:
1.  **Learned Appearance Embeddings:** A latent vector $\mathbf{e}$ associated with each Gaussian or view, used to condition appearance [S1][S2, unofficial].
2.  **Transient Gaussians:** A separate set of Gaussians or a transient component within the standard Gaussians that are optimized to capture occluders and transient distractors, effectively ignoring them during the final static scene reconstruction [S1][S2, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussians from the input images using standard 3DGS initialization techniques (e.g., SfM points) [G].
2.  **Appearance Conditioning:** Condition the Gaussian appearance on learned appearance embeddings [S1][S2, unofficial]. This allows the model to disentangle static scene appearance from transient variations [G].
3.  **Transient Gaussian Training:** Train unsupervised transient Gaussians [S1][S2, unofficial]. These are optimized to capture occluders and transient effects [S1][S2, unofficial]. The key mechanism is to ensure these transient components do not contribute to the final static scene representation, effectively "ignoring" occluders [S1][S2, unofficial].
4.  **Optimization:** Optimize the static Gaussians and their embeddings to reconstruct the input images, while the transient Gaussians absorb the residual errors caused by occluders and moving objects [S1][S2, unofficial]. This is done without explicit segmentation masks (unsupervised) [S1][S2, unofficial].
5.  **Rendering:** Render the final image using only the static Gaussians, excluding the transient components [G].

**Formulas:**
The rendering equation remains similar to 3DGS, but the final color $\mathbf{C}$ is computed from the static Gaussians $\mathcal{G}_{static}$ [G]:
$$ \mathbf{C} = \sum_{i \in \mathcal{G}_{static}} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
The transient Gaussians $\mathcal{G}_{transient}$ are optimized to minimize the reconstruction error but are excluded from the final rendering [S1][S2, unofficial].

**Parameters:**
*   Learning rate for Gaussians: Standard 3DGS values [G].
*   Learning rate for embeddings: Not given in the sources [G].
*   Number of transient Gaussians: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Standard 3DGS precision issues apply [G].
*   **Boundaries:** Transient objects near the camera may be harder to separate [G].
*   **Degenerate Input:** Highly dynamic scenes may leave residual artifacts if the transient Gaussians are insufficient [G].

## Subtopics

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Yields state-of-the-art results on diverse photo scenes [S1][S2, unofficial].
*   **Scaling:** Not given in the sources [G].
*   **Strengths:** Robust to transient distractors in casual captures; unsupervised (no masks needed) [S1][S2, unofficial].
*   **Limitations:** Requires careful tuning of transient vs. static components; may struggle with highly dynamic scenes [G].
*   **When to use:** Casual photo captures with occluders or moving people [G].
*   **When not to use:** Scenes with significant dynamic content that is part of the desired output [G].

## Background
SWAG was introduced as an extension to 3D Gaussian Splatting to handle transient effects in unstructured photo collections [S1][S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
