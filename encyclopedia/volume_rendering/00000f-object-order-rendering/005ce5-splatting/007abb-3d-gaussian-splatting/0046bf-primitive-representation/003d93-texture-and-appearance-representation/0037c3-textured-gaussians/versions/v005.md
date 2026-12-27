# Textured Gaussians
## Overview
Textured Gaussians replace the standard spherical harmonic (SH) coefficients used for view-dependent color in 3D Gaussian Splatting with explicit 2D textures mapped onto each primitive [S1, unofficial]. This method captures high-frequency appearance details without requiring an increase in the number of primitives [S1, unofficial]. It sets itself apart from sibling methods like View-Dependent Appearance Representations by utilizing spatial UV sampling rather than directional basis functions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $i$, each defined by geometric parameters (mean $\mathbf{\mu}_i$, covariance $\mathbf{\Sigma}_i$), opacity $\alpha_i$, a 2D texture image $T_i$, and local UV coordinates $\mathbf{u}_i = (u_i, v_i)$ [S1, unofficial].
*   **Output:** A rendered 2D image computed via front-to-back alpha-blending [G].

**Data Structures:**
*   **Texture $T_i$:** A 2D image array (e.g., RGB or RGBA) associated with Gaussian $i$ [S1, unofficial].
*   **UV Coordinates $\mathbf{u}_i$:** A 2D vector $(u_i, v_i) \in [0, 1]^2$ stored per Gaussian, representing the sampling location on $T_i$ [S1, unofficial].

**Steps:**
1. **Rasterization:** Project each Gaussian $i$ to 2D screen space using the camera projection matrix and the 3D-to-2D covariance transformation [G]. Sort Gaussians front-to-back based on depth [G].
2. **UV Sampling:** For each Gaussian $i$, retrieve its associated texture $T_i$ and UV coordinates $\mathbf{u}_i$ [S1, unofficial].
3. **Color Computation:** Sample the color $c_i$ from the texture $T_i$ at the location $\mathbf{u}_i$ [S1, unofficial]. This is typically done using bilinear interpolation:
   $$c_i = T_i(\mathbf{u}_i)$$
   Unlike spherical harmonic methods, $c_i$ is static with respect to the viewing direction $\mathbf{v}$ for a given Gaussian, assuming the texture encodes the appearance directly [S1, unofficial]. If view-dependence is required, it must be encoded within the texture itself or via additional parameters [G].
4. **Alpha Blending:** Compute the final pixel color $C(p)$ using the standard front-to-back alpha-blending equation, where $c_i$ is the sampled texture color:
   $$C(p) = \sum_{i \in \text{sorted}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$$
   [G]

**Parameters:**
*   **UV Mapping:** The method assumes pre-computed or learned UV coordinates $\mathbf{u}_i$ [S1, unofficial]. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **UV Mapping Computation:** Computing UV coordinates for complex scenes may require additional networks or proxy meshes, as implemented in variants like Texture-GS and 3DGM [S2, unofficial].
*   **Degenerate Input:** If a Gaussian has no associated texture or invalid UV coordinates, the color contribution $c_i$ is undefined [G].

## Subtopics

### Texture-GS
A method that disentangles the geometry and appearance of 3DGS [S2, unofficial]. It learns a UV mapping network for points near the underlying surface, enabling manipulation such as texture painting and texture swapping [S2, unofficial].

### 3DGM
A method that represents a 3D scene with a proxy mesh with fixed UV mapping where Gaussians are stored on the texture map [S2, unofficial]. This disentangled representation allows animation and texture editing [S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** The method enables high-frequency appearance details without increasing the number of primitives [S1, unofficial]. It also allows explicit texture editing and manipulation [S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Use when high-frequency spatial appearance details are required without increasing primitive count [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Textured Gaussians abandon spherical harmonic coefficients in favor of explicit 2D textures mapped onto each primitive [S1, unofficial]. This approach enables high-frequency appearance details without increasing the number of primitives [S1, unofficial]. It aligns with a broader trend of disentangling geometry and appearance in 3D Gaussian representations [S2, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
