# Deformation-Guided Neural Fields

Also called: Deformation Field NeRF, Morphable Model Guided NeRF, RigNeRF

## Overview
Deformation-Guided Neural Fields utilize a deformation field parametrized by a morphable 3D face model (3DMM) to map observed coordinates to a canonical space, enabling the creation of fully 3D face portraits with controllable pose and expression [S1]. This method sets itself apart from standard NeRF approaches that struggle with moving bodies by leveraging the structured priors of a 3DMM to guide the deformation MLP, ensuring robust handling of facial geometry variations [S1].

## How it works
The method extends the standard NeRF volume rendering pipeline by introducing a deformation field $\mathbf{D}$ that is explicitly guided by a morphable 3D face model [S1]. The core operation transforms a query point $\mathbf{x}$ at time $t$ (or expression/pose parameter) into a canonical coordinate $\mathbf{x}_0$ [S1].

**Inputs and Outputs:**
*   **Inputs:** 3D query coordinates $\mathbf{x} \in \mathbb{R}^3$, time/pose/expression parameters $\mathbf{p}$ (derived from the 3DMM), and viewing direction $\mathbf{d}$ [G].
*   **Outputs:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ [G].

**Data Structures:**
1.  **3DMM Parameters:** A vector of coefficients defining the shape and texture of the face, used to generate a canonical mesh or deformation guidance [S1].
2.  **Deformation MLP:** A neural network that takes observed coordinates and 3DMM parameters as input to predict the displacement or canonical coordinate [S1].
3.  **Appearance MLP:** A standard NeRF MLP that takes the deformed canonical coordinates and viewing direction to predict $\sigma$ and $\mathbf{c}$ [S1].

**Steps:**
1.  **3DMM Fitting:** Fit a 3DMM to the input image(s) to obtain shape, expression, and pose parameters [S1].
2.  **Deformation Prediction:** For a query point $\mathbf{x}$, the deformation field $\mathbf{D}$ predicts the displacement based on the 3DMM parameters [S1]. The canonical coordinate is computed as:
    $$ \mathbf{x}_0 = \mathbf{x} + \mathbf{D}_{\text{MLP}}(\mathbf{x}, \mathbf{p}) $$
    [S1]
3.  **Radiance Field Query:** The canonical coordinate $\mathbf{x}_0$ and viewing direction $\mathbf{d}$ are passed to the appearance MLP to obtain density $\sigma$ and color $\mathbf{c}$ [S1].
4.  **Volume Rendering:** Standard volume rendering is applied along the ray to compute the final pixel color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deformation_guided_nerf(query_point, viewing_direction, mmv_params):
    """
    query_point: (3,) float, 3D coordinate in world space
    viewing_direction: (3,) float, normalized view vector
    mmv_params: dict or tensor, 3DMM parameters (shape, expression, pose)
    """
    # Step 1: Compute canonical coordinate using deformation field guided by 3DMM
    # The deformation field D is an MLP conditioned on 3DMM parameters
    # The exact MLP architecture and forward pass are not specified in the sources [G]
    displacement = deformation_mlp(query_point, mmv_params)
    canonical_point = query_point + displacement

    # Step 2: Query appearance field (density and color) at canonical point
    # The exact MLP architecture and forward pass are not specified in the sources [G]
    density, color = appearance_mlp(canonical_point, viewing_direction)

    return density, color

def deformation_mlp(x, params):
    # Deformation MLP forward pass
    # Sources do not specify the exact architecture, weights, or activation functions [G]
    return x  # Actual displacement prediction requires trained MLP layers

def appearance_mlp(x, d):
    # Appearance MLP forward pass
    # Sources do not specify the exact architecture, weights, or activation functions [G]
    return 0.0, [0.0, 0.0, 0.0]  # Actual density and color prediction requires trained MLP layers
```

**Edge Cases and Pitfalls:**
*   **Fitting Errors:** If the 3DMM fitting is inaccurate (e.g., due to occlusions or extreme expressions), the deformation field may produce incorrect canonical coordinates, leading to artifacts [S1].
*   **Identity Preservation:** The method must balance expression deformation with identity preservation, as variants explicitly use dedicated modules to preserve identity data [S2].

## Subtopics

### [Canonical Face Space Transformation](13405-canonical-face-space-transformation.md)
Canonical Face Space Transformation normalizes world coordinates to a canonical face space using a rigid transform to address face shape variations between training data and real-world inputs, making the NeRF robust to geometry and pose variations. It addresses the challenge of rendering novel views of faces from a single frontal image by normalizing geometric variations across different subjects into a shared canonical space, allowing a single pre-trained NeRF model to be fine-tuned for individual subjects. It sets itself apart from methods that rely on detailed mesh priors or non-rigid deformation fields by using only a rigid alignment derived from a mean geometry, avoiding the need for mesh details during view synthesis.

### Mesh-anchored Hash Table Blendshapes
Mesh-anchored Hash Table Blendshapes is a 3D neural avatar system achieving real-time rendering with high fidelity and fine-grained control through mesh-anchored hash table blendshapes [S1]. Each vertex of a 3DMM mesh is linked to a local hash table, allowing for expression-dependent embeddings and localized facial deformations [S1]. Local blendshapes are combined using per-vertex weights predicted in UV space from driving signals [S1]. It uses a hash encoding with decoding MLP in a hybrid neural implicit field to predict color and density from 3D queries using volume rendering [S1].

### HiDe-NeRF
HiDe-NeRF is a neural radiation field technique for detailed, unobstructed dynamic head synthesis [S2]. It depicts a three-dimensional dynamic environment as a standard appearance field encompassing the standard source face, and uses a subtle deformation field that mimics the primary pose and expression [S2]. HiDe-NeRF is equipped with a multi-scale generalized appearance module (MGA) and a streamlined expression-aware deformation module (LED) to enhance expression precision while preserving identity data [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides controllable pose and expression via 3DMM sliders; robust to geometry variations; suitable for virtual human avatars [S1].
*   **Limitations:** Relies on the accuracy of the 3DMM fitting; may struggle with non-facial regions or complex hair if not explicitly modeled [S1].
*   **When to use:** When controllable facial animation and identity preservation are required [S1, S2].
*   **When not to use:** For scenes with significant non-rigid deformation outside the face, or when high-fidelity hair rendering is critical without explicit modeling [S1].

## Background
Deformation-Guided Neural Fields were introduced as an innovation in the field of 3D face reconstruction and animation [S1]. RigNeRF, published in June 2022, pioneered the use of deformation fields MLP guided by a morphable 3D face model to create fully 3D face portraits with controllable pose and expression [S1]. This approach addressed the limitations of standard NeRF approaches that struggled with moving bodies, building on the mesh deformation approach of Neural Body which was able to interpolate between frames and poses [S1]. The paradigm of using a baseline skeleton or model equipped with an MLP-based deformation field was established by works such as A-NeRF (Feb 2021) and Animatable NeRF (May 2021), inspiring a large number of subsequent works [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
