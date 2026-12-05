# Blending scalar


## Overview
Blending scalar computes a scalar blending weight $\gamma$ using a 4-layer MLP with a hidden width of 128 [S1]. It takes the point distance $\|x - x'\|$, the dot product of the view direction and surface normal $w_i \cdot n$, and a neural roughness feature $\rho_r$ as input [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Point distance $\|x - x'\|$, dot product $w_i \cdot n$, neural roughness $\rho_r$ [S1].
*   **Output:** Scalar blending weight $\gamma$ [S1].

**Data Structures:**
*   **Blending MLP:** 4 layers, hidden width 128 [S1].
*   **Input Encoding:** The dot product $w_i \cdot n$ is encoded using 6 frequency bands [S1].
*   **Roughness MLP:** A separate 4-layer MLP (width 256) computes $\rho_r$ from input $x$, normal $n$, and geometric features $f_{geo}$, with $x$ encoded using 6 frequencies [S1].

**Steps:**
1.  Compute the dot product $w_i \cdot n$ and encode it with 6 frequencies [S1].
2.  Compute the neural roughness feature $\rho_r$ using the roughness MLP [S1].
3.  Pass the encoded dot product, distance $\|x - x'\|$, and $\rho_r$ into the blending MLP [S1].
4.  Return the MLP output as $\gamma$ [S1].

**Formulas:**
The blending scalar is defined as:
$$ \gamma(\|x - x'\|, w_i \cdot n, \rho_r) = \gamma $$
The neural roughness is defined as:
$$ f_{\Theta_r}(x, n, f_{geo}) = \rho_r $$

**Parameters:**
*   MLP Layers: 4 [S1].
*   MLP Width: 128 [S1].
*   Encoding Frequencies: 6 [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_blending_scalar(x, x_prime, w_i, n, f_geo, roughness_mlp, blending_mlp):
    # 1. Compute raw inputs
    dist = norm(x - x_prime)
    dot_prod = dot(w_i, n)
    
    # 2. Encode dot product with 6 frequencies (standard positional encoding [G])
    encoded_dot = positional_encoding(dot_prod, num_frequencies=6)
    
    # 3. Compute neural roughness via its dedicated MLP
    rho_r = roughness_mlp(x, n, f_geo)
    
    # 4. Forward pass through blending MLP (4 layers, width 128)
    gamma = blending_mlp(concat([encoded_dot, dist, rho_r]))
    return gamma
```

## Subtopics

### Appearance Representation
This variant, described in Implicit Neural Point Clouds (INPC), retrieves $M+1$ appearance features from a multi-resolution hash grid for each point [S2]. It differs from the standard blending scalar by explicitly modeling view-dependent color via Spherical Harmonics (SH) rather than computing a single scalar blend [S2].
*   **Feature Retrieval:** Retrieve $M+1$ features from a multi-resolution hash grid. Spherical contraction is applied to increase relative capacity near the scene center [S2].
*   **Opacity Conversion:** The first feature $x$ is converted to opacity $\alpha_h \in [0, 1]$ using $\alpha_h = 1 - e^{-e^x}$ [S2].
*   **SH Evaluation:** The remaining $M$ features serve as coefficients for SH evaluation to produce a view-dependent feature [S2].
*   **Background Model:** A small MLP computes a 4D background feature per pixel using the SH-encoded viewing direction [S2].
*   **Parameters:** $M=36$ (SH degree 2, 4D output features) [S2].

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are not given in the sources.

## Background
The method originates from Photometric Inverse Rendering with Shading Cues Modeling (PIR) [S1]. It is used to model shading cues in the joint optimization of geometry and lighting [S1].

## Sources
[S1] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S2] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
