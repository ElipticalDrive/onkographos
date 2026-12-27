# Blinn-Phong Relighting
## Overview
Blinn-Phong Relighting adjusts scene illumination by scaling the parameters of the Blinn-Phong shading model [S1]. It addresses static lighting in neural or Gaussian scene representations by allowing dynamic modification of ambient, diffuse, and specular contributions without retraining the underlying geometry or appearance model [S1, S2].
## How it works
**Inputs:**
*   Scene representation (e.g., Gaussian primitives [S1] or neural hash encoding [S2]) containing albedo, normal, and optionally semantic fields [S1, S2].
*   Lighting parameters: ambient coefficient $k_a$, diffuse coefficient $k_d$, specular coefficient $k_s$, and specular exponent $\beta$ (or $k$) [S1, S2].
*   Light positions and directions [S2].
*   Camera position and viewing direction [G].

**Outputs:**
*   Rendered pixel color [G].

**Data Structures:**
*   The scene representation stores per-point or per-primitive attributes [S1, S2]. In UrbanIR [S2], these include albedo $\mathbf{a}$, normal $\mathbf{n}$, and semantic label $s$. In TexGS-VolVis [S1], primitives store opacity and color attributes that are modulated by lighting coefficients.
*   Lighting parameters are global scalars or per-light vectors [S1, S2].

**Steps:**
1.  **Retrieve Attributes:** For a given ray intersection point $\mathbf{x}(\mathbf{r})$, retrieve the surface normal $\mathbf{n}$, albedo $\mathbf{a}$, and semantic label $s$ from the scene representation [S2].
2.  **Compute Light Direction:** Calculate the normalized light direction $\mathbf{l}$ from $\mathbf{x}(\mathbf{r})$ to the light center $\mathbf{o}^i_L$ [S2].
3.  **Compute Half-Vector:** Calculate the half-vector $\mathbf{h}$ between the view direction $\mathbf{v}$ (from $\mathbf{x}$ to camera) and $\mathbf{l}$ [G].
4.  **Calculate Diffuse Radiance:** Compute the diffuse radiance $\mathbf{L}^i_{\text{dif}}$ using inverse-square distance decay and angular modulation $k$ [S2].
5.  **Calculate Specular Term:** Compute the specular intensity using the dot product of $\mathbf{n}$ and $\mathbf{h}$ raised to the exponent $\beta$ (or $\gamma$ from the semantic field for car regions) [S1, S2].
6.  **Scale Parameters:** Apply user-defined scaling factors to the base Blinn-Phong coefficients $k_a, k_d, k_s, \beta$ [S1].
7.  **Compute Final Color:** Combine the ambient, diffuse, and specular components with the albedo [S1, S2].

**Formulas:**
*   **Standard Blinn-Phong [G]:**
    $$ \mathbf{C} = k_a \mathbf{a} + k_d \mathbf{a} (\mathbf{n} \cdot \mathbf{l}) + k_s (\mathbf{n} \cdot \mathbf{h})^\beta $$
*   **UrbanIR Spotlight Diffuse Radiance [S2]:**
    $$ \mathbf{L}^i_{\text{dif}}(\mathbf{r}) = \frac{1}{\|\mathbf{o}^i_L - \mathbf{x}(\mathbf{r})\|^2} \left( l \cdot \mathbf{d}^i_L \right)^k $$
    where $l = \frac{\mathbf{o}_L^i - \mathbf{x}(\mathbf{r})}{\|\mathbf{o}^i_L - \mathbf{x}(\mathbf{r})\|}$ [S2].
*   **UrbanIR Night-time Shading [S2]:**
    $$ \mathbf{A}(\mathbf{r}) \left( \sum \mathbf{L}_{\text{dif}}^i \mathbf{D}_i \mathbf{V}_i + \mathbf{L}_{\text{amb}} \right ) + \sum_i \mathbf{L}^i_{\text{spec}} $$
    (Note: $\mathbf{D}_i$ and $\mathbf{V}_i$ are not defined in the sources [S2].)
*   **Sky Regions [S2]:** For $S(\mathbf{r}) \in \text{sky}$, $\mathbf{C}(\mathbf{r}) = \mathbf{L}_{\text{sky}}(\mathbf{r})$ [S2].

**Parameters:**
*   $k_a$: Ambient coefficient [S1].
*   $k_d$: Diffuse coefficient [S1].
*   $k_s$: Specular coefficient [S1].
*   $\beta$ or $k$: Specular exponent/shininess [S1, S2]. In UrbanIR, $k$ modulates spotlight intensity decay with angle [S2].
*   $\mathbf{o}^i_L$: Center of spotlight $i$ in $\mathbb{R}^3$ [S2].
*   $\mathbf{d}^i_L$: Direction of spotlight $i$ in $\mathbb{R}^3$ [S2].
*   $\gamma$: Specular strength inherited from semantic field for car regions in UrbanIR [S2].

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If $\mathbf{n}$ is zero or undefined, the specular term is zero [G].
*   **Back-facing Surfaces:** If $\mathbf{n} \cdot \mathbf{l} < 0$, the diffuse term should be zero [G].
*   **Precision:** Scaling parameters can lead to overexposure if not clamped [G].
*   **Semantic Dependency:** In UrbanIR, specular effects on cars depend on accurate semantic segmentation [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def norm(v):
    return math.sqrt(sum(x * x for x in v))

def normalize(v):
    n = norm(v)
    return [x / n for x in v] if n > 0 else [0.0, 0.0, 0.0]

def blinn_phong_relighting(x, n, albedo, semantic, o_L, d_L, k, k_a, k_d, k_s, beta, v, L_amb, L_sky, is_sky, use_semantic_gamma=False, gamma=1.0):
    if is_sky:
        return L_sky

    l = normalize([o_L[i] - x[i] for i in range(3)])
    h = normalize([v[i] + l[i] for i in range(3)])

    dist_sq = sum((o_L[i] - x[i])**2 for i in range(3))
    L_dif = (dot(l, d_L) ** k) / dist_sq

    spec = (dot(n, h) ** beta) if dot(n, l) > 0 else 0.0
    if use_semantic_gamma and semantic == "car":
        spec = (dot(n, h) ** gamma)

    diffuse_term = k_d * albedo * max(dot(n, l), 0.0)
    ambient_term = k_a * albedo
    specular_term = k_s * spec

    return ambient_term + diffuse_term + specular_term
```
## Subtopics

### UrbanIR Relighting
Simulates night-time scenes by defining headlights and street lights, illuminating the scene with specular and lens flare effects [S2]. It uses the Blinn-Phong model for specular reflection on car regions, inheriting the specular strength $\gamma$ from the semantic field [S2]. Outdoor relighting adjusts sun position/color and sky color [S2]. It uses a spotlight model with center $\mathbf{o}^i_L$ and direction $\mathbf{d}^i_L$, where diffuse radiance decays with distance and angle modulated by constant $k$ [S2]. Lens flares are approximated using image-based compositing [S2].

## Operating characteristics
*   **Time Complexity:** Real-time adjustability is supported by TexGS-VolVis [S1]. Computational cost per pixel is not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Real-time adjustability [S1]. Low computational cost and ease of implementation are not given in the sources.
*   **Limitations:** Non-physical specular term [G].
*   **When to Use:** Night-time simulation and artistic control [S2]. Real-time applications are supported by TexGS-VolVis [S1].
*   **When Not to Use:** Physically accurate rendering [G].
## Background
The method applies the standard Blinn-Phong shading model to neural or Gaussian scene representations for real-time editing [S1, S2]. It has been used in TexGS-VolVis for volume visualization editing [S1] and in UrbanIR for large-scale urban scene inverse rendering [S2].
## Sources
[S1] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30
[S2] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
