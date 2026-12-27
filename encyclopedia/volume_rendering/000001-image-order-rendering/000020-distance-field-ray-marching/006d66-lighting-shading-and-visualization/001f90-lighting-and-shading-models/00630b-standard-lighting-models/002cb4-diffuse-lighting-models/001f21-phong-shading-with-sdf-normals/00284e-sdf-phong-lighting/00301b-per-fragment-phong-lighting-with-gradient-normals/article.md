# Per-Fragment Phong Lighting with Gradient Normals

Also called: Gradient-based Phong Shading, Phong Lighting with Gradient Normals, Phong Shading with Gradient Normals

## Overview
This method applies per-fragment Phong or Gouraud shading to volume rendering by estimating surface normals from the gradient of the scalar field [S1, S2]. It solves the problem of visual flatness in unlit volume data by providing a "realistic" 3D impression through directional lighting [S2]. Unlike its sibling [Phong Shading with Boundary Enhancement and Facing Subtraction](15408-phong-shading-with-boundary-enhancement-and-facing-subtracti.md), which modulates fragment alpha based on gradient magnitude and view direction for silhouette enhancement, this method relies strictly on the gradient for the normal vector and a standard dot-product diffuse and specular model [S1, S2]. It builds on [SDF Phong Lighting](4260-sdf-phong-lighting.md) by deriving normals from scalar field gradients instead of explicit SDF normals [S1].

## How it works
**Inputs:**
*   Scalar field $V$ (density values) [S2].
*   Threshold value $T$ (selects density region for shading) [S2].
*   Light vector $\mathbf{l}$ (moves with the view vector) [S2].
*   Interpolation mode: Nearest neighbor or trilinear [S2].
*   Highlight flag: Boolean to enable specular highlights [S2].

**Outputs:**
*   Shaded color for each fragment or voxel where density exceeds $T$ [S2].

**Data Structures:**
*   Scalar field $V$: Array of density values ranging from 0 to 4095 [S2].
*   Gradient $\nabla V$: Estimated via finite differences of $V$ [G].

**Steps:**
1.  **Gradient Calculation:** For each fragment, calculate the normal vector $\mathbf{n}$ as the gradient of the scalar field at that position [S2].
    $$ \mathbf{n} = \nabla V(x, y, z) $$
    [G] The gradient is normalized to unit length: $\mathbf{n} \leftarrow \mathbf{n} / \|\mathbf{n}\|$. If $\|\mathbf{n}\| \approx 0$, the normal is undefined and a default direction or no shading is applied [G].

2.  **Threshold Check:** Determine if the current density value $V(x,y,z)$ exceeds the threshold $T$ [S2]. Shading is applied only if $V(x,y,z) > T$ [S2].

3.  **Lighting Calculation:** Calculate the shading color using the Phong or Gouraud model [S2].
    *   **Diffuse Component:** Calculate the dot product between the normal $\mathbf{n}$ and the light vector $\mathbf{l}$ [S2].
        $$ C_{diffuse} = \max(0, \mathbf{n} \cdot \mathbf{l}) $$
    *   **Specular Component (Optional):** If highlights are enabled, calculate the specular reflection based on the view vector $\mathbf{v}$, light vector $\mathbf{l}$, and normal $\mathbf{n}$ using the Phong reflection model [S2].
        $$ \mathbf{r} = 2(\mathbf{n} \cdot \mathbf{l})\mathbf{n} - \mathbf{l} $$
        $$ C_{specular} = \max(0, \mathbf{r} \cdot \mathbf{v})^{\alpha} $$
        where $\alpha$ is the shininess exponent (Not given in the sources) [G].
    *   **Total Color:** Combine ambient, diffuse, and specular components [G]. The base color is derived from the scalar field value [S2].

4.  **Interpolation:** Use nearest neighbor or trilinear interpolation to calculate the shading colors [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_shading(fragment_pos, scalar_field, threshold, light_vec, view_vec, use_highlights, interp_mode):
    # 1. Gradient Calculation
    grad = compute_gradient(fragment_pos, scalar_field, interp_mode)
    norm = normalize(grad)
    if norm is None:
        return base_color(fragment_pos)  # Fallback for zero gradient [G]

    # 2. Threshold Check
    density = sample_density(fragment_pos, scalar_field, interp_mode)
    if density <= threshold:
        return base_color(fragment_pos)  # No shading below threshold [S2]

    # 3. Lighting Calculation
    diffuse = max(0.0, dot(norm, light_vec))
    color = base_color(fragment_pos) * diffuse

    if use_highlights:
        reflect_vec = 2.0 * dot(norm, light_vec) * norm - light_vec
        specular = max(0.0, dot(reflect_vec, view_vec)) ** alpha
        color += specular

    return color
```

**Parameters:**
*   Threshold $T$: Ranges from 0 to 4095 [S2].
    *   Typical value for skin: ~400 [S2].
    *   Typical value for bones: ~1700 [S2].
    *   Typical value for teeth: 3200 [S2].
*   Light Vector $\mathbf{l}$: Moves with the view vector [S2].

**Edge Cases:**
*   Zero gradient: If $\nabla V = 0$, the normal is undefined and requires a fallback guard [G].
*   Threshold boundary: Shading is discontinuous at $T$ because voxels below $T$ receive no shading [S2].

## Subtopics

### [Diffuse Lighting for Volume Ray Casting](6760-diffuse-lighting-for-volume-ray-casting.md)
Uses gradient-based normals for Lambertian diffuse shading only. Choose when only diffuse illumination is needed.

### [Phong Shading with Boundary Enhancement and Facing Subtraction](15408-phong-shading-with-boundary-enhancement-and-facing-subtracti.md)
Modulates alpha based on gradient magnitude and view direction. Choose when silhouette enhancement and boundary effects are required.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of fragments or voxels processed [S2]. Gradient calculation requires sampling neighbors, increasing the constant factor [G].
*   **Memory Complexity:** Requires storage for the scalar field and potentially on-the-fly gradient calculation [S2].
*   **Strengths:** Provides a realistic 3D impression; simple to implement; supports interactive performance with pre-integration [S1, S2].
*   **Limitations:** Only one tissue type can be visualized at once with shading, unlike full volume rendering [S2]. Gradient-based normals may be noisy in low-resolution or noisy data [G].
*   **When to use:** When a realistic 3D view of a specific tissue type is needed [S2].
*   **When not to use:** When multiple tissue types with varying opacities need to be visualized simultaneously (use Volume Rendering instead) [S2].

## Background
The method is used in medical visualization for enhancing the perception of structures like skin, bones, and teeth by applying threshold-based shading [S2]. It is integrated into volume visualization interfaces that support flexible transfer function design [S1].

## Sources
[S1] Volume visualization and exploration through flexible transfer function design, https://doi.org/10.1016/j.cag.2008.04.004, fetched 2026-10-27
[S2] VOLUME RENDERING Application by Thomas Lidy, https://www.cg.tuwien.ac.at/courses/Visualisierung/2001-2002/Ergebnisse/Beispiel1/LidyT/description.html, fetched 2026-10-29
