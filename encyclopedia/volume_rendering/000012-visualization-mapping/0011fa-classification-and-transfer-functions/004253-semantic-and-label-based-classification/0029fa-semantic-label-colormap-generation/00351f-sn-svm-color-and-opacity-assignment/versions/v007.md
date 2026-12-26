# SN-SVM Color and Opacity Assignment

Also called: HSV-based Color Assignment with Gradient Factor, Image-centric Color and Opacity Assignment

## Overview
A method for assigning color (Hue, Saturation, Value) and opacity to voxel groups identified by SN-SVM classification, designed to enhance visual aesthetics, contrast, and boundary details without ad-hoc user input [S1]. It sets itself apart from standard transfer function mapping by deriving hue variation from local gradient magnitudes and saturation/opacity from spatial variance, rather than relying on scalar value thresholds or user-defined curves [S1]. Unlike [Label Color Assignment](15610-label-color-assignment.md), which may assign static colors, this method modulates hue and opacity dynamically based on geometric features within each classified group [S1].

## How it works
**Inputs:**
- A 3D volume dataset [S1].
- A classification result from SN-SVM, defining $Z$ distinct voxel groups [S1].
- For each group $i$ ($i = 1, \dots, Z$), the set of voxels belonging to it [S1].
- User-selected hue templates (Type V, L, T, or X) and their rotation angles [S1].

**Outputs:**
- An RGBA texture where each voxel contains an RGB color and an opacity value [S1].

**Data Structures:**
- Not given in the sources.

**Steps:**
1. **Compute Gradient Magnitude:** For each voxel $v$, compute gradient components $G_x, G_y, G_z$ along the X, Y, and Z directions, then calculate the 3D gradient magnitude: $G_v = \sqrt{G_x^2 + G_y^2 + G_z^2}$ [S1].
2. **Determine Hue Ranges:** Select a hue template and rotate it to a base position [S1]. For each of the $Z$ user-selected voxel groups, define a hue range $[\xi_{li}, \xi_{hi}]$ where $\xi_{hi} - \xi_{li} = 18^\circ$ (5% of the hue wheel) to allow boundary enhancement [S1].
3. **Calculate Spatial Variance:** For each group $i$, compute the spatial variance $\sigma_i^2$ of its voxels [S1]. Groups with smaller $\sigma_i^2$ occupy a smaller viewing area [S1].
4. **Compute Gradient Factor ($z_v$):** For each voxel $v$ in group $i$, normalize its gradient magnitude by the maximum gradient magnitude within that group: $z_v = G_v / \max_{u \in \text{Group}_i} G_u$ [S1].
5. **Calculate Hue ($H_{iv}$):** Assign a hue value to each voxel $v$ in group $i$ based on its gradient factor: $H_{iv} = \xi_{li} + (\xi_{hi} - \xi_{li}) \cdot z_v$ [S1].
6. **Calculate Saturation ($S_i$):** Compute the saturation for group $i$ based on its spatial variance: $S_i = 1 / (1 + \sigma_i^2)$ [S1].
7. **Calculate Opacity ($O_{iv}$):** Compute the base opacity for voxel $v$ in group $i$ using the group's spatial variance and the voxel's gradient factor: $O_{iv} = \left(1 - \frac{\sigma_i^2}{\max_j(\sigma_j^2)}\right) \cdot (1 + z_v)$ [S1]. The source text contains a typographical error in the printed formula but explicitly states that "voxel groups with smaller spatial variances will be assigned higher opacity values," requiring the corrected normalized form [S1].
8. **Scale Opacity:** Scale all calculated $O_{iv}$ values to the range $[0.2, 1.0]$ to prevent complete transparency [S1].
9. **Convert to RGBA:** Convert the HSV triplets $(H_{iv}, S_i, V)$ to RGB [S1]. The Value channel $V$ is set to a constant high value (e.g., 1.0) as it is not modulated by the method [G]. Append the scaled opacity to generate RGBA quadruples [S1].
10. **Render:** Pass the RGBA texture to the rendering stage (e.g., VTK GPU renderer) for direct volume rendering [S1].

**Formulas:**
- Gradient magnitude: $G_v = \sqrt{G_x^2 + G_y^2 + G_z^2}$, where $G_x, G_y, G_z$ are gradient values along the X, Y, and Z directions respectively [S1].
- Gradient factor: $z_v = G_v / \max_{u \in \text{Group}_i} G_u$, where $z_v$ is the normalized gradient factor for voxel $v$ and $\max_{u \in \text{Group}_i} G_u$ is the maximum gradient magnitude within group $i$ [S1].
- Hue assignment: $H_{iv} = \xi_{li} + (\xi_{hi} - \xi_{li}) \cdot z_v$, where $i = 1, \dots, Z$ [S1].
- Saturation: $S_i = 1 / (1 + \sigma_i^2)$, where $\sigma_i^2$ is the spatial variance of group $i$ [S1].
- Opacity: $O_{iv} = \left(1 - \frac{\sigma_i^2}{\max_j(\sigma_j^2)}\right) \cdot (1 + z_v)$, where $\max_j(\sigma_j^2)$ is the maximum spatial variance among all groups [S1].

**Parameters:**
- $\eta$: A parameter controlling the direction of the separating hyperplane in the SN-SVM classifier. Set to 0.3 through experiments [S1].
- Hue Range Width: $18^\circ$ (5% of the hue wheel) [S1].
- Opacity Floor: $0.2$ [S1].

**Pitfalls:**
- Using a single hue value per group fails to reveal inner structures; the gradient factor $z_v$ is essential for boundary enhancement [S1].
- Pre-classification DVR (passing RGBA directly) speeds up rendering but prevents post-classification techniques that might offer better visuals, such as interpolating scalar values before classification [S1].
- Adapting to post-classification pipelines requires storing group IDs and max gradient magnitudes in 3D textures, causing slower rendering due to dependent table lookups [S1].

## Subtopics

### Enhanced Surface Visualization
A technique where features are assigned distinct surface colors to assist in tracking over multiple time-steps and preventing confusion between nearby features [S2, unofficial]. For coalesced features, color them to match the larger source feature or mix colors (e.g., red and blue combine into purple) [S2, unofficial]. For bifurcated features, color them to match the parent feature [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method uses pre-classification DVR to speed up computational time compared to post-classification pipelines [S1].
- **Memory Complexity:** Not given in the sources. Adapting to post-classification pipelines requires additional 3D textures to store group IDs for each voxel and maximum gradient magnitude for each group [S1].
- **Performance:** Uses pre-classification DVR, passing RGBA directly to the GPU for real-time updates [S1]. This is faster than post-classification pipelines which require dependent table lookups [S1].
- **Strengths:** Enhances boundary details and inner structures via gradient-based hue modulation; automatic color selection based on color harmony theory; real-time feedback [S1].
- **Limitations:** Assumes the volume will be viewed as a whole; dynamic changes in viewing parameters (cuts, zoom) may require dynamic updates of color/opacity values which are not explicitly detailed in the pipeline [S1].

## Background
Originated in the context of image-centric direct volume rendering approaches [S1]. The method utilizes SN-SVM (Sparse Network-based Support Vector Machine) for classification, which is more sparse than classical SVM and allows for efficient numerical methods [S1]. The color assignment theory is based on color harmonization [S1]. The approach was implemented using Visualization Toolkit (VTK) [S1].

## Sources
[S1] A Novel Image-Centric Approach Toward Direct Volume Rendering, https://doi.org/10.1145/3152875, fetched 2026-10-29
[S2] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
