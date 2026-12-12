# DE-NeRF

Also called: Decomposed NeRF, Deformation-based Dynamic NeRF with Event Cameras

## Overview
DE-NeRF is a method for modeling rapidly moving and deforming scenes by combining RGB and event camera data [S1, unofficial]. It jointly optimizes camera poses and radiance fields, leveraging the high-speed, asynchronous nature of event cameras to capture visual changes alongside sparse RGB frames [S1, unofficial]. Unlike standard static NeRF variants, it explicitly decomposes the scene into geometric, diffuse, and specular components to enable relighting and appearance editing [S2].

## How it works
**Inputs:**
- Sparse RGB frames [S1, unofficial].
- Asynchronous event data (timestamped pixel-wise brightness change events) [S1, unofficial].
- Initial camera poses or parameters to be optimized [S1, unofficial].
- An environment map for lighting [S2].

**Outputs:**
- Optimized camera poses for each event timestamp [S1, unofficial].
- A decomposed radiance field representation (SDF, diffuse albedo, roughness, specular tint) [S2].
- Rendered novel views with physically-based shading [S2].

**Data Structures:**
1. **Signed Distance Field (SDF) Grid:** A 3D grid representing the scene geometry, trained from 2D images [S2].
2. **Geometric Features:** Latent vectors associated with the SDF grid [S2].
3. **Appearance Features:** Latent vectors associated with the SDF grid, storing diffuse reflection, roughness, and specular tint [S2].
4. **MLPs:** Pose Network mapping event timestamps to camera poses [S1, unofficial]; four Appearance MLPs predicting diffuse albedo, roughness, specular tint, and specular lighting [S2].

**Steps:**
1. **Geometric Reconstruction:** Train an SDF function using a set of 2D RGB images to reconstruct the scene geometry as a display grid [S2].
2. **Pose Estimation via Events:** Utilize a neural network to map event timestamps to camera poses, jointly optimizing these poses with the radiance field [S1, unofficial].
3. **Scene Decomposition:** Decompose the scene into geometric features and appearance features (diffuse reflection, roughness, specular tint) [S2].
4. **Feature Sampling:** For a sampling point $\mathbf{x}$, determine the distance $h$ from the point to the SDF grid [S2].
5. **Appearance Prediction:** Input geometric features, appearance features, and distance $h$ into four corresponding MLPs to predict diffuse albedo $\rho_d$, roughness value $\alpha$, specular tint (hue) $\mathbf{h}_s$, and specular lighting $\mathbf{c}_l$ via a dedicated specular lighting MLP $F_s$ [S2].
6. **Color Computation:** Calculate diffuse color $\mathbf{c}_d$ by integrating diffuse reflectance with the environment map [S2]. Calculate specular color $\mathbf{c}_s$ by multiplying specular lighting $\mathbf{c}_l$ with specular hue $\mathbf{h}_s$:
   $$ \mathbf{c}_s = \mathbf{c}_l \odot \mathbf{h}_s $$
   Calculate final color $\mathbf{c}$:
   $$ \mathbf{c} = \mathbf{c}_s + \mathbf{c}_d $$
7. **Rendering:** Render the scene using the computed color $\mathbf{c}$ and density derived from the SDF [S2].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
- Sparse RGB coverage may limit geometric reconstruction quality [S1, unofficial].
- Joint optimization of poses and fields increases training complexity [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** On NeRF Synthetic and Shiny Blender data sets, PSNR is 2 points higher than latest papers [S2].
- **Strengths:** Handles rapidly moving and deforming scenes; enables relighting and appearance editing; improves quality on shiny/specular surfaces [S1, unofficial][S2].
- **Limitations:** Requires both RGB and event camera data; joint optimization of poses and fields can be complex [S1, unofficial].

## Background
DE-NeRF was proposed to address the limitations of NeRF in dynamic scenes, particularly those with rapid motion [S1, unofficial]. It builds on the principles of differentiable volume rendering and extends them by incorporating event cameras for temporal resolution and decomposing the radiance field for physical accuracy [S1, unofficial][S2].

## Sources
[S1] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
