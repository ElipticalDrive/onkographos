# iVR-GS Relighting via Gaussian Primitives

Also called: iVR-GS

## Overview
iVR-GS is a relighting method for volume visualization (VolVis) scenes that leverages editable 3D Gaussian primitives to decouple geometry from lighting effects [S1]. It enables flexible exploration and real-time editing of lighting direction without requiring access to the original volume data [S1]. Unlike linear interpolation (LERP) of rendered images, which fails to produce faithful relighting results, iVR-GS models the underlying geometry information to ensure accurate shading transitions [S1].

## How it works
**Inputs:** A trained iVR-GS scene representation consisting of composable and editable Gaussian primitives [S1]. The primitives contain shading attributes (ambient, diffuse, specular coefficients, shininess, and offset color) as defined in the parent method [S1].
**Outputs:** A sequence of rendered images with varying lighting conditions [S1].

**Data Structures:**
The scene is represented by a set of 3D Gaussian primitives [S1]. Each primitive $i$ is defined by:
- Position $\mathbf{\mu}_i$
- Covariance $\mathbf{\Sigma}_i$ (or scale and rotation) [S1]
- Opacity $\alpha_i$
- Shading coefficients: Ambient ($c_{a,i}$), Diffuse ($c_{d,i}$), Specular ($c_{s,i}$), Shininess ($k_{s,i}$) [S1]
- Offset color ($c_{o,i}$) [S1]

**Parameters:**
- Light source trajectory: Polar angle $\theta$ varies from $-90^\circ$ to $90^\circ$ [S1].
- Azimuthal angle $\phi$: Kept constant and aligned with the camera view [S1].
- Sampling: 180 images uniformly sampled along the light source trajectory from bottom to top [S1].

**Steps:**
1. **Initialize Lighting:** Set the azimuthal angle of the light source $\phi_L$ equal to the camera's azimuthal angle $\phi_C$ [S1].
2. **Define Trajectory:** Define the polar angle $\theta_L$ of the light source to range from $-90^\circ$ (bottom) to $90^\circ$ (top) [S1].
3. **Sample Views:** Uniformly sample $N=180$ distinct polar angles $\theta_L^{(j)}$ for $j=1 \dots N$ [S1].
4. **Render:** For each sampled light direction, render the scene using the Gaussian primitives and the Blinn-Phong lighting model [S1].
5. **Output:** Collect the rendered images to form the relighting sequence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relight_igvr_gs(scene_primitives, camera_azimuth, num_samples=180):
    """
    Relights a scene represented by iVR-GS Gaussian primitives.
    """
    images = []
    # Polar angle ranges from -90 to 90 degrees
    polar_angles = [math.radians(-90 + j * 180 / (num_samples - 1)) for j in range(num_samples)]
    
    for theta_rad in polar_angles:
        # Light direction: azimuth matches camera, polar angle varies
        # Convert spherical coordinates to Cartesian vector (elevation from horizon)
        light_dir = (math.cos(theta_rad) * math.cos(camera_azimuth),
                     math.cos(theta_rad) * math.sin(camera_azimuth),
                     math.sin(theta_rad))
        
        # Render scene using Blinn-Phong model with current light direction
        image = render_gaussian_scene(scene_primitives, light_dir)
        images.append(image)
        
    return images

def render_gaussian_scene(primitives, light_dir):
    """
    Renders the scene using Gaussian splatting and Blinn-Phong shading.
    """
    # Sources do not provide the exact rasterization and per-pixel Blinn-Phong shading implementation [G].
    pass
```

**Edge Cases and Pitfalls:**
- **Lighting Model Limitations:** iVR-GS uses the Blinn-Phong model [S1]. It may encounter challenges when handling VolVis scenes that require different lighting models, necessitating a redesign of the lighting representation [S1].
- **LERP Failure:** Linear interpolation of the first and last images fails to produce faithful relighting results because it ignores geometry information [S1].

## Subtopics

### [Editable Gaussian Representation](7495-editable-gaussian-representation.md)
Editable Gaussian Representation extends 3D Gaussian Splatting by augmenting primitives with shading attributes (ambient, diffuse, specular coefficients, shininess, and offset color) to enable explicit, real-time editing of color, lighting magnitude, and lighting direction in volume visualization scenes. It distinguishes itself from standard differentiable rendering by decoupling the base appearance (palette color) from view-dependent shading effects, allowing users to modify scene aesthetics without retraining the underlying geometry.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** iVR-GS produces higher-quality reconstruction results compared to Plenoxels, CCNeRF, and base 3DGS [S1]. It supports real-time scene editing [S1].
- **Strengths:** Supports flexible exploration without access to volume data; composable and editable Gaussian primitives [S1].
- **Limitations:** Relies on the Blinn-Phong model, which may not suit all VolVis scenes; extra training costs may require remote workstations or clusters for generating new DVR images during training [S1].
- **When to use:** When real-time relighting and editing of VolVis scenes are required, and the scene can be represented by Gaussian primitives with Blinn-Phong shading [S1].
- **When not to use:** When the scene requires a lighting model other than Blinn-Phong, or when high accuracy is needed without the ability to redesign the lighting representation [S1].

## Background
iVR-GS (Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting) is a novel NVS (Novel View Synthesis) framework designed for VolVis scenes [S1]. It was presented to overcome existing NVS limitations by leveraging numerous composable and editable Gaussian primitives [S1]. The method builds on the principles of 3D Gaussian Splatting and differentiable rendering, extending them with explicit shading attributes for relighting [S1].

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
