# Material Parameter Setting

Also called: Material Format, Material object fields, Standard Volume Material, vpSetMaterial

## Overview
Material Parameter Setting defines the data structures and API calls required to configure the optical and geometric properties of volumetric and surface materials for ray marching and volume rendering [S1, S2, S3]. It maps abstract physical or artistic properties, such as density, scattering color, and phase function, into a format that the rendering engine can sample during ray integration [S3].

## How it works
The method operates in two distinct paradigms depending on the rendering context: a structured object-based format for GPU-accelerated ray marching [S1] and a procedural API-based format for volume packers [S2].

### Inputs and Outputs
*   **Inputs**: Physical parameters (density, color, temperature), geometric flags (surface side), and texture descriptors [S1, S2, S3].
*   **Outputs**: A configured material object or state that is bound to the rendering pipeline for sampling during ray traversal [S1, S2, S3].

### Data Structures
#### 1. Material Object (GPU/Ray Marching Context)
Defined in [S1], this structure holds shading information. All texture descriptors are integers; a value of `-1` indicates the texture is unused (textureless) [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Material {
    float3 albedo;          // Linear floating-point RGB color
    float metalness;        // Range [0.0, 1.0]
    float roughness;        // Range [0.0, 1.0]
    float3 F0;              // Base reflectivity (linear float RGB)
    bool triplar;           // XZ planar vs. triplanar projection
    float normalStrength;   // Normal map intensity
    int albedoTex;          // Texture descriptor (-1 if unused)
    int normalTex;          // Texture descriptor (-1 if unused)
    int roughnessTex;       // Texture descriptor (-1 if unused)
    int metalnessTex;       // Texture descriptor (-1 if unused)
    int heightmapTex;       // Texture descriptor (-1 if unused, for displacement)
    int ambietTex;          // Texture descriptor (-1 if unused, for AO)
};
```

#### 2. VolPack Material State (API Context)
Defined in [S2], this is not a single struct but a set of properties managed via `vpSetMaterial` [S2].
*   **material_num**: Identifier for the material slot. Constants: `VP_MATERIAL0` through `VP_MATERIAL5` [S2].
*   **property**: The attribute to set. Options:
    *   `VP_AMBIENT`: Ambient reflection coefficients (R, G, B) [S2].
    *   `VP_DIFFUSE`: Diffuse reflection coefficients (R, G, B) [S2].
    *   `VP_SPECULAR`: Specular reflection coefficients (R, G, B) [S2].
    *   `VP_SHINYNESS`: Specular exponent (G and B arguments unused) [S2].
*   **surface_side**: Determines voxel selection based on gradient direction relative to the viewer [S2].
    *   `VP_EXTERIOR`: Voxels where gradient points towards viewer [S2].
    *   `VP_INTERIOR`: Voxels where gradient points away from viewer [S2].
    *   `VP_BOTH_SIDES`: All voxels [S2].
    *   *Note*: Meaning of Exterior/Interior can be reversed using `VP_REVERSE_SURFACE_SIDES` [S2].

### Numbered Steps
#### A. Object Construction (GPU Context)
1.  **Initialize Texture Descriptors**: Set all texture fields (`albedoTex`, `normalTex`, etc.) to `-1` to mark the material as textureless by default [S1].
2.  **Set Projection and Normal Strength**: Set texture projection mode to planar and `normalStrength` to `1.0` [S1].
3.  **Assign Core Properties**: Assign `albedo`, `metalness`, `roughness`, and `F0` values [S1].
    *   *Alternative Constructor*: If only `albedo`, `roughness`, and `metalness` are provided, set `F0` to the default base reflectance for non-metal dielectrics: `[0.04, 0.04, 0.04]` [S1].

#### B. API Configuration (VolPack Context)
1.  **Select Material Slot**: Identify the target material using `material_num` (`VP_MATERIAL0`–`VP_MATERIAL5`) [S2].
2.  **Set Optical Properties**: Call `vpSetMaterial` with the desired `property` (`VP_AMBIENT`, `VP_DIFFUSE`, `VP_SPECULAR`, `VP_SHINYNESS`) and corresponding RGB values [S2].
3.  **Define Surface Side**: Call `vpSetMaterial` with `surface_side` (`VP_EXTERIOR`, `VP_INTERIOR`, or `VP_BOTH_SIDES`) to determine which voxels are affected by the material properties [S2].

#### C. Standard Volume Material Configuration (High-Level Context)
Defined in [S3], this mode supports two operational paths: a fast path for classic shading (grid names typed directly) and a programmable path (input nodes attached) [S3].
1.  **Define Geometry (Volume Channel)**:
    *   Set the **Volume Channel** to the name of the VDB grid defining the volume's shape (almost always density) [S3].
    *   Set **Density** to multiply the volume channel grid, controlling the overall thick/thin character of the medium [S3].
2.  **Define Scattering**:
    *   Set **Scatter Color** to define what the volume reflects [S3].
    *   Set **Scatter Scale** to define how brightly the volume reflects [S3].
    *   Set **Anisotropy Mode** to choose the phase function:
        *   *Henyey-Greenstein*: Slider range -1 to +1 [S3].
        *   *Jendersie-d’Eon*: Specialist for clouds, modeling light passing through water droplets [S3].
3.  **Define Transparency**:
    *   Set **Transparency Color**: Implements per-wavelength travel distances [S3].
    *   Set **Transparency Depth**: Measured in centimeters [S3].
4.  **Define Emission (Fire/Explosions)**:
    *   Set **Emission Channel** to point to the temperature grid (often named 'temperature') [S3].
    *   Set **Emission Mode**:
        *   *Blackbody*: Converts temperatures to physically correct colors/intensities on the Kelvin scale (Deep red ~3,000 K to white/blue-white >9,000 K) [S3].
        *   *Color*: Uses a classic black-to-red-to-yellow gradient for art-directed fire, ignoring physics [S3].

### Formulas
*   **Formulas**: Not given in the sources.

### Parameters and Typical Values
*   **F0 Default**: `[0.04, 0.04, 0.04]` for non-metal dielectrics [S1].
*   **Anisotropy Range**: -1 to +1 (Henyey-Greenstein) [S3].
*   **Transparency Depth Unit**: Centimeters [S3].
*   **Blackbody Range**: ~3,000 K (deep red) to >9,000 K (white/blue-white) [S3].

### Edge Cases and Pitfalls
*   **Case Sensitivity**: Volume channel names are case-sensitive [S3].
*   **Surface Side Reversal**: The meaning of `VP_EXTERIOR` and `VP_INTERIOR` can be reversed using `VP_REVERSE_SURFACE_SIDES`, which must be accounted for when interpreting gradient directions [S2].
*   **Unused Arguments**: When setting `VP_SHINYNESS`, the `g` and `b` arguments in `vpSetMaterial` are unused [S2].
*   **Textureless Default**: Texture descriptors must be explicitly set to `-1` to ensure the material is treated as textureless; leaving them uninitialized may cause undefined behavior [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Context A: GPU Material Object Construction (from [S1])
def create_material(albedo, metalness, roughness, F0=None):
    """
    Creates a Material object.
    If F0 is not provided, defaults to [0.04, 0.04, 0.04].
    """
    if F0 is None:
        F0 = [0.04, 0.04, 0.04]
    
    material = {
        'albedo': albedo,
        'metalness': metalness,
        'roughness': roughness,
        'F0': F0,
        'triplar': False,
        'normalStrength': 1.0,
        'albedoTex': -1,
        'normalTex': -1,
        'roughnessTex': -1,
        'metalnessTex': -1,
        'heightmapTex': -1,
        'ambietTex': -1
    }
    return material

# Context B: VolPack API Calls (from [S2])
def set_volpack_material(vpc, material_num, property, surface_side, r, g, b):
    """
    Sets material properties for VolPack.
    property: VP_AMBIENT, VP_DIFFUSE, VP_SPECULAR, VP_SHINYNESS
    surface_side: VP_EXTERIOR, VP_INTERIOR, VP_BOTH_SIDES
    """
    # Source [S2] provides the C signature; the runtime handles the state update.
    # The arguments r, g, b are ignored if property is VP_SHINYNESS.
    pass 

# Context C: Standard Volume Setup (from [S3])
def setup_standard_volume(material_state, grid_name, density_mult, scatter_color, scatter_scale, 
                          anisotropy_mode, trans_color, trans_depth_cm, temp_grid_name, emission_mode):
    """
    Configures the Standard Volume Material.
    anisotropy_mode: 'Henyey-Greenstein' or 'Jendersie-dEon'
    emission_mode: 'Blackbody' or 'Color'
    """
    material_state.volume_channel = grid_name
    material_state.density = density_mult
    material_state.scatter_color = scatter_color
    material_state.scatter_scale = scatter_scale
    material_state.anisotropy_mode = anisotropy_mode
    material_state.transparency_color = trans_color
    material_state.transparency_depth = trans_depth_cm
    material_state.emission_channel = temp_grid_name
    material_state.emission_mode = emission_mode
```

## Subtopics

### [Volume Material Setup](6933-volume-material-setup.md)
Initializes the rendering state by creating and caching a `RawShaderMaterial` configured for transparent volumetric rendering. It differs from sibling methods by focusing exclusively on the binding and configuration of material resources (textures, uniforms) rather than traversal logic.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: The two-personality design of the Standard Volume Material allows for both high-performance fast paths (direct grid binding) and full programmability (node-based) [S3]. The VolPack API provides explicit control over surface sides and material slots [S2].
*   **Limitations**: The VolPack API is procedural and may lack the flexibility of node-based systems for complex procedural textures [S2]. The Standard Volume Material requires careful tuning of transparency depth relative to real-world scale to avoid incorrect tinting [S3].

## Background
*   **Material Object**: Originated in CUDA-based ray marching implementations for distance fields, providing a unified structure for PBR-like shading in volumetric contexts [S1].
*   **VolPack**: Part of the VolPack library, a standard for volume rendering in academic and legacy graphics pipelines, using a C-style API for material and light management [S2].
*   **Standard Volume Material**: Introduced in modern DCC software (e.g., Maxon Redshift) to bridge the gap between simulation data (VDB grids) and artistic control, supporting both physical (blackbody) and artistic (color ramp) emission modes [S3].

## Sources
[S1] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
[S2] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S3] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
