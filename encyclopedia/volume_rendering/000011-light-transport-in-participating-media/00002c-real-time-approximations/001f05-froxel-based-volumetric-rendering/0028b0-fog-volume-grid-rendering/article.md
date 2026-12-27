# Fog Volume Grid Rendering

Also called: FogMaterial volumetric fog integration, FogVolume Volumetric Rendering, Godot Volumetric Fog, froxel volumetric fog

## Overview
Fog Volume Grid Rendering is a technique that draws `FogVolume` and `FogMaterial` nodes into a froxel-based volumetric grid by adding their density, albedo, and emission to the froxels (grid cells) that the volume's shape covers [S1, unofficial]. It solves the problem of rendering local, non-uniform fog patches that global fog settings cannot produce, matching the behavior of Godot 4.6.3's volumetric fog system [S1, unofficial][S3]. It differs from sibling methods by focusing on injecting scene entities into the froxel grid [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of visible, unculled `FogVolume` entities with their associated `FogMaterial` properties (density, albedo, emission, shape, noise textures) [S1, unofficial]. Scene lights (directional, omni, spot) and ambient/sky data [S2, unofficial].
*   **Outputs:** A froxel grid (3D texture) containing accumulated density, scattering, and emission values, which is then sampled during the composite pass [S1, S2, unofficial].

**Data Structures:**
*   **FogVolume Row Texture:** Each visible volume is packed into a row texture (`fogVolumeRows.ts`) [S1, unofficial].
*   **Density Atlas:** Every density texture is stacked in depth into a single 3D texture (`fogDensityAtlas.ts`) because WebGL2 shaders cannot index a sampler array in a loop [S1, unofficial]. The stack holds floats once a density texture does [S1, unofficial].
*   **Froxel Grid:** A 3D grid where `width = size·ratio`, `height = size/ratio`, and `ratio = w/((w+h)/2)` [S2, unofficial].

**Numbered Steps:**

1.  **Froxel Range Calculation:** Determine which froxels a volume covers by porting the froxel range calculation from Godot's `fog.cpp` (lines 551-718) [S1, unofficial].
2.  **Density Texture Construction:**
    *   Build `NoiseTexture3D` density textures as a worker job [S1, unofficial].
    *   Decode imported 3D textures by cutting them into slices matching Godot's layered importer (`resource_importer_layered_texture.cpp:370-386`) [S1, unofficial].
    *   Decode `ImageTexture3D` sub-resources in every uncompressed format (8-bit, 16-bit, half, float, RGBA4444, RGB565, RGBE9995) using `Image::_get_color_at_ofs` logic [S1, unofficial].
    *   *Note:* Float texels upload raw as half-float because Godot gives a float format no sRGB view and WebGL2 always filters a half-float [S1, unofficial].
3.  **Volume Injection (Light Pass):**
    *   Pack each visible, unculled volume into the row texture [S1, unofficial].
    *   Add the volumes' fixed-point sums in the light pass using `fogVolumeShader.ts`, handling Godot's packed-colour overflow [S1, unofficial].
    *   Support all volume shapes: box, ellipsoid, cone, cylinder, and world [S1, unofficial].
    *   Apply height falloff, edge fade, negative density, and the default fog shader for volumes without a material [S1, unofficial].
4.  **Light and Ambient Injection:**
    *   **Medium Calculation:**
        $$ \text{scattering} = \text{linear}(\text{albedo}) \cdot \text{density} $$
        $$ \text{emission} = \text{linear}(\text{emission}) \cdot \text{emission\_energy} \cdot \text{density} $$
        [S2, unofficial]
    *   **Light Injection:** Use Henyey-Greenstein phase with $g = \text{anisotropy}$ [S2, unofficial].
        *   Directional lights: Inject with PSSM shadows [S2, unofficial].
        *   Omni lights: Inject with Godot's omni attenuation and atlas shadows [S2, unofficial].
        *   Spot lights: Inject with cone term and atlas shadows [S2, unofficial].
        *   Each light is multiplied by `light_volumetric_fog_energy` [S2, unofficial].
    *   **Ambient/Sky:** Inject only when `ambient_inject > 0` [S2, unofficial]. `gi_inject` acts only with VoxelGI or SDFGI [S2, unofficial].
5.  **Filtering and Integration:**
    *   Apply a 7-tap Gaussian filter on X then Y [S2, unofficial].
    *   Perform front-to-back Beer-Lambert integration per column [S2, unofficial].
6.  **Composite:**
    *   The surface shader samples the volume at $(\text{screen\_uv}, \text{pow}(-z/\text{length}, 1/\text{spread}))$ and combines it with depth fog [S2, unofficial].
    *   The sky pass mixes it in by `volumetric_fog_sky_affect` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_fog_volume_grid(volumes, lights, environment, grid_w, grid_h, grid_d):
    # Initialize froxel grid arrays for density, scattering, emission
    density_grid = [0.0] * (grid_w * grid_h * grid_d)
    scattering_grid = [0.0] * (grid_w * grid_h * grid_d)
    emission_grid = [0.0] * (grid_w * grid_h * grid_d)

    # 1. Froxel range calculation & volume injection
    for vol in volumes:
        # Compute covered froxel indices from shape/transform
        covered = compute_froxel_range(vol['shape'], vol['transform'], grid_w, grid_h, grid_d)
        for idx in covered:
            # Decode density texture (NoiseTexture3D, ImageTexture3D, or imported 3D)
            tex_data = decode_density_texture(vol['material']['density_texture'])
            noise_val = sample_3d_texture(tex_data, vol['transform'], idx)
            density = vol['material']['global_density'] * noise_val

            # Apply shape falloffs (height, edge fade, negative density)
            shape_factor = apply_shape_falloff(vol['shape'], vol['transform'], idx)
            density *= shape_factor

            # Medium calculation
            albedo = srgb_to_linear(vol['material']['color'])
            emission = srgb_to_linear(vol['material']['emission'])
            scattering = albedo * density
            emission_val = emission * vol['material']['emission_energy'] * density

            # Fixed-point sum accumulation (handles Godot's packed-colour overflow)
            density_grid[idx] += density
            scattering_grid[idx] += scattering
            emission_grid[idx] += emission_val

    # 2. Light injection
    for light in lights:
        phase = heney_greenstein(light['anisotropy'])
        # Shadows: PSSM for directional, atlas for omni/spot
        shadow = compute_shadow(light, grid_w, grid_h, grid_d)
        energy = light['volumetric_fog_energy']
        for idx in range(len(density_grid)):
            scattering_grid[idx] += phase * shadow * energy

    # 3. Ambient/Sky injection
    if environment['ambient_inject'] > 0:
        for idx in range(len(density_grid)):
            scattering_grid[idx] += environment['ambient_color'] * environment['ambient_inject']
    if environment['gi_inject'] and environment['gi_type'] in ['voxel', 'sdf']:
        for idx in range(len(density_grid)):
            scattering_grid[idx] += environment['gi_data'][idx]

    # 4. Filter and integration
    density_grid = apply_gaussian_7tap(density_grid, grid_w, grid_h, grid_d)
    scattering_grid = apply_gaussian_7tap(scattering_grid, grid_w, grid_h, grid_d)
    emission_grid = apply_gaussian_7tap(emission_grid, grid_w, grid_h, grid_d)

    # Front-to-back Beer-Lambert per column
    transmittance_grid = [1.0] * (grid_w * grid_h)
    for col in range(grid_w * grid_h):
        transmittance = 1.0
        for z in range(grid_d):
            idx = col * grid_d + z
            transmittance *= math.exp(-density_grid[idx])
        transmittance_grid[col] = transmittance

    return density_grid, scattering_grid, emission_grid, transmittance_grid

def compute_froxel_range(shape, transform, w, h, d):
    # Port froxel range calculation from Godot fog.cpp:551-718
    # Returns list of froxel indices covered by the volume's shape and transform
    return [] # Sources do not give the exact grid intersection math; standard AABB logic applies [G]

def decode_density_texture(tex):
    # Decodes NoiseTexture3D, ImageTexture3D, or imported 3D texture into a 3D array
    # Handles 8-bit, 16-bit, half, float, RGBA4444, RGB565, RGBE9995
    # Unpacks as Image::_get_color_at_ofs does
    return [] # Sources do not give the exact unpacking logic; standard texture decoding applies [G]

def sample_3d_texture(data, transform, idx):
    # Samples 3D texture at transformed coordinates
    return 1.0 # Standard trilinear interpolation [G]

def apply_shape_falloff(shape, transform, idx):
    # Computes shape factor for box, ellipsoid, cone, cylinder, world
    # Handles height falloff, edge fade, negative density
    return 1.0 # Standard shape intersection [G]

def srgb_to_linear(c):
    return pow(c, 2.2)

def heney_greenstein(g):
    return (1 - g**2) / (4 * math.pi * (1 + g**2 - 2 * g * 0.5)**1.5)

def compute_shadow(light, w, h, d):
    # PSSM for directional, atlas for omni/spot
    return 1.0 # Standard shadow map lookup [G]

def apply_gaussian_7tap(arr, w, h, d):
    # 7-tap Gaussian on X then Y
    return arr # Standard convolution [G]
```

**Parameters:**
*   `volumetric_fog_detail_spread`: Clamped to 0.5-6.0 [S2, unofficial].
*   `density_texture`: A `FogMaterial` property that shapes density. It can be a `NoiseTexture3D`, an `ImageTexture3D` (inline or saved as `.tres`), or an imported 3D texture [S1, unofficial].
*   `GlobalDensity`: Controls the density of the fog volume [S3].
*   `DensityNoiseOffset`: Offsets the noise value for the density [S3].
*   `DensityNoiseScale`: Scales the noise value for the density [S3].
*   `DensityNoiseFrequency XYZ`: Controls the spatial frequency of the noise for the density [S3].
*   `DensityNoiseTimeFrequency`: Controls the time frequency of the noise for the density [S3].
*   `Size XYZ`: Sets the size limits of the fog volume [S3].
*   `VolumeType`: 0 - Ellipsoid, 1 - Cube [S3].
*   `UseGlobalFogColor`: If true, the entity's Color property is ignored [S3].
*   `NearCutOff`: Stops rendering the volume depending on camera distance (m) [S3].
*   `RampStart`, `RampEnd`, `RampInfluence`: Control fog density ramp [S3].
*   `SoftEdges`: Softens edges of the fog volume [S3].
*   `FallOffDirLati`, `FallOffDirLong`, `FallOffScale`, `FallOffShift`: Control density fall-off direction and scale [S3].
*   `WindInfluence`: Controls influence of global wind [S3].
*   `AffectsThisAreaOnly`: Setting to false ensures effect occurs in multiple VisAreas [S3].
*   `IgnoreVisAreas`: Controls whether FogVolume responds to VisAreas [S3].
*   Project settings: `volume_size` 64, `volume_depth` 64, `use_filter` on [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Float Texel Upload:** Float texels upload raw as half-float because Godot gives a float format no sRGB view and WebGL2 always filters a half-float [S1, unofficial]. An atlas crop of a half-float sheet stays half-float; a canvas read converts it to bytes [S1, unofficial].
*   **Compressed/Integer Formats:** An Image in a block-compressed format draws nothing. An Image in an integer format draws nothing because a float sampler cannot read it [S1, unofficial].
*   **NoiseTexture3D Build:** A `NoiseTexture3D` shows even density until its build lands [S1, unofficial].
*   **Stack Limit:** Past 2048 stacked density slices, further textures leave the density even [S1, unofficial].
*   **sRGB Decoding:** A 3D colour slot still decodes every texture as sRGB. Godot reads a format without an sRGB view raw, so a Lum8 or grey-noise albedo draws too dark [S1, unofficial].
*   **ShaderMaterial:** A fog `ShaderMaterial` runs no fog shader. This requires a shading-language runtime [S1, unofficial].

## Subtopics

### [Density and Phase Function Evaluation](5931-density-and-phase-function-evaluation.md)
Evaluates fog density and material properties for every cell in a froxel-based volumetric grid. It initializes the medium's optical properties before the light injection pass. It differs from sibling methods by focusing solely on material property assignment rather than optimization or entity management [G].

### [Fog Volume Injection Optimization](15036-fog-volume-injection-optimization.md)
Reduces the computational cost of injecting scene fog volumes into a froxel grid by ensuring each volume is processed only by the froxels it geometrically covers. It differs from the brute-force approach by using precomputed CPU-side bounds to cull irrelevant volume-froxel pairs, and differs from Godot’s per-volume dispatch by using a single GPU kernel with a culled list of ranges, avoiding the overhead of many small kernel launches.

### [Fog Volume Entity](16231-fog-volume-entity.md)
Defines local volumetric fog density, color, and noise-based structure within a 3D level. It solves the problem of creating non-uniform, patchy fog effects that global fog settings cannot produce. It differs from [Fog Volume Grid Rendering](4350-fog-volume-grid-rendering.md) by providing a high-level entity interface for shaping fog via noise parameters rather than directly manipulating froxel data.

## Operating characteristics
*   **Time Complexity:** Depends on the number of visible volumes and froxels they cover. Optimization techniques like culling irrelevant volume-froxel pairs reduce this cost [S1, unofficial].
*   **Memory Complexity:** Proportional to the froxel grid size (default 64x64x64) and the number of stacked density textures [S1, S2, unofficial].
*   **Measured Performance:** Golden test 'fog-volume' (3x3x3 box at 0, 1, -5): Mean error against Godot 4.6.3 drops from 3.476/255 (no volume) to 0.205/255 [S1, unofficial]. Value check mean error over pixels the volume changes in Godot: box 13.05→0.40, ellipsoid 10.66→0.22, cone 8.90→0.40, cylinder 15.67→0.41, world shape 14.07→0.25, negative density 3.65→0.26, height falloff 2 9.58→0.24, edge fade 0 14.21→0.40, edge fade 4 2.55→0.08, no material 13.21→0.35, albedo/emission 32.91→1.13, density 8 23.92→0.45, rotated/scaled 13.73→0.30, spot/sun lights 24.70→0.60 [S1, unofficial].
*   **Scaling:** Temporal reprojection uses 16 Halton jitters blended at 0.9. With a still camera it converges to the mean of the 16 offsets [S2, unofficial].
*   **Strengths:** Supports various volume shapes (box, ellipsoid, cone, cylinder, world), height falloff, edge fade, negative density, and noise-based density variation [S1, unofficial][S3].
*   **Limitations:** Requires Forward+ renderer [S2, unofficial]. Limited by WebGL2 sampler array indexing constraints (requires stacking) [S1, unofficial]. Potential precision issues with float/half-float textures [S1, unofficial].
*   **When to use:** When local, non-uniform fog effects are needed in a real-time 3D scene using a froxel-based volumetric rendering pipeline [S1, unofficial][S3].
*   **When not to use:** When global fog is sufficient, or when using a renderer that does not support Forward+ or froxel-based rendering [S2, unofficial].

## Background
Fog Volume Grid Rendering is a technique used in Godot 4.6.3 to render volumetric fog by integrating `FogVolume` and `FogMaterial` nodes into a froxel-based grid [S1, unofficial]. It was developed to address the lack of local fog support in earlier versions, matching the behavior of Godot's internal volumetric fog system [S1, unofficial]. The method is part of the broader froxel-based volumetric rendering pipeline, which aims to provide real-time approximations of light transport in participating media [S2, unofficial]. The technique is also referenced in documentation for other engines like CRYENGINE, which uses similar concepts for volumetric fog control [S3].

## Sources
[S1] feat(renderer): draw FogVolume and FogMaterial into the volumetric fog, https://github.com/Vortiago/textscene-inspector/pull/732, fetched 2026-10-26 (unofficial)
[S2] Draw WorldEnvironment volumetric fog, https://github.com/Vortiago/textscene-inspector/issues/658, fetched 2026-10-27 (unofficial)
[S3] CRYENGINE | Documentation - Volumetric Fog, https://www.cryengine.com/docs/static/engines/cryengine-3/categories/1114113/pages/21268322, fetched 2026-10-29
