# Froxel Volumetric Fog with Precomputed Lighting

Also called: Froxel Fog, Froxel Volumetric Fog, Froxel-Frustum Volumetric Fog

## Overview
A per-view volumetric fog rendering technique that stores optical depth and scattered light in a frustum-aligned 3D grid of voxels (froxels) to simulate light scattering in participating media [S1, S2, S3, unofficial]. It solves the problem of rendering fog that reacts to sky, local lights, and transparent materials without using a full-screen blur pass [S5, unofficial]. Unlike its sibling [Froxel Volumetric Fog with Path-Traced Shadows](2314-froxel-volumetric-fog-with-path-traced-shadows.md), which uses path tracing for shadows, this method typically uses shadow maps or atlas-based shadowing for lighting, offering a performance trade-off between shadow accuracy and speed [S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera view frustum parameters (near/far planes), scene depth buffer, light sources (directional, point, spot), shadow maps/atlas, and fog parameters (base density, height falloff, anisotropy) [S3, S5, unofficial].
*   **Outputs:** A final composited image with volumetric fog, and an updated opaque texture for refractive materials [S3, S5, unofficial].

**Data Structures:**
1.  **Material Volume (Injection):** A 3D texture storing per-voxel scattering radiance and extinction [S5, unofficial]. Format: `RGBA16F` (R16G16B16A16_SFloat) [S2, S4, unofficial]. Layout: `RGB` channels store in-scattered radiance; `Alpha` channel stores extinction coefficient [S5, unofficial]. Dimensions vary by quality preset: Low $80 \times 45 \times 64$, Medium $160 \times 90 \times 64$, High $160 \times 90 \times 128$, Ultra $240 \times 135 \times 128$ [S5, unofficial].
2.  **Integrated Volume:** A 3D texture storing accumulated radiance and transmittance [S5, unofficial]. Layout: `RGB` stores accumulated in-scattered radiance; `Alpha` stores remaining transmittance [S3, unofficial].
3.  **History Storage:** Two ping-ponged 3D render textures for temporal reprojection, separate for Game View and Scene View [S5, unofficial].
4.  **Frame Constants:** A constant block (`volumetric_fog_control`) appended to frame data structures at offset 528 in `CyFrameData`, with a total block size of 544 bytes when combined with `decalControl` at offset 512 [S1, unofficial].
5.  **Depth Slicing:** Exponential depth distribution to provide higher resolution near the camera:
    $$depth = nearDistance \times \exp\left(\frac{slice}{sliceCount} \times \log\left(\frac{farDistance}{nearDistance}\right)\right)$$ [S5, unofficial].

**Parameters:**
*   `base_density`: Base fog density [S2, unofficial].
*   `height_falloff`: Height threshold where density begins exponential decay [S2, unofficial].
*   `anisotropy` ($g$): Henyey-Greenstein phase function parameter controlling forward/backward scattering; default 0.3, validated to $|g| < 1$ [S3, unofficial].
*   `max_distance`: Maximum sampling distance for the froxel volume; beyond this, the renderer switches to analytic fog [S3, unofficial].
*   `temporal_blend`: Blend factor for temporal reprojection; higher values reduce flicker but increase ghosting [S6].

**Algorithm Steps:**
1.  **Noise Bake:** Generate or load a prebaked 128×128×128 tileable 3D noise texture to drive animated density variations [S5, unofficial].
2.  **Inject Density:** Compute the base density for each froxel [S5, unofficial].
    *   Reconstruct jittered world position for each froxel [S5, unofficial].
    *   Calculate height falloff:
        $$h = worldPos.y - groundHeight$$
        $$density = baseDensity \times \exp\left(-\frac{\max(h, 0.0)}{\max(heightFalloff, 0.01)}\right)$$ [S5, unofficial].
    *   Apply animated noise:
        $$uvw = \frac{worldPos}{noiseScale} - wind \times \frac{time}{noiseScale}$$
        $$n = \text{noiseTexture}.\text{SampleLevel}(\text{sampler}, \text{frac}(uvw), 0)$$ [S5, unofficial].
    *   Write to the material volume: `materialVolume.rgb = scattering` (initially 0 or ambient), `materialVolume.a = extinction` [S5, unofficial].
3.  **Scatter Lighting:** Compute in-scattered light for each froxel [S5, unofficial].
    *   Sum contributions from: main directional light, main light shadows, point/spot lights, additional light shadows, sky ambient, and atmospheric sun tint [S5, unofficial].
    *   Use Henyey-Greenstein phase function with anisotropy $g$ [S3, unofficial].
    *   Clamp light contributions to prevent temporal instability spikes from nearby point/spot lights [S5, unofficial].
    *   Set froxel normal to `vec3(0.0)` to prevent `normal_bias` displacement [S3, unofficial].
    *   Write to scattering volume: `materialVolume.rgb = scattering`, `materialVolume.a = extinction` [S5, unofficial].
4.  **Temporal Reprojection:** Stabilize the scattering volume [S5, unofficial].
    *   Jitter each froxel sample using spatio-temporal blue noise or Interleaved Gradient Noise [S5, unofficial].
    *   Reproject current froxel center into the previous frame using the previous view-projection matrix [S5, unofficial].
    *   If the point lands inside the old volume, trilinearly sample history and blend:
        $$blended = \text{lerp}(history.rgb, current.rgb, temporalBlend)$$ [S5, unofficial].
5.  **Spatial Filtering:** Apply a 3×3×3 Gaussian-style filter to the scattering volume [S5, unofficial].
    *   Filter only RGB (scattering); pass extinction (Alpha) unchanged to preserve depth/absorption profiles [S5, unofficial].
    *   Store history *before* filtering to prevent blur stacking [S5, unofficial].
6.  **Integrate:** March through Z for every screen-space XY cell to accumulate radiance [S5, unofficial].
    *   For each slice:
        $$opticalDepth = extinction \times sliceThickness$$
        $$sliceTransmittance = \exp(-opticalDepth)$$
        $$sliceScatter = scatter \times \frac{1 - sliceTransmittance}{extinction}$$ [S5, unofficial].
    *   Accumulate `sliceScatter` into RGB and `sliceTransmittance` into Alpha of the integrated volume [S3, unofficial].
7.  **Composite:** Render the final fog over the scene [S5, unofficial].
    *   Sample camera depth, convert to froxel Z [S5, unofficial].
    *   Read integrated volume [S5, unofficial].
    *   Compute final color:
        $$finalColor = sceneColor \times transmittance + accumulatedScatter$$ [S5, unofficial].
    *   Near pixels pass through unchanged [S5, unofficial].
8.  **Far Distance Handling:**
    *   Pixels beyond the froxel far distance use analytical extension [S5, unofficial].
    *   Terrain pixels estimate extinction rate from integrated transmittance [S5, unofficial].
    *   Sky pixels integrate exponential height fog toward the horizon [S5, unofficial].
9.  **Update Opaque Texture:** Copy the fogged color back into `_CameraOpaqueTexture` so refractive shaders (glass, windshields) sample the fogged world [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Shadow map inside-solid lighting:** Shadow passes cull front faces, so shadow maps light solid interiors. Froxels inside occluders were incorrectly counted as shadowed. Fix: count only froxels in open air using geometry predicates [S1, unofficial].
*   **Seam at max_distance:** A visible ring can appear at the boundary between volume and analytic fog. Tested by looking for a ring at 200 m on flat ground [S3, unofficial].
*   **Banding at max_distance:** Banding along the ground near 200 m (triggered at 128 slices) and blocky shafts (triggered at 8 px froxels) observed at noon/valley presets [S3, unofficial].
*   **Sub-pixel geometry:** Distant leaves or wires can depth-reject all bilateral taps, causing weights to underflow to 0 and collapse the pixel to black. Mitigation: epsilon-weighted center tap falls those pixels back to their own depth's fog [S4, unofficial].
*   **High anisotropy noise:** Causes banding near forward directions. Shader adds low-frequency anisotropy noise but keeps the amount small to prevent bright lights from banding [S5, unofficial].
*   **Camera cuts:** Temporal reprojection causes smearing across camera cuts. A `reset_history()` function clears the history buffer [S2, unofficial].
*   **Medium-transition:** Air/water lighting models must never blend. Submerging/surfacing clears fog history like a teleport to prevent incorrect blending [S4, unofficial].

**Pseudocode (Density Injection and Integration/Compositing):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_3d_texture(tex, uvw):
    # Standard trilinear interpolation of a 3D texture at uvw
    return tex[uvw]

def inject_density(material_volume, world_pos, ground_height, base_density, height_falloff, noise_tex, wind, time, noise_scale, ambient_light):
    h = world_pos.y - ground_height
    density = base_density * math.exp(-max(h, 0.0) / max(height_falloff, 0.01))
    uvw = (world_pos / noise_scale) - (wind * (time / noise_scale))
    n = sample_3d_texture(noise_tex, uvw - math.floor(uvw))
    scattering = ambient_light * density * (1.0 + n * 0.3)
    extinction = density
    material_volume.write(world_pos, scattering, extinction)

def integrate_and_composite(integrated_volume, scene_color, froxel_z, slice_thickness):
    accumulated_scatter = [0.0, 0.0, 0.0]
    transmittance = 1.0
    for z in froxel_z:
        scatter, extinction = integrated_volume.read(z)
        optical_depth = extinction * slice_thickness
        slice_transmittance = math.exp(-optical_depth)
        if extinction > 1e-6:
            slice_scatter = [s * (1.0 - slice_transmittance) / extinction for s in scatter]
        else:
            slice_scatter = [0.0, 0.0, 0.0]
        accumulated_scatter = [a + s * transmittance for a, s in zip(accumulated_scatter, slice_scatter)]
        transmittance *= slice_transmittance
    final_color = [c * t + a for c, t, a in zip(scene_color, [transmittance]*3, accumulated_scatter)]
    return final_color
```

## Subtopics

### [Froxel Fog with Temporal Reprojection and Revealed Froxel Blur](13212-froxel-fog-with-temporal-reprojection-and-revealed-froxel-bl.md)
Improves visual quality by reducing noise in shadow factors when froxels are "revealed" (temporal reprojection fails). It combines increased sampling for revealed froxels with a targeted blur pass that only processes those specific cells, avoiding the cost of blurring converged history. It builds on [Froxel Volumetric Fog with Precomputed Lighting](2647-froxel-volumetric-fog-with-precomputed-lighting.md).

### [Volumetric Particle Injection](13347-volumetric-particle-injection.md)
Injects discrete volumetric particles (smoke, steam) as density into the froxel grid, allowing them to be lit by the same scattering pass as global fog. It solves visible seams and lighting inconsistencies from decoupled particle rendering by unifying particle density with the global fog volume, ensuring consistent light scattering and shadowing.

## Operating characteristics
*   **Time Complexity:** Depends on image resolution and number of light sources, as in-scattering is calculated per light [S5, unofficial]. The froxel approach reduces this by precomputing lighting in a grid [S5, unofficial].
*   **Memory Complexity:** Proportional to the froxel grid dimensions. For a 2560×1440 view with a 16×16×64 slice volume, memory usage is approximately 7.03 MiB [S3, unofficial].
*   **Measured Performance:** On an NVIDIA GeForce RTX 4090 at 2560×1440, the main view `FOG_SCATTERING` + `FOG_INTEGRATION` takes ~0.043 ms (forward) and ~0.045 ms (deferred) [S3, unofficial]. This is ~10× faster than the 0.5 ms target for 160×90×64 with a four-cascade sun [S3, unofficial].
*   **Strengths:** Reacts to local lights, sky, and transparent materials; avoids full-screen blur artifacts; efficient temporal reprojection [S5, unofficial].
*   **Limitations:** Limited to single scattering in basic implementations (multiple scattering requires octave approximation) [S5, unofficial]; potential banding at max_distance boundaries [S3, unofficial]; shadow map inside-solid lighting errors if not handled [S1, unofficial].
*   **When to Use:** Real-time applications requiring atmospheric fog with dynamic lighting and shadows [S5, unofficial].

## Background
The term "froxel" (frustum voxel) is attributed to Alex Evans and Sony ATG, described in the 'Learning from Failure' SIGGRAPH 2015 talk and noted in Real-Time Rendering blog and Call of Duty: Advanced Warfare post-processing [S5, unofficial]. The Henyey-Greenstein phase function source is L. G. Henyey and J. L. Greenstein, The Astrophysical Journal, 1941 [S5, unofficial]. This specific implementation was introduced by fesoliveira014 in Pull Request #186 for the c3d.c3l project on September 30, 2026 [S3, unofficial]. Another implementation was added to the Cyberdyne Game Engine in Pull Request #39 on September 28, 2026 [S1, unofficial]. The technique is used in commercial games like Assassin's Creed IV (using Wronski's method) [S9, unofficial] and various engine examples (C3D, Cyberdyne) [S1, S3, unofficial].

## Sources
[S1] Add volumetric fog: froxel medium, shadowed march and frame stage, https://github.com/CyberdyneCorp/CyberdyneEngine/pull/39, fetched 2026-10-26 (unofficial)
[S2] feat(fog): port FroxelGrid and VolumetricFogEffect to kansei-core (K1), https://github.com/Siroko/kansei/pull/3, fetched 2026-10-26 (unofficial)
[S3] feat(render): froxel volumetric fog, https://github.com/fesoliveira014/c3d.c3l/pull/186, fetched 2026-10-26 (unofficial)
[S4] Add froxel-frustum volumetric fog, https://github.com/Lumitos0-0/LumisCaustica/pull/32, fetched 2026-10-26 (unofficial)
[S5] Building a froxel volumetric fog renderer in Unity URP, https://www.euclideandreams.com/writing/building-a-froxel-volumetric-fog-renderer-in-unity-urp, fetched 2026-10-27 (unofficial)
[S6] CRYENGINE | Documentation - Volumetric Fog, https://www.cryengine.com/docs/static/engines/cryengine-5/categories/23756816/pages/26215326, fetched 2026-10-29
[S7] CRYENGINE | Documentation - Volumetric Fog, https://www.cryengine.com/docs/static/engines/cryengine-3/categories/1114113/pages/21268322, fetched 2026-10-29
[S8] Real‑Time Volumetric Fog in Unity Using 3D Textures and Compute Shaders August 24, 2026, http://unityqueen.com/2026/08/24/real-time-volumetric-fog-in-unity-using-3d-textures-and-compute-shaders/, fetched 2026-10-29 (unofficial)
[S9] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
