# Cloud Configuration Parameters

Also called: CloudConfig

## Overview
Cloud Configuration Parameters define the physical, visual, and procedural settings required to generate and render volumetric clouds [S1, unofficial][S2, unofficial][S3][S4, unofficial]. The method specifies two primary configuration domains: a runtime rendering structure for engine control and a procedural generation structure for noise-based volume creation [S1, unofficial][S2, unofficial]. It sets itself apart from [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md) and [Procedural Volume Cloud Modeling](2256-procedural-volume-cloud-modeling.md) by centralizing parameter validation and atmospheric state definition before volume generation begins [S2, unofficial][S3]. It also includes physics-based controls and ray marching depth settings tailored to cloud optical density [S3][S4, unofficial].

## How it works
### Inputs and Outputs
Inputs consist of user-defined parameters for cloud type, environmental lighting, noise scales, resolution, and atmospheric state [S1, unofficial][S2, unofficial][S3]. Outputs are validated configuration objects passed to the volume renderer or noise generator [S1, unofficial][S2, unofficial].

### Data Structures
The runtime configuration uses a `CloudConfig` structure to control visual appearance and motion [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List, Optional

@dataclass(frozen=True)
class CloudConfig:
    cloud_type: float = 0.0                    # 0.0: Stratus, 0.5: Stratocumulus, 1.0: Cumulus [S1, unofficial]
    coverage_multiplier: float                 # Modulates spatial density threshold [S1, unofficial]
    wind_direction: List[float]                # Horizontal advection vector [S1, unofficial]
    wind_speed: float                          # Advection velocity magnitude [S1, unofficial]
    cloud_color: List[float]                   # RGB color of the cloud body [S1, unofficial]
    inner_sphere_radius: float                 # Inner boundary of the cloud sphere [S1, unofficial]
    outer_sphere_radius: float                 # Outer boundary of the cloud sphere [S1, unofficial]
    sphere_y_offset: float                     # Vertical offset of the cloud sphere center [S1, unofficial]
    max_render_distance: float                 # Maximum ray length for rendering [S1, unofficial]
    cloud_top_offset: float                    # Vertical offset for cloud top [S1, unofficial]
    weather_texture_scale: float               # Scale for weather map textures [S1, unofficial]
    base_noise_scale: float                    # Scale for base noise layer [S1, unofficial]
    high_frequency_noise_scale: float          # Scale for high-frequency detail noise [S1, unofficial]
    high_frequency_noise_uv_scale: float       # UV scale for high-frequency noise [S1, unofficial]
    high_frequency_noise_h_scale: float        # Height scale for high-frequency noise [S1, unofficial]
    quality: str                               # Enum: Low, Medium, High [S1, unofficial]
```
The procedural generation configuration uses a `VolumeParameters` structure to define geometric properties and validation constraints [S2, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
@dataclass(frozen=True)
class VolumeParameters:
    cloud_type_id: int = 9                     # Integer ID for cloud type [S2, unofficial]
    resolution: int = 128                      # Volume mask resolution: 64, 128, or 256 [S2, unofficial]
    seed: int = 42                             # Random seed for noise generation [S2, unofficial]
    shape_strength: float = 1.0                # Controls overall shape [S2, unofficial]
    detail_strength: float = 0.55              # Controls fine detail [S2, unofficial]
    disturbance_strength: float = 0.65         # Controls turbulence/disturbance [S2, unofficial]
    cartoon_style: bool = False                # Enables stylized rendering [S2, unofficial]
    allow_boundary_overlap: Optional[bool] = None # Uses cloud type default if None [S2, unofficial]
```

### Validation Steps
Before generation or rendering, parameters must be validated to ensure stability [S2, unofficial]:
1. Verify `cloud_type_id` exists in the `CLOUD_TYPE_BY_ID` catalog [S2, unofficial].
2. Verify `resolution` is exactly 64, 128, or 256 [S2, unofficial].
3. Verify `shape_strength`, `detail_strength`, and `disturbance_strength` are within $[0.0, 2.0]$ to avoid degenerate geometry [S2, unofficial].
4. If `allow_boundary_overlap` is `None`, use the default value from the cloud type definition; otherwise, use the user-provided value [S2, unofficial].
5. For region rectangle parameter maps, ensure the "no-cloud" area is all 0, the B/A ratio (width/height) in the valid area is $> 0$, $U_{start} + width \le 1.0001$, and $V_{start} + height \le 1.0001$ [S2, unofficial].

### Formulas
Not given in the sources.

### Parameters
Typical values are provided in the data structures above [S1, unofficial][S2, unofficial]. The parent structure defines defaults: `baseHeight` = 1500.0 m, `thickness` = 2500.0 m, `sunAzimuth` = 0.9 rad, `sunElevation` = 0.4 rad, `sunIntensity` = 10.0, `ambient` = 1.0, `extinction` = 0.012 m⁻¹, `anisotropy` = 0.6, `erosion` = 0.45 [S1, unofficial].

### Edge Cases and Pitfalls
Resolution must be exactly 64, 128, or 256 for volume masks [S2, unofficial]. Strength parameters must remain within $[0.0, 2.0]$ to avoid degenerate geometry [S2, unofficial]. Texture bounds must not exceed 1.0001 to prevent out-of-bounds sampling [S2, unofficial].

## Subtopics

### Volume Parameters Validation
A strict validation layer for procedural cloud generation that ensures resolution constraints (64/128/256) and strength parameters ($[0.0, 2.0]$) are met before noise generation begins, preventing degenerate geometry and memory errors [S2, unofficial]. It also validates region rectangle parameter maps to ensure valid UV/V coordinates and positive aspect ratios [S2, unofficial].

### User-Controlled Cloud Parameters
Physics-based parameters that allow users to interactively define the atmospheric state [S3]. The condensation level altitude and cloud nature depend on the initial mixing ratio and temperature profile [S3]. The cloud top is governed by the temperature inversion altitude, where temperature begins to increase and stops parcel ascent [S3]. Users can graphically alter the temperature profile, select the condensation level, and choose the atmospheric mixing ratio [S3].

### Ray Depth Configuration for Cloud Density
A rendering optimization strategy where the ray marching depth is tuned to the optical thickness of the cloud [S4, unofficial]. Ray Depth 10 is used for *cumulus mediocris* clouds, which are less dense [S4, unofficial]. Ray Depth 25 is used for main clouds in cruising altitude scenes [S4, unofficial]. Ray Depth 100+ is recommended for *cumulus congestus* due to higher density [S4, unofficial]. Ray Depth 4 is used for multiple scattering in backlit scenes with highly front-scattering volumes [S4, unofficial].

## Operating characteristics
Time and memory complexity are Not given in the sources [G]. Performance trade-offs for quality settings are Not given in the sources [G]. Strengths include a unified interface for artistic and physical cloud control and robust validation preventing common rendering artifacts [S1, unofficial][S2, unofficial][S3][S4, unofficial]. Limitations include fixed resolution constraints (64/128/256) that may limit high-fidelity detail, and the requirement for manual ray depth tuning across different cloud types [S2, unofficial][S4, unofficial].

## Background
The `CloudConfig` structure is used in the Aether Engine's RenderEngine subsystem, which ported cloud rendering from clayjohn's `realtime_clouds` solution [S1, unofficial]. Physics-based parameterization, such as controlling condensation levels and temperature profiles, stems from research in real-time landscape-size convective cloud simulation [S3]. Ray depth tuning for different cloud densities is a practical technique documented in Houdini and Arnold workflows for creating realistic cloudscapes [S4, unofficial].

## Sources
[S1] [volumetric-clouds-v2][RenderEngine] 1:1 复刻 NadirRoGue/RenderEngine 体积云, https://github.com/ruochenhua/AetherEngine/issues/139, fetched 2026-10-28 (unofficial)
[S2] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
[S3] Real-time Landscape-size Convective Clouds Simulation and Rendering, https://doi.org/10.2312/vriphys.20171078, fetched 2026-10-26
[S4] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
