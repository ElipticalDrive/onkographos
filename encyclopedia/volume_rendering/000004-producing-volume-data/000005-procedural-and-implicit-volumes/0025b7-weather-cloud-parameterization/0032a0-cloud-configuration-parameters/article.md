# Cloud Configuration Parameters

Also called: CloudConfig

## Overview
Cloud Configuration Parameters define the physical, visual, and rendering constraints for volumetric cloud systems [S1, S2, unofficial][S3]. Unlike [Procedural Volume Cloud Modeling](2256-procedural-volume-cloud-modeling.md), this method specifies the state required to instantiate a cloud layer, including its type, geometry, and optical properties [S1, S2, unofficial], and differs from [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md) by decoupling parameter definition from the integration loop [S1, S2, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**: Configuration objects containing cloud type identifiers, resolution targets, noise strength multipliers, and geometric bounds [S1, S2, unofficial].
*   **Outputs**: Validated structures (`CloudConfig` or `VolumeParameters`) ready for GPU uniform upload or volume mask texture generation [S1, S2, unofficial].

### Data Structures
Two primary structures are cited in the literature [S1, S2, unofficial].

**1. Rust/Wgpu Style (`CloudConfig`)**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```rust
pub struct CloudConfig {
    pub cloud_type: f32,                  // 0.0: Stratus, 0.5: Stratocumulus, 1.0: Cumulus
    pub coverage_multiplier: f32,         // Shifts weather map threshold
    pub wind_direction: [f32; 3],         // Horizontal wind vector
    pub wind_speed: f32,                  // Advection speed
    pub cloud_color: [f32; 3],            // RGB base color
    pub inner_sphere_radius: f32,         // Inner bound of spherical mask
    pub outer_sphere_radius: f32,         // Outer bound of spherical mask
    pub sphere_y_offset: f32,             // Vertical offset of sphere center
    pub max_render_distance: f32,         // Ray march termination distance
    pub cloud_top_offset: f32,            // Vertical extension above base
    pub weather_texture_scale: f32,       // Scale for procedural noise
    pub base_noise_scale: f32,            // Low-frequency noise scale
    pub high_frequency_noise_scale: f32,  // High-frequency detail scale
    pub high_frequency_noise_uv_scale: f32, // UV distortion scale
    pub high_frequency_noise_h_scale: f32,  // Vertical detail scale
    pub quality: CloudQuality,            // Enum: Low, Medium, High
}
```

**2. Python/Dataclass Style (`VolumeParameters`)**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
@dataclass(frozen=True)
class VolumeParameters:
    cloud_type_id: int = 9
    resolution: int = 128
    seed: int = 42
    shape_strength: float = 1.0
    detail_strength: float = 0.55
    disturbance_strength: float = 0.65
    cartoon_style: bool = False
    allow_boundary_overlap: Optional[bool] = None
```

### Validation Steps
Before generating volume masks or compiling shaders, the configuration must pass strict validation checks [S2, unofficial]:
1.  **Cloud Type Existence**: Verify `cloud_type_id` exists in the `CLOUD_TYPE_BY_ID` catalog.
2.  **Resolution Constraint**: `resolution` must be exactly 64, 128, or 256.
3.  **Strength Bounds**: `shape_strength`, `detail_strength`, and `disturbance_strength` must be within $[0.0, 2.0]$.
4.  **Boundary Overlap**: If `allow_boundary_overlap` is `None`, apply the default value defined by the specific cloud type; otherwise, use the user-provided boolean.

### Parameters
*   `cloud_type` ($0.0$=Stratus, $0.5$=Stratocumulus, $1.0$=Cumulus) drives vertical density profiles and noise erosion rates [S1, unofficial].
*   `coverage_multiplier` shifts the weather map's coverage threshold [S1, unofficial].
*   `max_render_distance` (or `Ray Depth`) controls the maximum step count or distance [S1, unofficial]. Typical values depend on cloud density: $10$ for *cumulus mediocris* (moderate density) [S4, unofficial], $25$ for main clouds in cruising altitude scenes [S4, unofficial], $100+$ for *cumulus congestus* (high density) [S4, unofficial], and $4$ for backlit scenes with highly front-scattering volumes where multiple scattering is negligible [S4, unofficial].

### Edge Cases and Pitfalls
*   Resolution must be strictly $64$, $128$, or $256$ to prevent out-of-bounds memory access during mask generation [S2, unofficial].
*   Strength parameters must stay within $[0.0, 2.0]$ to avoid degenerate geometry or invalid noise synthesis [S2, unofficial].
*   The volume box height is determined by a fixed multiplier of $4.0$ relative to the weather height layer, which may not adapt to all terrain types [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def validate_cloud_config(params: VolumeParameters, cloud_catalog: dict) -> bool:
    """
    Validates CloudConfig parameters against physical and engine constraints.
    Returns True if valid, raises ValueError otherwise.
    """
    # 1. Check Cloud Type Existence
    if params.cloud_type_id not in cloud_catalog:
        raise ValueError(f"Cloud type ID {params.cloud_type_id} not found in catalog.")

    # 2. Check Resolution Constraint
    if params.resolution not in [64, 128, 256]:
        raise ValueError(f"Resolution must be 64, 128, or 256, got {params.resolution}.")

    # 3. Check Strength Bounds
    strength_params = [
        params.shape_strength,
        params.detail_strength,
        params.disturbance_strength
    ]
    for val in strength_params:
        if not (0.0 <= val <= 2.0):
            raise ValueError(f"Strength parameters must be in [0.0, 2.0], got {val}.")

    # 4. Handle Boundary Overlap Default
    if params.allow_boundary_overlap is None:
        # [G] Sources do not specify the default fallback value for allow_boundary_overlap.
        params.allow_boundary_overlap = False 

    return True
```

## Subtopics

### Volume Parameters Validation
A strict subset of the configuration process focused solely on error checking [S2, unofficial]. It ensures that procedural noise strengths and resolution choices do not lead to degenerate geometry or out-of-bounds memory access during mask generation [S2, unofficial].

### User-Controlled Cloud Parameters
Focuses on the physical simulation inputs rather than the rendering engine [S3]. It allows users to alter the temperature profile graphically, select the condensation level, and choose the atmospheric mixing ratio [S3]. These parameters determine the cloud top (governed by temperature inversion) and the nature of the clouds obtained from parcels [S3].

### Ray Depth Configuration for Cloud Density
A specialized tuning aspect of the configuration that adjusts the `max_render_distance` or step count based on the optical thickness of the cloud [S1, S4, unofficial]. It is chosen to balance performance and visual fidelity: lower depths (4–10) for thin or backlit clouds, and higher depths (25–100+) for dense, multi-scattering cumulus clouds [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: Validation is $O(1)$ relative to resolution, as it checks fixed constraints [S2, unofficial]. The cost lies in the subsequent mask generation and ray marching, which scale with resolution and ray depth [S1, S4, unofficial].
*   **Memory Complexity**: The `CloudConfig` structure is small (fixed size) [S1, unofficial]. The memory impact comes from the generated volume mask, which scales with $resolution^3$ (or $resolution^2$ for 2D textures) [S2, unofficial].
*   **Performance**: Using `quality: Low/Medium/High` modulates rendering fidelity [S1, unofficial]. Temporal reprojection (`RenderSettings.temporal`) can reduce per-frame cost by reusing previous frame information [S1, unofficial].
*   **Strengths**: Decouples artistic control from physical simulation [S1, unofficial][S3]. Provides explicit bounds for stability [S2, unofficial].
*   **Limitations**: Fixed resolution constraints (64/128/256) may limit high-fidelity close-ups [S2, unofficial].

## Background
The concept of cloud configuration parameters evolved from the need to standardize volumetric cloud rendering in real-time engines [S1, S2, unofficial]. Physically based user controls derive from research into convective cloud simulation, where temperature and mixing ratio are key determinants of cloud morphology [S3]. Ray depth tuning guidelines originate from practical rendering workflows for varying cloud densities and lighting setups [S4, unofficial].

## Sources
[S1] [volumetric-clouds-v2][RenderEngine] 1:1 复刻 NadirRoGue/RenderEngine 体积云, https://github.com/ruochenhua/AetherEngine/issues/139, fetched 2026-10-28 (unofficial)
[S2] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
[S3] Real-time Landscape-size Convective Clouds Simulation and Rendering, https://doi.org/10.2312/vriphys.20171078, fetched 2026-10-26
[S4] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
