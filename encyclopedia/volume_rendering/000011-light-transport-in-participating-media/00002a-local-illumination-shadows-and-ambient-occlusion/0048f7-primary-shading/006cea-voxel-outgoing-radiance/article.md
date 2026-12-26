# Voxel Outgoing Radiance
## Overview
Voxel Outgoing Radiance evaluates the diffuse outgoing radiance of a voxel `v` as seen from the side of a face normal `n`, using cached irradiance and material properties [S1, unofficial]. It solves the problem of shading voxel-based participating media by combining pre-computed irradiance with material albedo and emission [S1, unofficial]. It builds on [Primary Shading](12386-primary-shading.md) and differs from [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md) by using a cached irradiance texture lookup instead of real-time ray integration, and from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by explicitly evaluating face-dependent radiance [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A voxel index `v`, a face normal `n` (one of six axis-aligned directions), and a material `m` [S1, unofficial].
*   **Output:** The outgoing radiance `L_out` for the specified direction [S1, unofficial].

**Data Structures:**
*   **Material `m`:** Contains fields `emission` and `albedo` [S1, unofficial].
*   **Irradiance Texture `u_gi`:** A 3D texture or grid storing cached irradiance values [S1, unofficial].
*   **Atlas Coordinate Function `atlas_coord(v, face)`:** Maps the voxel index `v` and face index to a texture coordinate in `u_gi` [S1, unofficial].

**Steps:**
1. Fetch the material `m` for voxel `v` [S1, unofficial].
2. Determine the face index corresponding to the normal `n` [S1, unofficial].
3. Fetch the cached irradiance value `I` from `u_gi` using `atlas_coord(v, face_of(n))` [S1, unofficial].
4. Return `m.emission + m.albedo * I` [S1, unofficial].

**Formula:**
$$ L_{out} = m.emission + m.albedo \cdot I $$
Where:
*   $L_{out}$ is the outgoing radiance [S1, unofficial].
*   $m.emission$ is the self-emitted radiance [S1, unofficial].
*   $m.albedo$ is the diffuse reflectivity of the voxel [S1, unofficial].
*   $I$ is the cached irradiance fetched from the GI texture [S1, unofficial].

**Parameters:**
*   **Face Normal Mapping:** The method assumes a fixed set of six directions corresponding to the voxel faces [S1, unofficial].
*   **Irradiance Cache Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The `atlas_coord` function must handle voxels on the grid boundary, typically by clamping coordinates or returning zero irradiance [G].
*   **Precision:** Irradiance values should be stored in a floating-point format sufficient to prevent banding, though specific bit depths are not given [G].
*   **Emission Directionality:** Emission is added omnidirectionally, meaning it does not depend on the face normal `n` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_outgoing_radiance(v: tuple[int, int, int], n: tuple[float, float, float], m: dict, u_gi: 'IrradianceTexture') -> tuple[float, float, float]:
    # 1. Fetch material m (provided as argument)
    # 2. Determine face index from normal n (axis-aligned)
    face_index = 0
    if n[0] > 0.5: face_index = 0
    elif n[0] < -0.5: face_index = 1
    elif n[1] > 0.5: face_index = 2
    elif n[1] < -0.5: face_index = 3
    elif n[2] > 0.5: face_index = 4
    else: face_index = 5

    # 3. Fetch irradiance from u_gi using atlas_coord
    coord = atlas_coord(v, face_index)
    irradiance = u_gi.sample(coord)

    # 4. Return emission + albedo * irradiance
    return m["emission"] + m["albedo"] * irradiance

def atlas_coord(v: tuple[int, int, int], face_index: int) -> tuple[float, float, float]:
    # [G] Standard mapping: normalize voxel coordinates to [0, 1] range
    return (v[0] / GRID_SIZE, v[1] / GRID_SIZE, v[2] / GRID_SIZE)

class IrradianceTexture:
    def sample(self, coord: tuple[float, float, float]) -> tuple[float, float, float]:
        # [G] Standard 3D texture sampling implementation
        pass

GRID_SIZE = 256
```
## Subtopics

### [Irradiance Vector Grid](21996-irradiance-vector-grid.md)
The Irradiance Vector Grid (IVG) caches low-frequency indirect illumination in a 3D grid using directional interpolation for smooth, normal-aware lighting. It differs from scalar irradiance caching by avoiding Voronoi-like artifacts and geometric dependency. Choose it when rendering diffuse scenes requiring robust, low-frequency indirect lighting without high-frequency artifacts.

### HDR Emissive Material (Legacy)
A legacy emission calculation variant using a power function for intensity [S2]. The formula is $Emit \times (10 ^ {Power})$, where `Emit` is the base emission and `Power` is a slider-controlled exponent [S2]. The associated glow parameter is used to enhance Bloom and Bokeh effects [S2]. Choose it for legacy compatibility with older MagicaVoxel material setups [S2].

### [Volumetric Radiosity](23021-volumetric-radiosity.md)
Volumetric radiosity calculates global illumination by treating voxels as discrete elements in a radiosity calculation on element pairs, computed voxel-by-voxel. It generalizes global illumination by discretizing inter-reflections of light energy rather than wavelength. It differs from siblings like IVG by relying on the classical radiosity framework of discrete element pairs rather than vector-based approximations. Choose it when implementing traditional discrete element radiosity for participating media.

## Operating characteristics
## Background
The method is implemented in Voxmat, an unofficial voxel material renderer [S1, unofficial]. The HDR emissive material formula is documented in MagicaVoxel changelogs [S2].
## Sources
[S1] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
