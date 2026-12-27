# Probe Sampling

Also called: GetVisibility, Probe Visibility Weighting, SampleProbes

## Overview
Probe Sampling calculates a visibility weight for a light probe based on the geometric relationship between the surface normal, the vector to the probe, and the probe's most prominent spherical harmonic (SH) direction [S1, unofficial]. It samples the irradiance probe grid at a given world position and normal, applying this visibility weighting and trilinear interpolation to return the final irradiance [S1, unofficial]. It differs from sibling [Warp Animation](13351-warp-animation.md) by focusing on occlusion-aware visibility weighting rather than temporal or spatial deformation of the probe data [G].

## How it works
**Inputs:**
- `WorldPosition`: The world-space position of the surface point [S1, unofficial].
- `Normal`: The surface normal at `WorldPosition` [S1, unofficial].
- `u_ProbeGridResolution`: The resolution of the probe grid (e.g., $N \times N \times N$) [S1, unofficial].
- `u_ProbeBoxOrigin`: The world-space origin of the probe grid bounding box [S1, unofficial].
- `u_ProbeBoxSize`: The world-space size of the probe grid bounding box [S1, unofficial].
- `Nudge`: A boolean flag indicating whether to offset the sampling position along the normal [S1, unofficial].

**Outputs:**
- `FinalSH`: The interpolated and visibility-weighted spherical harmonic coefficients representing the irradiance at the surface point [S1, unofficial].

**Data Structures:**
- **Probe Grid:** A 3D array of SH coefficients [S1, unofficial].
- **TexelCoordinates:** Integer indices $(x, y, z)$ identifying a specific probe in the grid [S1, unofficial].
- **SH Data:** Coefficients $f_{lm}$ representing the directional light distribution [S1, unofficial].

**Parameters:**
- Exponent: $1.25$ sharpens the visibility falloff based on the angle between normal and probe direction [S1, unofficial].
- Clamp lower bound: $0.3$ sets the minimum weight contribution from the prominent direction dot product [S1, unofficial].
- Epsilon: $0.000001$ prevents division by zero in `WeightSum` normalization [S1, unofficial].

**Steps:**
1. Convert texel coordinates to normalized clip space: $\text{TexCoords} = \text{vec3}(\text{Texel}) / u\_ProbeGridResolution$; $\text{Clip} = \text{TexCoords} \times 2.0 - 1.0$ [S1, unofficial].
2. Compute probe world position: $\text{ProbePosition} = u\_ProbeBoxOrigin + \text{Clip} \times u\_ProbeBoxSize$ [S1, unofficial].
3. Compute normalized vector from world position to probe: $\text{Vector} = \text{normalize}(\text{ProbePosition} - \text{WorldPosition})$ [S1, unofficial].
4. Compute weight using surface normal and probe direction: $\text{Weight} = \text{pow}(\text{clamp}(\text{dot}(\text{Normal}, \text{Vector}), 0.0, 1.0), 1.25) \times \text{clamp}(\text{dot}(\text{Normal}, \text{ProminentDirection}), 0.3, 1.0)$, where $\text{ProminentDirection}$ is derived from the SH data [S1, unofficial].
5. Nudge the world position along the normal if $\text{Nudge}$ is true: $\text{WorldPosition} \leftarrow \text{WorldPosition} + \text{Normal} \times 0.4$ [S1, unofficial].
6. Convert world position to probe grid sample space: $\text{SamplePoint} = (\text{WorldPosition} - u\_ProbeBoxOrigin) / u\_ProbeBoxSize$; $\text{SamplePoint} \leftarrow \text{SamplePoint} \times 0.5 + 0.5$ [S1, unofficial].
7. Compute volume coordinates: $\text{VolumeCoords} = \text{SamplePoint} \times u\_ProbeGridResolution$ [S1, unofficial].
8. Determine min and max box corners: $\text{MinSampleBox} = \lfloor \text{VolumeCoords} \rfloor$; $\text{MaxSampleBox} = \lceil \text{VolumeCoords} \rceil$ [S1, unofficial].
9. Compute trilinear weights for the 8 corners using $\text{Trilinear}(\text{MinSampleBox}, \text{MaxSampleBox}, \text{VolumeCoords})$ [S1, unofficial].
10. Map the 8 corner indices to $\text{TexelCoordinates}[0..7]$ based on $\text{Min/Max}$ combinations of $x, y, z$ [S1, unofficial].
11. Loop $i$ from 0 to 7: Fetch SH data for $\text{TexelCoordinates}[i]$, compute $\text{ProbeVisibility}$, update $\text{Alpha}$ and $\text{Trilinear}$ weights [S1, unofficial].
12. Inside loop: $\text{sh}[i] = \text{GetSH}(\text{TexelCoordinates}[i])$; $\text{ProbeVisibility} = \text{GetVisibility}(\dots)$; $\text{Alpha} \leftarrow \text{Alpha} + \text{Trilinear}[i] \times (1.0 - \text{ProbeVisibility})$; $\text{Trilinear}[i] \leftarrow \text{Trilinear}[i] \times \text{ProbeVisibility}$ [S1, unofficial].
13. Compute $\text{WeightSum} = 1.0 - \text{Alpha}$ [S1, unofficial].
14. Initialize $\text{FinalSH}$ as empty [S1, unofficial].
15. Loop $i$ from 0 to 7: Scale $\text{sh}[i]$ by $\text{Trilinear}[i] / \max(\text{WeightSum}, 0.000001)$ and add to $\text{FinalSH}$ [S1, unofficial].
16. Return $\max(\text{SampleSH}(\text{FinalSH}, \text{Normal}), 0.0)$ [S1, unofficial].
17. Pitfall: If $\text{SamplePoint}$ is outside the $[0, 1]$ range, the function returns $\text{vec3}(0.0)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ProbeSampling(WorldPosition, Normal, u_ProbeGridResolution, u_ProbeBoxOrigin, u_ProbeBoxSize, Nudge):
    # Step 6: Convert world position to probe grid sample space
    SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize
    SamplePoint = SamplePoint * 0.5 + 0.5

    # Pitfall: If SamplePoint is outside the [0, 1] range, return vec3(0.0)
    if any(SamplePoint < 0.0) or any(SamplePoint > 1.0):
        return vec3(0.0)

    # Step 5: Nudge position if required
    if Nudge:
        WorldPosition = WorldPosition + Normal * 0.4

    # Recompute SamplePoint with potentially nudged position
    SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize
    SamplePoint = SamplePoint * 0.5 + 0.5
    if any(SamplePoint < 0.0) or any(SamplePoint > 1.0):
        return vec3(0.0)

    # Step 7: Compute volume coordinates
    VolumeCoords = SamplePoint * u_ProbeGridResolution

    # Step 8: Determine min and max box corners
    MinSampleBox = floor(VolumeCoords)
    MaxSampleBox = ceil(VolumeCoords)

    # Step 10: Map the 8 corner indices to TexelCoordinates[0..7]
    TexelCoordinates = []
    for x in [MinSampleBox.x, MaxSampleBox.x]:
        for y in [MinSampleBox.y, MaxSampleBox.y]:
            for z in [MinSampleBox.z, MaxSampleBox.z]:
                TexelCoordinates.append(vec3(x, y, z))

    # Step 9: Compute trilinear weights for the 8 corners
    frac = VolumeCoords - floor(VolumeCoords)
    Trilinear = []
    for i in range(8):
        corner = TexelCoordinates[i]
        wx = 1.0 - frac.x if corner.x == MinSampleBox.x else frac.x
        wy = 1.0 - frac.y if corner.y == MinSampleBox.y else frac.y
        wz = 1.0 - frac.z if corner.z == MinSampleBox.z else frac.z
        Trilinear.append(wx * wy * wz)

    Alpha = 0.0
    sh_list = []

    # Step 11 & 12: Loop over the 8 corners
    for i in range(8):
        # Fetch SH data
        sh = FetchSH(TexelCoordinates[i])
        sh_list.append(sh)

        # Step 1: Convert texel coordinates to normalized clip space
        Texel = TexelCoordinates[i]
        TexCoords = Texel / u_ProbeGridResolution
        Clip = TexCoords * 2.0 - 1.0

        # Step 2: Compute probe world position
        ProbePosition = u_ProbeBoxOrigin + Clip * u_ProbeBoxSize

        # Step 3: Compute normalized vector from world position to probe
        Vector = normalize(ProbePosition - WorldPosition)

        # Derive ProminentDirection from SH data [G]
        ProminentDirection = GetProminentDirection(sh)

        # Step 4: Compute weight
        Dot1 = clamp(dot(Normal, Vector), 0.0, 1.0)
        Dot2 = clamp(dot(Normal, ProminentDirection), 0.3, 1.0)
        Weight = pow(Dot1, 1.25) * Dot2

        # Update Alpha and Trilinear weights
        Alpha += Trilinear[i] * (1.0 - Weight)
        Trilinear[i] = Trilinear[i] * Weight

    # Step 13: Compute WeightSum
    WeightSum = 1.0 - Alpha

    # Step 14: Initialize FinalSH
    FinalSH = []

    # Step 15: Normalize and accumulate FinalSH
    for i in range(8):
        scale = Trilinear[i] / max(WeightSum, 0.000001)
        FinalSH = FinalSH + sh_list[i] * scale

    # Step 16: Return result
    Result = EvaluateSH(FinalSH, Normal)
    return max(Result, 0.0)

def FetchSH(TexelCoordinates):
    # Standard 3D texture lookup returning SH coefficients [G]
    return u_ProbeGrid[TexelCoordinates.x][TexelCoordinates.y][TexelCoordinates.z]

def GetProminentDirection(sh):
    # [G] Standard method: compute the direction of maximum energy from SH coefficients
    return normalize(vec3(sh[1], sh[2], sh[3]))

def EvaluateSH(sh_coeffs, normal):
    # [G] Standard SH evaluation: sum of coefficients times basis functions evaluated at normal
    result = 0.0
    for i in range(len(sh_coeffs)):
        result += sh_coeffs[i] * BasisFunction(i, normal)
    return result
```

## Subtopics

### Tetrahedral Light Probe Interpolation
Organizes probes into a tetrahedral grid rather than a cubic one [S2, unofficial]. Unity tracks which tetrahedron an object resides in, retrieves SH weights from the four vertices, and interpolates them using barycentric coordinates [S2, unofficial]. The interpolated $f_{lm}$ is fed into the reconstruction equation $f_{\text{tilde}}(n) = \sum_{i=0}^{n} f_i \cdot y_i(n)$ with $s$ set to the surface normal $n$ [S2, unofficial]. This variant is used in Unity's light probe system [S2, unofficial].

### Irradiance Map Generation
Uses two buffers to store world-space positions ($x$) and normals ($n$) for static objects [S2, unofficial]. These values are used to perform a cone trace, and the results are stored in the final irradiance map [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides occlusion-aware lighting by weighting probes based on visibility [G].
- **Limitations:** Trilinear interpolation in a cubic grid may introduce artifacts if the probe distribution is sparse or non-uniform [G]. The visibility weighting relies on the "prominent direction" derived from SH data, which may not always accurately represent complex occlusion [G].
- **When to use:** When dynamic objects require indirect lighting in a scene with a pre-computed light probe grid [G].
- **When not to use:** For static geometry where baked irradiance maps are more appropriate [G], or when high-accuracy occlusion is required beyond simple directional weighting [G].

## Background
Probe Sampling is part of the generic operators family for volume rendering and light probe systems [S1, unofficial]. It was implemented in the Candela engine for volumetric display and in Unity's light probe system for cloud-baked indirect illumination [S1, S2, unofficial]. The method combines trilinear interpolation with geometric visibility weighting to provide smooth, occlusion-aware lighting for dynamic objects [S1, S2, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S2] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
