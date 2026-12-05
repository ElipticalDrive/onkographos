# Probe Sampling

Also called: SampleProbes, GetVisibility, Probe Visibility Weighting

## Overview
Probe Sampling calculates a visibility weight for a probe based on the angle between a surface normal, the vector to the probe, and the probe's most prominent spherical harmonic (SH) direction, then samples the irradiance probe grid at a given world position and normal to return the final irradiance [S1, unofficial]. It solves the problem of efficiently retrieving view-dependent lighting information by interpolating between discrete probe locations while applying occlusion-based visibility weighting [S1, unofficial].

## How it works
**Inputs:**
- `WorldPosition`: The 3D world coordinate where irradiance is requested [S1, unofficial].
- `N`: The surface normal vector at `WorldPosition` [S1, unofficial].
- `u_ProbeBoxOrigin`: The minimum corner of the bounding box containing the probe grid [S1, unofficial].
- `u_ProbeBoxSize`: The dimensions of the bounding box [S1, unofficial].
- `u_ProbeGridResolution`: The resolution of the probe grid [S1, unofficial].
- `Nudge`: A boolean flag indicating whether to offset the sampling position along the normal [S1, unofficial].

**Outputs:**
- `FinalIrradiance`: A 3D vector representing the final irradiance color [S1, unofficial].

**Data Structures:**
- **Probe Grid:** A 3D array storing SH coefficients per texel [S1, unofficial].
- **TexelCoordinates:** Integer indices $(x, y, z)$ identifying the 8 surrounding probes in the grid [S1, unofficial].

**Parameters:**
- Exponent `1.25`: Used to sharpen the visibility falloff based on the angle between normal and probe direction [S1, unofficial].
- Clamp lower bound `0.3f`: Minimum weight contribution from the prominent direction dot product [S1, unofficial].
- Epsilon `0.000001f`: Prevents division by zero in `WeightSum` normalization [S1, unofficial].

**Steps:**
1. **Position Nudging:** If `Nudge` is true, offset the sampling position: `WorldPosition += N * 0.4` [S1, unofficial].
2. **Coordinate Transformation:** Convert world position to probe grid sample space: `SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize; SamplePoint = SamplePoint * 0.5 + 0.5` [S1, unofficial]. If any component of `SamplePoint` is outside $[0, 1]$, return `vec3(0.0)` [S1, unofficial].
3. **Volume Coordinates:** Map the normalized sample point to discrete grid coordinates: `VolumeCoords = SamplePoint * u_ProbeGridResolution` [S1, unofficial].
4. **Box Determination:** Identify the 8 surrounding voxels: `MinSampleBox = floor(VolumeCoords); MaxSampleBox = ceil(VolumeCoords)` [S1, unofficial].
5. **Trilinear Weights:** Compute weights for the 8 corners using `Trilinear(MinSampleBox, MaxSampleBox, VolumeCoords)` [S1, unofficial].
6. **Texel Mapping:** Map the min/max combinations of x, y, z to `TexelCoordinates[0..7]` [S1, unofficial].
7. **Visibility-Weighted Interpolation:** Initialize `Alpha = 0.0` and `FinalSH` as empty [S1, unofficial]. Loop $i$ from 0 to 7:
   - Fetch SH data: `sh[i] = GetSH(TexelCoordinates[i])` [S1, unofficial].
   - Compute visibility: `ProbeVisibility = GetVisibility(TexelCoordinates[i], WorldPosition, N)` [S1, unofficial].
   - Accumulate alpha: `Alpha += Trilinear[i] * (1.0 - ProbeVisibility)` [S1, unofficial].
   - Update weights: `Trilinear[i] *= ProbeVisibility` [S1, unofficial].
8. **Normalization:** `WeightSum = 1.0 - Alpha` [S1, unofficial]. Loop $i$ from 0 to 7: Scale `sh[i]` by `Trilinear[i] / max(WeightSum, 0.000001f)` and add to `FinalSH` [S1, unofficial].
9. **SH Evaluation:** Return `max(SampleSH(FinalSH, N), 0.0f)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ProbeSampling(WorldPosition, N, u_ProbeBoxOrigin, u_ProbeBoxSize, u_ProbeGridResolution, Nudge):
    # 1. Position Nudging
    if Nudge:
        WorldPosition = WorldPosition + N * 0.4

    # 2. Coordinate Transformation
    SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize
    SamplePoint = SamplePoint * 0.5 + 0.5

    # Pitfall: Check bounds
    if any(c < 0.0 or c > 1.0 for c in SamplePoint):
        return vec3(0.0)

    # 3. Volume Coordinates
    VolumeCoords = SamplePoint * u_ProbeGridResolution

    # 4. Box Determination
    MinSampleBox = floor(VolumeCoords)
    MaxSampleBox = ceil(VolumeCoords)

    # 5. Trilinear Weights
    frac = VolumeCoords - MinSampleBox
    weights = [
        (1-frac.x)*(1-frac.y)*(1-frac.z),
        (1-frac.x)*(1-frac.y)*frac.z,
        (1-frac.x)*frac.y*(1-frac.z),
        (1-frac.x)*frac.y*frac.z,
        frac.x*(1-frac.y)*(1-frac.z),
        frac.x*(1-frac.y)*frac.z,
        frac.x*frac.y*(1-frac.z),
        frac.x*frac.y*frac.z
    ]

    # 6. Texel Mapping
    TexelCoordinates = []
    for x in [MinSampleBox.x, MaxSampleBox.x]:
        for y in [MinSampleBox.y, MaxSampleBox.y]:
            for z in [MinSampleBox.z, MaxSampleBox.z]:
                TexelCoordinates.append(vec3(x, y, z))

    # 7. Visibility-Weighted Interpolation
    Alpha = 0.0
    fetched_sh = []

    for i in range(8):
        sh_coeffs = ProbeGrid[TexelCoordinates[i]] # Direct grid access
        fetched_sh.append(sh_coeffs)

        # Compute probe world position from texel coordinates
        TexCoords = TexelCoordinates[i] / u_ProbeGridResolution
        Clip = TexCoords * 2.0 - 1.0
        ProbePosition = u_ProbeBoxOrigin + Clip * u_ProbeBoxSize

        # Compute visibility weight
        Vector = normalize(ProbePosition - WorldPosition)
        ProminentDirection = normalize(vec3(sh_coeffs[0], sh_coeffs[1], sh_coeffs[2])) # Derived from SH data [G]
        term1 = pow(max(min(dot(N, Vector), 1.0), 0.0), 1.25)
        term2 = max(min(dot(N, ProminentDirection), 1.0), 0.3)
        visibility = term1 * term2

        Alpha += weights[i] * (1.0 - visibility)
        weights[i] = weights[i] * visibility

    # 8. Normalization
    WeightSum = 1.0 - Alpha
    Epsilon = 0.000001
    FinalSH = [0.0] * len(fetched_sh[0])

    for i in range(8):
        normalized_weight = weights[i] / max(WeightSum, Epsilon)
        for k in range(len(FinalSH)):
            FinalSH[k] += fetched_sh[i][k] * normalized_weight

    # 9. SH Evaluation
    Irradiance = sum(FinalSH[i] * SH_Basis(i, N) for i in range(len(FinalSH)))
    return max(Irradiance, 0.0)
```

## Subtopics

### Tetrahedral Light Probe Interpolation
Probes are organized into a tetrahedral grid, and the system tracks which tetrahedron an object resides in [S2, unofficial]. It retrieves the SH weights of the probes at the vertices of the appropriate tetrahedron and interpolates them according to the barycentric coordinates of the object within the cell [S2, unofficial]. The interpolated value $f_{lm}$ is fed into the reconstruction equation $f_{tilde}(n) = \sum_{i=0}^{n} f_i \times y_i(n)$ with $s$ set to the surface normal $n$ to calculate approximate irradiance [S2, unofficial].

### Irradiance Map Generation
Two buffers store world-space positions ($x$) and normals ($n$) for static objects [S2, unofficial]. The retrieved values for $x$ and $n$ are used to perform a cone trace, and the results of the cone trace are accumulated along the length of the cone until the maximum length is reached or occlusion reaches a pre-set value, then stored in the final irradiance map [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, involving a fixed number of operations (8 texel fetches, visibility checks, and arithmetic) [S1, unofficial]. The cost depends on the complexity of the visibility calculation and SH evaluation [S1, unofficial].
- **Memory Complexity:** Depends on the probe grid size, with each probe storing SH coefficients [S1, unofficial].
- **Strengths:** Fast evaluation compared to real-time ray tracing for indirect lighting; smooth interpolation between probes reduces noise; visibility weighting mitigates self-occlusion artifacts [S1, unofficial].
- **Limitations:** Visibility calculation can be expensive if raycasting is used; artifacts may occur if the probe grid is too sparse or if visibility weights are inaccurate [S1, unofficial].
- **When to use:** When pre-computed lighting is available and real-time evaluation is required; suitable for static or slowly changing scenes [S1, unofficial].
- **When not to use:** For dynamic scenes where lighting changes rapidly, or when high-fidelity dynamic shadows are required without pre-computation [S1, unofficial].

## Background
Probe Sampling is commonly used in real-time rendering engines for global illumination, particularly in techniques like Irradiance Volumes or Probe-Based Global Illumination [S2, unofficial]. It allows for the efficient storage and retrieval of indirect lighting information by leveraging Spherical Harmonics to represent the angular distribution of light, enabling smooth interpolation and view-dependent shading [S2, unofficial]. The method was notably integrated into Unity's light probe system, where it shades dynamic objects using weights interpolated from the nearest probes [S2, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S2] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
