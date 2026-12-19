# Probe Sampling

Also called: GetVisibility, Probe Visibility Weighting, SampleProbes

## Overview
Probe Sampling calculates a visibility weight for a light probe based on the geometric relationship between the surface normal, the vector to the probe, and the probe's most prominent spherical harmonic (SH) direction [S1, unofficial]. It samples the irradiance probe grid at a given world position and normal, applying this visibility weighting and trilinear interpolation to return the final irradiance [S1, unofficial]. It differs from sibling [Warp Animation](13351-warp-animation.md) by focusing on occlusion-aware visibility weighting rather than temporal or spatial deformation of the probe data.

## How it works
**Inputs:**
- `WorldPosition`: The world-space position of the surface point.
- `Normal`: The surface normal at `WorldPosition`.
- `u_ProbeGridResolution`: The resolution of the probe grid (e.g., $N \times N \times N$).
- `u_ProbeBoxOrigin`: The world-space origin of the probe grid bounding box.
- `u_ProbeBoxSize`: The world-space size of the probe grid bounding box.
- `Nudge`: A boolean flag indicating whether to offset the sampling position along the normal.

**Outputs:**
- `FinalSH`: The interpolated and visibility-weighted spherical harmonic coefficients representing the irradiance at the surface point.

**Data Structures:**
- **Probe Grid:** A 3D array of SH coefficients. Each texel contains SH data (typically coefficients for the first few bands).
- **TexelCoordinates:** Integer indices $(x, y, z)$ identifying a specific probe in the grid.
- **SH Data:** Coefficients $f_{lm}$ representing the directional light distribution.

**Parameters:**
- Exponent: $1.25$ (sharpens visibility falloff) [S1, unofficial].
- Clamp lower bound: $0.3$ (minimum weight from prominent direction) [S1, unofficial].
- Epsilon: $0.000001$ (prevents division by zero) [S1, unofficial].

**Steps:**

1.  **Convert texel coordinates to normalized clip space:**
    $$ \text{TexCoords} = \frac{\text{Texel}}{u\_ProbeGridResolution} $$
    $$ \text{Clip} = \text{TexCoords} \times 2.0 - 1.0 $$
    [S1, unofficial]

2.  **Compute probe world position:**
    $$ \text{ProbePosition} = u\_ProbeBoxOrigin + \text{Clip} \times u\_ProbeBoxSize $$
    [S1, unofficial]

3.  **Compute normalized vector from world position to probe:**
    $$ \text{Vector} = \text{normalize}(\text{ProbePosition} - \text{WorldPosition}) $$
    [S1, unofficial]

4.  **Compute weight using surface normal and probe direction:**
    Let $\text{ProminentDirection}$ be derived from the SH data of the probe [S1, unofficial].
    $$ \text{Weight} = \text{pow}(\text{clamp}(\text{dot}(\text{Normal}, \text{Vector}), 0.0, 1.0), 1.25) \times \text{clamp}(\text{dot}(\text{Normal}, \text{ProminentDirection}), 0.3, 1.0) $$
    [S1, unofficial]

5.  **Nudge the world position (optional):**
    If `Nudge` is true:
    $$ \text{WorldPosition} += \text{Normal} \times 0.4 $$
    [S1, unofficial]

6.  **Convert world position to probe grid sample space:**
    $$ \text{SamplePoint} = \frac{\text{WorldPosition} - u\_ProbeBoxOrigin}{u\_ProbeBoxSize} $$
    $$ \text{SamplePoint} = \text{SamplePoint} \times 0.5 + 0.5 $$
    [S1, unofficial]

7.  **Compute volume coordinates:**
    $$ \text{VolumeCoords} = \text{SamplePoint} \times u\_ProbeGridResolution $$
    [S1, unofficial]

8.  **Determine min and max box corners:**
    $$ \text{MinSampleBox} = \lfloor \text{VolumeCoords} \rfloor $$
    $$ \text{MaxSampleBox} = \lceil \text{VolumeCoords} \rceil $$
    [S1, unofficial]

9.  **Compute trilinear weights for the 8 corners:**
    Calculate weights $w_i$ for $i \in [0, 7]$ based on the distance of $\text{VolumeCoords}$ to the corners defined by $\text{MinSampleBox}$ and $\text{MaxSampleBox}$ [S1, unofficial].

10. **Map the 8 corner indices to TexelCoordinates:**
    Generate the 8 integer coordinate combinations from $\text{MinSampleBox}$ and $\text{MaxSampleBox}$ [S1, unofficial].

11. **Loop over the 8 corners to fetch SH data and apply visibility:**
    Initialize $\text{Alpha} = 0.0$ and $\text{FinalSH}$ as empty [S1, unofficial].
    For $i$ from 0 to 7:
    - Fetch SH data: $\text{sh}[i] = \text{GetSH}(\text{TexelCoordinates}[i])$ [S1, unofficial].
    - Compute Probe Visibility: $\text{ProbeVisibility} = \text{GetVisibility}(\dots)$ using the logic in Step 4 [S1, unofficial].
    - Update Alpha: $\text{Alpha} += \text{Trilinear}[i] \times (1.0 - \text{ProbeVisibility})$ [S1, unofficial].
    - Update Trilinear weights: $\text{Trilinear}[i] *= \text{ProbeVisibility}$ [S1, unofficial].

12. **Compute WeightSum:**
    $$ \text{WeightSum} = 1.0 - \text{Alpha} $$
    [S1, unofficial]

13. **Normalize and accumulate FinalSH:**
    For $i$ from 0 to 7:
    $$ \text{FinalSH} += \text{sh}[i] \times \frac{\text{Trilinear}[i]}{\max(\text{WeightSum}, 0.000001)} $$
    [S1, unofficial]

14. **Return result:**
    $$ \text{Result} = \max(\text{SampleSH}(\text{FinalSH}, \text{Normal}), 0.0) $$
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ProbeSampling(WorldPosition, Normal, u_ProbeGridResolution, u_ProbeBoxOrigin, u_ProbeBoxSize, Nudge):
    # Step 6-7: Convert world position to probe grid sample space
    SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize
    SamplePoint = SamplePoint * 0.5 + 0.5
    
    # Pitfall: If SamplePoint is outside [0, 1], return zero [S1, unofficial]
    if any(SamplePoint < 0.0) or any(SamplePoint > 1.0):
        return vec3(0.0)

    # Step 5: Nudge position if required [S1, unofficial]
    if Nudge:
        WorldPosition = WorldPosition + Normal * 0.4

    # Recompute SamplePoint with nudged position if Nudge was applied? 
    # Note: The source steps list Nudge after computing SamplePoint from original WorldPosition, 
    # but Step 6 says "Convert world position...". Assuming Nudge affects the sampling point.
    # Re-evaluating Step 6 with potentially nudged position if Nudge is true.
    # However, source step order: 5 is Nudge, 6 is Convert. 
    # Let's assume SamplePoint is computed from the (possibly nudged) WorldPosition.
    SamplePoint = (WorldPosition - u_ProbeBoxOrigin) / u_ProbeBoxSize
    SamplePoint = SamplePoint * 0.5 + 0.5
    
    # Check bounds again after nudge if necessary, though source implies check at step 6/7
    if any(SamplePoint < 0.0) or any(SamplePoint > 1.0):
        return vec3(0.0)

    VolumeCoords = SamplePoint * u_ProbeGridResolution
    MinSampleBox = floor(VolumeCoords)
    MaxSampleBox = ceil(VolumeCoords)
    
    # Step 9: Compute Trilinear weights
    Trilinear = ComputeTrilinearWeights(MinSampleBox, MaxSampleBox, VolumeCoords)
    
    # Step 10: Map corners to TexelCoordinates
    TexelCoordinates = GetCornerTexels(MinSampleBox, MaxSampleBox)
    
    Alpha = 0.0
    FinalSH = empty_vector()
    
    # Step 11: Loop over 8 corners
    for i in range(8):
        sh = GetSH(TexelCoordinates[i])
        
        # Compute Probe Visibility
        # Need ProbePosition for this corner to compute Vector
        # Texel to Clip
        Texel = TexelCoordinates[i]
        TexCoords = Texel / u_ProbeGridResolution
        Clip = TexCoords * 2.0 - 1.0
        ProbePosition = u_ProbeBoxOrigin + Clip * u_ProbeBoxSize
        
        Vector = normalize(ProbePosition - WorldPosition)
        
        # Get ProminentDirection from SH data [S1, unofficial]
        ProminentDirection = GetProminentDirection(sh)
        
        # Compute Weight [S1, unofficial]
        Dot1 = clamp(dot(Normal, Vector), 0.0, 1.0)
        Dot2 = clamp(dot(Normal, ProminentDirection), 0.3, 1.0)
        ProbeVisibility = pow(Dot1, 1.25) * Dot2
        
        Alpha += Trilinear[i] * (1.0 - ProbeVisibility)
        Trilinear[i] = Trilinear[i] * ProbeVisibility
        
        # Accumulate SH
        # We need to scale by the normalized weight later, but source does it in step 13
        # Here we just store the weighted SH contribution? 
        # Source Step 11: "update Alpha and Trilinear weights"
        # Source Step 13: "Scale sh[i] by Trilinear[i] / max(WeightSum...)"
        # So we store the original sh[i] and the modified Trilinear[i]
        pass

    WeightSum = 1.0 - Alpha
    
    # Step 13: Normalize and accumulate
    for i in range(8):
        if WeightSum > 0.000001:
            Scale = Trilinear[i] / WeightSum
            FinalSH = FinalSH + sh[i] * Scale
        else:
            FinalSH = FinalSH + sh[i] * 0.0 # Or handle division by zero
            
    # Step 14: Sample SH with Normal
    Result = SampleSH(FinalSH, Normal)
    return max(Result, 0.0)
```

## Subtopics

### Tetrahedral Light Probe Interpolation
Organizes probes into a tetrahedral grid rather than a cubic one [S2, unofficial]. Unity tracks which tetrahedron an object resides in, retrieves SH weights from the four vertices, and interpolates them using barycentric coordinates [S2, unofficial]. The interpolated $f_{lm}$ is fed into the reconstruction equation $f_tilde(n) = \sum_{i=0}^{n} f_i \cdot y_i(n)$ with $s$ set to the surface normal $n$ [S2, unofficial]. This method is chosen when the scene layout benefits from tetrahedral tessellation or when using Unity's specific light probe system [S2, unofficial].

### Irradiance Map Generation
Uses two buffers to store world-space positions ($x$) and normals ($n$) for static objects [S2, unofficial]. These values are used to perform a cone trace, and the results are stored in the final irradiance map [S2, unofficial]. This is used for baking indirect lighting onto static geometry [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Constant time per sample, dependent on the number of surrounding probes (8 for trilinear, 4 for tetrahedral) and the cost of SH evaluation.
- **Memory Complexity:** Proportional to the number of probes in the grid.
- **Strengths:** Provides occlusion-aware lighting by weighting probes based on visibility [S1, unofficial]. Efficient for dynamic objects moving through a static probe grid [S2, unofficial].
- **Limitations:** Trilinear interpolation in a cubic grid may introduce artifacts if the probe distribution is sparse or non-uniform [S1, unofficial]. The visibility weighting relies on the "prominent direction" derived from SH data, which may not always accurately represent complex occlusion [S1, unofficial].
- **When to use:** When dynamic objects require indirect lighting in a scene with a pre-computed light probe grid [S1, S2, unofficial].
- **When not to use:** For static geometry where baked irradiance maps are more appropriate [S2, unofficial], or when high-accuracy occlusion is required beyond simple directional weighting [S1, unofficial].

## Background
Probe Sampling is part of the generic operators family for volume rendering and light probe systems [S1, unofficial]. It was implemented in the Candela engine (unofficial source) for volumetric display and in Unity's light probe system for cloud-baked indirect illumination [S1, S2, unofficial]. The method combines trilinear interpolation with geometric visibility weighting to provide smooth, occlusion-aware lighting for dynamic objects [S1, S2, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S2] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
