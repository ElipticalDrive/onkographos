# Spherical Density Ramp with Noise

Also called: ramp-confined turbulence gas, steam_slab1 confined gas modeling

## Overview
Spherical Density Ramp with Noise is a procedural volume density function that confines a gas (such as steam) to a specific slab region using a spherical distance ramp and an offset table, simulating steam rising from a source [S1, unofficial]. It builds on [Procedural Noise Functions](1799-procedural-noise-functions.md) by adding spatial confinement and noise-based variation to the density falloff [S1, unofficial]. It differs from its siblings by using a precomputed cosine ramp table indexed by squared distance and random offsets, rather than sine-based patterns [2477-sine-based-procedural-voxel-generation.md], fractal distance functions [3327-mandelbulb-fractal-generation.md], or generic noise textures [4894-volumetric-density-generation.md] [G].

## How it works
**Inputs:**
- `pnt`: Point in solid texture space (used for turbulence evaluation) [S1, unofficial].
- `pnt_world`: Point in world space (used for spatial confinement) [S1, unofficial].
- `density`: Input base density value (output by reference) [S1, unofficial].
- `parms`: Parameter array where `parms[1]` is the maximum density and `parms[2]` is the exponent for the power function shaping the gas [S1, unofficial]. `parms[3]` is the multiplier for the offset table values [S1, unofficial].
- `vol`: Volume structure containing `vol.shape.center` (3D center point of the volume slab) and `vol.shape.inv_rad_sq.y` (1/radius squared of the slab) [S1, unofficial].

**Data Structures:**
- `pow_table[POW_TABLE_SIZE]`: Precomputed table of power function values [S1, unofficial].
- `ramp[RAMP_SIZE]`: Precomputed table of cosine falloff values [S1, unofficial].
- `offset[OFFSET_SIZE]`: Precomputed table of random numbers used to add noise to the ramp-off of the density [S1, unofficial].

**Steps:**
1. **Precomputation (once per image):**
   - Initialize `pow_table`: For `i` from `POW_TABLE_SIZE-1` down to `0`:
     $$ pow\_table[i] = \left( \frac{i}{POW\_TABLE\_SIZE - 1} \times parms[1] \times 2.0 \right)^{parms[2]} $$
     [S1, unofficial].
   - Initialize `ramp`: For `i` from `0` to `RAMP_SIZE-1`:
     $$ dist = \frac{i}{RAMP\_SIZE - 1.0} $$
     $$ ramp[i] = \frac{\cos(dist \times \pi) + 1.0}{2.0} $$
     [S1, unofficial].
   - `offset` is assumed to be pre-populated with random values [S1, unofficial].

2. **Base Density Evaluation:**
   - Evaluate turbulence: `turb = fast_turbulence(pnt)` [S1, unofficial].
   - Map to base density:
     $$ *density = pow\_table\left[ \left\lfloor turb \times 0.5 \times (POW\_TABLE\_SIZE - 1) \right\rfloor \right] $$
     [S1, unofficial].

3. **Spatial Confinement and Noise:**
   - Calculate squared distance from the point to the volume center:
     $$ diff = pnt\_world - vol.shape.center $$
     $$ dist\_sq = DOT\_XYZ(diff, diff) $$
     [S1, unofficial].
   - Compute initial density scaling factor:
     $$ density\_max = dist\_sq \times vol.shape.inv\_rad\_sq.y $$
     [S1, unofficial].
   - Calculate index into the random offset table using the sum of point coordinates:
     $$ indx = \left( \lfloor (pnt.x + pnt.y + pnt.z) \times 100 \rfloor \right) \ \& \ (OFFSET\_SIZE - 1) $$
     [S1, unofficial].
   - Add noise to the density scaling factor:
     $$ density\_max += parms[3] \times offset[indx] $$
     [S1, unofficial].

4. **Ramp Application:**
   - If `density_max >= 0.25`:
     - Calculate ramp index:
       $$ i = \lfloor (density\_max - 0.25) \times \frac{4}{3} \times RAMP\_SIZE \rfloor $$
       [S1, unofficial].
     - Clamp `i` to `[0, RAMP_SIZE-1]`:
       $$ i = \min(i, RAMP\_SIZE - 1) $$
       [S1, unofficial].
     - Apply ramp:
       $$ density\_max = ramp[i] $$
       [S1, unofficial].
     - Multiply base density by ramped density:
       $$ *density *= density\_max $$
       [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spherical_density_ramp_with_noise(pnt, pnt_world, density, parms, vol, pow_table, ramp, offset, POW_TABLE_SIZE, RAMP_SIZE, OFFSET_SIZE):
    # Step 1: Base Density Evaluation
    turb = fast_turbulence(pnt)
    turb_index = int(turb * 0.5 * (POW_TABLE_SIZE - 1))
    base_density = pow_table[turb_index]
    final_density = base_density

    # Step 2: Spatial Confinement and Noise
    diff_x = pnt_world.x - vol.shape.center.x
    diff_y = pnt_world.y - vol.shape.center.y
    diff_z = pnt_world.z - vol.shape.center.z
    dist_sq = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z
    
    density_max = dist_sq * vol.shape.inv_rad_sq.y
    
    indx = int((pnt.x + pnt.y + pnt.z) * 100) & (OFFSET_SIZE - 1)
    density_max += parms[3] * offset[indx]
    
    # Step 3: Ramp Application
    if density_max >= 0.25:
        i = int((density_max - 0.25) * 4 / 3 * RAMP_SIZE)
        if i >= RAMP_SIZE:
            i = RAMP_SIZE - 1
        density_max = ramp[i]
        final_density *= density_max
        
    return final_density

def fast_turbulence(pnt):
    # Standard 3D turbulence noise evaluation [G]
    return standard_3d_noise(pnt)
```

**Parameters with Typical Values:**
- `POW_TABLE_SIZE`: Not given in the sources.
- `RAMP_SIZE`: Not given in the sources.
- `OFFSET_SIZE`: Not given in the sources.
- `parms[1]`: Maximum density of the gas, range 0.0 to 1.0 [S1, unofficial].
- `parms[2]`: Exponent for the power function for gas shaping [S1, unofficial].
- `parms[3]`: Amount of randomness to use in fall off [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: The index calculation for `pow_table` and `ramp` relies on integer truncation. Ensure indices are clamped to valid ranges to avoid out-of-bounds access [S1, unofficial].
- Boundaries: The ramp is only applied if `density_max >= 0.25`. Points within the inner 25% of the normalized squared distance do not receive the cosine falloff [S1, unofficial].
- Degenerate Input: If `vol.shape.inv_rad_sq.y` is zero, the distance term becomes zero, but `density_max` still receives the noise offset `parms[3]*offset[indx]`, which may still push it above the 0.25 threshold and trigger the ramp [S1, unofficial].

## Subtopics

### [Vertical Exponential Density Ramp](2688-vertical-exponential-density-ramp.md)
The Vertical Exponential Density Ramp is a procedural density modulation technique that attenuates volumetric density as a function of vertical height to simulate rising steam or smoke. It builds on [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md) by adding a vertical falloff, preventing volumetric objects from appearing as solid columns by ensuring density decays to zero above a specific altitude. It differs from generic noise textures by applying a deterministic mathematical ramp based on world-space Y coordinates rather than procedural pattern evaluation [G].

### [NoiseTexture value evaluation](3448-noisetexture-value-evaluation.md)
NoiseTexture evaluates a volumetric color and density field by combining radial/vertical fading with double-warping via Fractal Brownian Motion (FBM) and sinusoidal noise modulation. It differs from simple procedural noise by applying spatial warping to the noise domain and modulating the result with a sine wave, creating structured, organic patterns suitable for volumetric effects like smoke or clouds.

### Radial Exponential Density Ramp
If `ZoneIndex` is `(0, 0, -1)`, calculate radial falloff: `r = sqrt(P.X^2 + P.Y^2 + P.Z^2)` [S2, unofficial]. Calculate `t = 1 - exp(-pow(r, 2) / (MaxR * 100))` where `MaxR = 1000` [S2, unofficial]. Return `Density * t` [S2, unofficial]. If `IsCaveLayerZone(ZoneIndex.Z)` is true, the function currently returns `Density` (the cave layer call is commented out) [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: O(1) per point evaluation, assuming `fast_turbulence`, table lookups, and arithmetic operations are constant time [S1, unofficial].
- Memory: O(POW_TABLE_SIZE + RAMP_SIZE + OFFSET_SIZE) for precomputed tables [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Confines gas to a specific region (slab) and simulates rising steam with noise-based variation [S1, unofficial].
- Limitations: The confinement is spherical, which may not be suitable for all slab geometries [S1, unofficial]. The use of a fixed offset table limits the randomness to a finite set of patterns [S1, unofficial].

**When to Use:**
- Use for simulating steam or smoke rising from a source where confinement to a specific region is desired [S1, unofficial].

**When Not to Use:**
- Do not use for large-scale volumetric effects that require infinite domain or non-spherical confinement [S1, unofficial].

## Background
**Origin:**
- The method was introduced by David Ebert in "Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures" [S1, unofficial].

**History and Development:**
- It was introduced to correct the lack of spatial confinement and realistic density falloff in earlier basic gas procedures, which failed to simulate steam rising from a source [S1, unofficial].

**Where it is Used:**
- Used in procedural volume rendering for simulating gases and fluids [S1, unofficial].

## Sources
[S1] Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures, https://www.researchgate.net/profile/David-Ebert-4/publication/2786953_Procedural_Modeling_Animation_and_Rendering_of_Gases_Fluids_and_Textures/links/00b7d51a73e42a3c4e000000/Procedural-Modeling-Animation-and-Rendering-of-Gases-Fluids-and-Textures.pdf, fetched 2026-10-31 (unofficial)
[S2] bw2012/UE4VoxelTerrain, https://github.com/bw2012/UE4VoxelTerrain, fetched 2026-10-26 (unofficial)
