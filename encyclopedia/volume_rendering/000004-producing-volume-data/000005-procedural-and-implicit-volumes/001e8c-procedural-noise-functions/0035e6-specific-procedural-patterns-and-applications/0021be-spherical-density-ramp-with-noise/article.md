# Spherical Density Ramp with Noise

Also called: steam_slab1 confined gas modeling, ramp-confined turbulence gas

## Overview
Spherical Density Ramp with Noise is a procedural volume density function that confines gas to a slab region using a spherical distance ramp and an offset table, simulating steam rising from a source [S1, unofficial]. It builds on [Procedural Noise Functions](1799-procedural-noise-functions.md) by adding spatial confinement and noise-based variation to prevent the gas from appearing as a solid, uniform column [S1, unofficial]. It differs from its siblings by using a precomputed cosine falloff ramp indexed by a squared-distance-derived scaling factor, rather than simple exponential decay or raw noise evaluation [S1, unofficial].

## How it works
**Inputs:**
- `pnt`: Point in solid texture space (used for turbulence evaluation) [S1, unofficial].
- `pnt_world`: Point in world space (used for spatial confinement) [S1, unofficial].
- `density`: Input base density value (modified in place) [S1, unofficial].
- `parms`: Parameter array where `parms[1]` is a scaling factor for turbulence, `parms[2]` is the exponent for the power function, and `parms[3]` is the multiplier for the random offset table [S1, unofficial].
- `vol`: Volume structure containing `vol.shape.center` (3D center of the slab) and `vol.shape.inv_rad_sq.y` (inverse squared radius of the slab) [S1, unofficial].

**Outputs:**
- Modified `density`: The final density value after applying turbulence, noise, and spherical ramp confinement [S1, unofficial].

**Data Structures:**
- `pow_table[POW_TABLE_SIZE]`: Precomputed table mapping turbulence values to base density. Size is not given in the sources.
- `ramp[RAMP_SIZE]`: Precomputed table of cosine falloff values. Size is not given in the sources.
- `offset[OFFSET_SIZE]`: Precomputed table of random numbers used to add noise to the density scaling factor. Size is not given in the sources.

**Steps:**
1. **Precomputation (once per image/render):**
   - Initialize `pow_table`: For `i` from `POW_TABLE_SIZE - 1` down to `0`:
     $$ \text{pow\_table}[i] = \left( \frac{i}{\text{POW\_TABLE\_SIZE} - 1} \times \text{parms}[1] \times 2.0 \right)^{\text{parms}[2]} $$
   - Initialize `ramp`: For `i` from `0` to `RAMP_SIZE - 1`:
     $$ \text{dist} = \frac{i}{\text{RAMP\_SIZE} - 1.0} $$
     $$ \text{ramp}[i] = \frac{\cos(\text{dist} \times \pi) + 1.0}{2.0} $$
   - Note: `make_ramp_table` is called once [S1, unofficial].

2. **Turbulence Evaluation:**
   - Evaluate `turb = fast_turbulence(pnt)` [S1, unofficial].
   - Map turbulence to base density:
     $$ \text{index} = \left\lfloor \text{turb} \times 0.5 \times (\text{POW\_TABLE\_SIZE} - 1) \right\rfloor $$
     $$ \text{density} = \text{pow\_table}[\text{index}] $$

3. **Spatial Confinement and Noise:**
   - Calculate squared distance from the point to the volume center:
     $$ \text{diff} = \text{pnt\_world} - \text{vol.shape.center} $$
     $$ \text{dist\_sq} = \text{diff}_x^2 + \text{diff}_y^2 + \text{diff}_z^2 $$
   - Compute initial density scaling factor:
     $$ \text{density\_max} = \text{dist\_sq} \times \text{vol.shape.inv\_rad\_sq.y} $$
   - Calculate index into the random offset table using the sum of world coordinates:
     $$ \text{indx} = \left( \lfloor (\text{pnt\_world}.x + \text{pnt\_world}.y + \text{pnt\_world}.z) \times 100 \rfloor \right) \ \& \ (\text{OFFSET\_SIZE} - 1) $$
   - Add noise to the scaling factor:
     $$ \text{density\_max} += \text{parms}[3] \times \text{offset}[\text{indx}] $$

4. **Ramp Application:**
   - If `density_max >= 0.25`:
     - Calculate ramp index:
       $$ i = \lfloor (\text{density\_max} - 0.25) \times \frac{4}{3} \times \text{RAMP\_SIZE} \rfloor $$
     - Clamp `i` to `[0, RAMP_SIZE - 1]`:
       $$ i = \min(i, \text{RAMP\_SIZE} - 1) $$
     - Apply ramp:
       $$ \text{density\_max} = \text{ramp}[i] $$
     - Multiply base density by ramped factor:
       $$ \text{density} *= \text{density\_max} $$
   - If `density_max < 0.25`, the density remains unchanged by the ramp (no falloff applied) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fast_turbulence(pnt):
    # Standard 3D turbulence function returning a value in [0, 1] [G]
    x, y, z = pnt.x, pnt.y, pnt.z
    return (math.sin(x * 1.1) + math.cos(y * 1.3) + math.sin(z * 1.7)) / 3.0 + 0.5

def precompute(parms, pow_table_size, ramp_size):
    pow_table = [0.0] * pow_table_size
    for i in range(pow_table_size - 1, -1, -1):
        val = (i / (pow_table_size - 1)) * parms[1] * 2.0
        pow_table[i] = math.pow(val, parms[2])
    ramp = [0.0] * ramp_size
    for i in range(ramp_size):
        dist = i / (ramp_size - 1.0)
        ramp[i] = (math.cos(dist * math.pi) + 1.0) / 2.0
    return pow_table, ramp

def spherical_density_ramp_with_noise(pnt, pnt_world, density, parms, vol, 
                                      pow_table, ramp, offset, 
                                      pow_table_size, ramp_size, offset_size):
    # Step 1: Turbulence
    turb = fast_turbulence(pnt)
    
    # Map turbulence to base density
    index = int(turb * 0.5 * (pow_table_size - 1))
    index = max(0, min(index, pow_table_size - 1))
    density = pow_table[index]
    
    # Step 2: Spatial Confinement
    diff_x = pnt_world.x - vol.shape.center.x
    diff_y = pnt_world.y - vol.shape.center.y
    diff_z = pnt_world.z - vol.shape.center.z
    dist_sq = diff_x**2 + diff_y**2 + diff_z**2
    
    density_max = dist_sq * vol.shape.inv_rad_sq.y
    
    # Step 3: Noise
    coord_sum = pnt_world.x + pnt_world.y + pnt_world.z
    indx = int(coord_sum * 100) & (offset_size - 1)
    density_max += parms[3] * offset[indx]
    
    # Step 4: Ramp
    if density_max >= 0.25:
        i = int((density_max - 0.25) * (4.0 / 3.0) * ramp_size)
        i = min(i, ramp_size - 1)
        density_max = ramp[i]
        density *= density_max
        
    return density
```

**Parameters:**
- `parms[1]`: Scaling factor for turbulence input to the power function. Not given in the sources.
- `parms[2]`: Exponent for the power function shaping the gas. Not given in the sources.
- `parms[3]`: Multiplier for the random offset table values, controlling noise amplitude. Not given in the sources.
- `vol.shape.center`: 3D center point of the volume slab. Not given in the sources.
- `vol.shape.inv_rad_sq.y`: Inverse squared radius of the slab. Not given in the sources.
- `POW_TABLE_SIZE`: Size of the power table. Not given in the sources.
- `RAMP_SIZE`: Size of the ramp table. Not given in the sources.
- `OFFSET_SIZE`: Size of the offset table. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** The index calculation for `pow_table` uses floating-point multiplication and casting to `int`. Ensure the turbulence function output is within the expected range to avoid out-of-bounds access [S1, unofficial].
- **Boundaries:** The ramp index `i` is clamped to `RAMP_SIZE - 1`. If `density_max` is very large, `i` saturates at the end of the ramp, applying the minimum density value of 0 for the cosine ramp at `dist=1` [S1, unofficial].
- **Degenerate Input:** If `vol.shape.inv_rad_sq.y` is zero, `density_max` will be zero, and no ramp will be applied (since `0 < 0.25`) [S1, unofficial].

## Subtopics

### [Vertical Exponential Density Ramp](2688-vertical-exponential-density-ramp.md)
The Vertical Exponential Density Ramp is a procedural density modulation technique that attenuates volumetric density as a function of vertical height to simulate rising steam or smoke. It builds on [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md) by adding a vertical falloff, preventing volumetric objects from appearing as solid columns by ensuring density decays to zero above a specific altitude. It differs from generic noise textures by applying a deterministic mathematical ramp based on world-space Y coordinates rather than procedural pattern evaluation [G].

### [NoiseTexture value evaluation](3448-noisetexture-value-evaluation.md)
NoiseTexture evaluates a volumetric color and density field by combining radial/vertical fading with double-warping via Fractal Brownian Motion (FBM) and sinusoidal noise modulation. It differs from simple procedural noise by applying spatial warping to the noise domain and modulating the result with a sine wave, creating structured, organic patterns suitable for volumetric effects like smoke or clouds.

### Radial Exponential Density Ramp
If `ZoneIndex` is `(0, 0, -1)`, calculate radial falloff: `r = sqrt(P.X^2 + P.Y^2 + P.Z^2)` [S2, unofficial]. Calculate `t = 1 - exp(-pow(r, 2) / (MaxR * 100))` where `MaxR = 1000` [S2, unofficial]. Return `Density * t` [S2, unofficial]. If `IsCaveLayerZone(ZoneIndex.Z)` is true, the function currently returns `Density` (the cave layer call is commented out) [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, assuming `fast_turbulence` is $O(1)$ [G].
- **Memory Complexity:** $O(\text{POW\_TABLE\_SIZE} + \text{RAMP\_SIZE} + \text{OFFSET\_SIZE})$ for the lookup tables [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with the number of samples. The use of lookup tables (`pow_table`, `ramp`, `offset`) reduces the cost of expensive functions like `pow` and `cos` during rendering [S1, unofficial].
- **Strengths:** Efficient confinement of gas to a specific region; realistic steam-like appearance due to spherical falloff and noise; precomputed tables speed up rendering [S1, unofficial].
- **Limitations:** Limited to spherical confinement; noise is discrete (table-based) and may exhibit aliasing or banding if `OFFSET_SIZE` is small; ramp is fixed cosine shape [S1, unofficial].
- **When to use:** Simulating steam, smoke, or gas clouds confined to a specific volume (e.g., rising from a teacup or vent) [S1, unofficial].
- **When not to use:** When global, unconfined noise is desired; when smooth, continuous noise is required without table-based artifacts [G].

## Background
The technique was developed to address the issue of procedural gas textures appearing as solid, uniform columns without spatial confinement or realistic density variation [S1, unofficial]. It uses a combination of turbulence, power functions, and a spherical ramp to simulate steam rising from a source, such as a teacup [S1, unofficial].

## Sources
[S1] Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures, https://www.researchgate.net/profile/David-Ebert-4/publication/2786953_Procedural_Modeling_Animation_and_Rendering_of_Gases_Fluids_and_Textures/links/00b7d51a73e42a3c4e000000/Procedural-Modeling-Animation-and-Rendering-of-Gases-Fluids-and-Textures.pdf, fetched 2026-10-31 (unofficial)
[S2] bw2012/UE4VoxelTerrain, https://github.com/bw2012/UE4VoxelTerrain, fetched 2026-10-26 (unofficial)
