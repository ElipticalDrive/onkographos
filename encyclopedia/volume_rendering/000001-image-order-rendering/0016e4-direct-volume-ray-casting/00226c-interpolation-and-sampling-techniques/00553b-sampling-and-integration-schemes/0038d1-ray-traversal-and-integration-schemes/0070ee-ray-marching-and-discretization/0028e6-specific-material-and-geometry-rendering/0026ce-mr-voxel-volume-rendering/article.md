# Mr-Voxel Volume Rendering

Also called: VolumeIntegrator::Li

## Overview
Mr-Voxel Volume Rendering is a direct volume ray casting technique implemented in the `VolumeIntegrator::Li` function, designed to accumulate emitted light and compute scattering contributions from a single light source through a single volume region [S1, unofficial]. It distinguishes itself by combining an accelerated voxel data structure with a specific ray marching integration scheme that explicitly handles shadow rays for direct lighting within the volume, derived from principles in *Physically Based Rendering* [S1, unofficial]. Unlike procedural or fog-based methods that often rely on simplified density fields, this method operates on explicit voxel data and includes Russian Roulette termination for transmittance management [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A primary ray `ray` defined by origin and direction; a scene object `mScene` providing access to volumes, lights, and intersection tests; a step size parameter `mStepSize`.
- **Output:** A `Spectrum` representing the accumulated radiance `Lv` along the ray; the transmittance `T` is updated in place.

**Data Structures:**
- `VolumeIntegrator`: Contains `mStepSize` (float) and accesses `mScene`.
- `mScene`: Provides `getVolumeCount()`, `getVolumes()` (array-like access), `getLightSources()`, and `intersect(Ray, Surface*)`.
- `Volume` object (assumed `volumes[0]`): Provides methods `tau(Ray, float, int)` for optical depth, `Lve(Point)` for emitted light, and `sigma_s(Point)` for scattering coefficient.
- `Light` object (assumed `lights[0]`): Provides `color` (Spectrum).

**Parameters:**
- `mStepSize`: The base step size for ray marching. Typical value: Not given in the sources.
- Transmittance threshold for Russian Roulette: $10^{-3}$ [S1, unofficial].
- Russian Roulette survival probability: $0.5$ [S1, unofficial].

**Algorithm Steps:**
1.  **Calculate Samples:** Determine the number of steps `numSamples` based on the ray segment length $[t_0, t_1]$ and `mStepSize`:
    $$ \text{numSamples} = \left\lfloor \frac{t_1 - t_0}{\text{mStepSize}} \right\rfloor $$
    If `numSamples` is 0, set it to 1 [S1, unofficial].
2.  **Calculate Step Length:** Compute the actual step size `step`:
    $$ \text{step} = \frac{t_1 - t_0}{\text{numSamples}} $$
3.  **Random Offset:** Apply a random offset to the starting parameter $t_0$ to reduce banding:
    $$ t_0 \leftarrow t_0 + \left( \frac{\text{rand()}}{\text{RAND\_MAX}} \right) \times \text{step} $$
    where `rand()` returns a value in $[0, \text{RAND\_MAX}]$ [S1, unofficial].
4.  **Initialize:** Set accumulated radiance $L_v = 0$ and transmittance $T_r = 1$ [S1, unofficial].
5.  **Ray Marching Loop:** Iterate $i$ from 0 to `numSamples`:
    a.  Store previous position $p_{prev}$ and compute current position $p = \text{ray}(t_0)$ [S1, unofficial].
    b.  Create a short ray `tRay` from $p_{prev}$ to $p$ with length `step` [S1, unofficial].
    c.  Compute optical depth (tau) for the step:
        $$ \tau_{\text{step}} = \text{volumes}[0] \to \text{tau}(\text{tRay}, 0.5 \times \text{step}, 0) $$
    d.  Update transmittance:
        $$ T_r \leftarrow T_r \times e^{-\tau_{\text{step}}} $$
    e.  Accumulate emitted light:
        $$ L_v \leftarrow L_v + \text{volumes}[0] \to \text{Lve}(p) $$
    f.  Get scattering coefficient $\sigma_s = \text{volumes}[0] \to \sigma_s(p)$ [S1, unofficial].
    g.  **Russian Roulette:** If $T_r < 10^{-3}$:
        - Generate random number $r \in [0, 1)$.
        - If $r < 0.5$, break the loop [S1, unofficial].
        - Otherwise, scale transmittance: $T_r \leftarrow T_r / 0.5$ [S1, unofficial].
    h.  **Lighting Contribution:** If $\sigma_s$ is not black (zero):
        - Compute light direction $\omega_L$ from $p$ to light position, normalized [S1, unofficial].
        - Create shadow ray `shadRay` from $p$ in direction $\omega_L$ [S1, unofficial].
        - Check if unshadowed:
          $$ \text{unshadowed} = (\neg \text{mScene} \to \text{intersect}(\text{shadRay}, \text{surface})) \lor (\text{surface}.t > \| p - \omega_L \|) $$
          where $\| p - \omega_L \|$ is the distance to the light [S1, unofficial].
        - If unshadowed:
            - Compute light transmittance through volume:
              $$ l_T = e^{-\text{volumes}[0] \to \text{tau}(\text{shadRay}, \text{mStepSize} \times 2, 0)} $$
            - Compute direct lighting contribution:
              $$ L_d = l_T \times \text{lights}[0] \to \text{color} $$
            - Add to accumulated radiance:
              $$ L_v \leftarrow L_v + L_d \times \sigma_s \times T_r $$
        - Increment $t_0$ by `step` [G].

**Pseudocode:**
```python
def MrVoxelVolumeRendering(ray, scene, mStepSize):
    # 1. Calculate number of samples
    t0 = ray.origin_t
    t1 = ray.end_t # Assuming ray segment is defined by t0, t1
    numSamples = int((t1 - t0) / mStepSize)
    if numSamples == 0:
        numSamples = 1

    # 2. Calculate actual step length
    step = (t1 - t0) / numSamples

    # 3. Apply random offset
    t0 += (rand() / RAND_MAX) * step

    # 4. Initialize
    Lv = Spectrum(0, 0, 0)
    Tr = 1.0

    # 5. Ray Marching Loop
    pPrev = ray(t0) # Initial position
    
    for i in range(numSamples):
        p = ray(t0)
        
        # Create short ray for optical depth calculation
        tRay = Ray(pPrev, p - pPrev)
        
        # Compute optical depth
        stepTau = scene.volumes[0].tau(tRay, 0.5 * step, 0)
        
        # Update transmittance
        Tr = Tr * exp(-stepTau)
        
        # Accumulate emitted light
        Lv = Lv + scene.volumes[0].Lve(p)
        
        # Get scattering coefficient
        ss = scene.volumes[0].sigma_s(p)
        
        # Russian Roulette
        if Tr < 1e-3:
            if rand() < 0.5:
                break
            else:
                Tr = Tr / 0.5
        
        # Lighting contribution
        if ss != Spectrum(0, 0, 0):
            # Compute light direction
            lightPos = scene.lights[0].position
            wL = normalize(lightPos - p)
            
            # Shadow ray
            shadRay = Ray(p, wL)
            surface = Surface()
            intersects = scene.intersect(shadRay, surface)
            
            # Check if unshadowed
            distToLight = length(lightPos - p)
            if not intersects or surface.t > distToLight:
                # Compute light transmittance
                lTr = exp(-scene.volumes[0].tau(shadRay, mStepSize * 2, 0))
                
                # Direct lighting
                Ld = lTr * scene.lights[0].color
                
                # Add to accumulated radiance
                Lv = Lv + Ld * ss * Tr
        
        pPrev = p
        t0 += step

    return Lv
```

**Edge Cases and Pitfalls:**
- **Single Volume/Light Assumption:** The implementation assumes a single volume (`volumes[0]`) and a single light source (`lights[0]`). Handling multiple volumes requires aggregators, which is noted as a TODO [S1, unofficial].
- **Zero Samples:** If the ray segment is shorter than `mStepSize`, `numSamples` is forced to 1 to prevent division by zero or infinite loops [S1, unofficial].
- **Precision:** The use of `float` for `mStepSize` and random number generation may introduce quantization artifacts if not handled carefully [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of samples `numSamples`, which is proportional to the ray length divided by `mStepSize`. Each step involves volume queries and potentially a shadow ray intersection test.
- **Memory Complexity:** Constant, $O(1)$, excluding the storage of the voxel data structure itself.
- **Performance:** Performance depends heavily on the efficiency of the `tau` and `intersect` methods. The use of Russian Roulette helps terminate long rays early, reducing average computation time for deep volumes [S1, unofficial].
- **Strengths:** Simple implementation; handles direct lighting within volumes; uses Russian Roulette for stability.
- **Limitations:** Limited to single volume and single light source in the current implementation; no mention of scattering phase functions or multiple scattering [S1, unofficial].

## Background
Mr-Voxel is a combination of an accelerated voxel data structure and volume rendering library, developed as part of a graphics graduate thesis [S1, unofficial]. The lighting equations specific to this volume rendering process are derived or loosely based off the volume rendering sections of *Physically Based Rendering, 2nd edition* by Matt Pharr [S1, unofficial]. The long-term goals include including importance-sampled light caches for all polygonal, implicit and volume objects in a scene [S1, unofficial].

## Sources
[S1] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
