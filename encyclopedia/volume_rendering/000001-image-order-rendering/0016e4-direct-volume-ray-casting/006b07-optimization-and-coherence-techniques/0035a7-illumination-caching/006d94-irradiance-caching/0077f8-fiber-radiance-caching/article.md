# Fiber Radiance Caching

Also called: Fiber Radiance Cache, Hair Radiance Cache, Radiance caching for fibers

## Overview
Fiber Radiance Caching accelerates multiple scattering computation in hair assemblies by reusing previously computed scattered radiance values [S1]. Unlike traditional irradiance caching that interpolates across continuous surfaces, this method interpolates strictly along individual fibers because hair consists of discrete strands where surface interpolation is invalid [S1]. The technique reduces expensive photon map lookups per pixel, yielding 1–2 orders of magnitude speedup over Monte Carlo path tracing while preserving accuracy comparable to ground-truth path tracing and photographic references [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Eye ray, hair geometry (fiber ID, parametric position $t$), and a pre-computed photon map [S1].
*   **Output:** Total radiance (direct illumination plus multiple scattered radiance) for the eye ray [S1].

**Data Structures:**
*   **Fiber Radiance Cache:** A hash table keyed by fiber ID, storing per-fiber sample lists [S1]. Only lists for visible fibers in the current image block are created [S1].
*   **Sample:** A tuple $(t, L, r_{\text{lookup}})$, where $t$ is the parametric position along the fiber, $L$ is the computed scattered radiance, and $r_{\text{lookup}}$ is the minimum photon map lookup radius used to compute $L$ [S1].
*   **Photon Map:** Stores photons deposited along particle paths in the hair volume [S1].

**Parameters:**
*   **Reuse Distance:** A fixed fraction of the minimum photon map lookup radius used to compute the cached value [S1]. Typically $0.5$, ensuring lookup volumes of samples used for interpolation overlap by at least a full radius [S1].
*   **NUM_STABS:** The fixed number of directions generated for the cylinder scattering procedure to estimate radiance when cache interpolation fails [S1].
*   **WEIGHT:** A weighting factor used in the photon map lookup measure calculation [S1].
*   **MAX_RADIUS:** The maximum search radius for locating photons in the photon map [S1].

**Algorithm Steps:**
1.  **Intersect:** Trace the eye ray into the scene to identify the intersected hair fiber and the parametric position $t$ along that fiber [S1].
2.  **Direct Illumination:** Compute direct illumination using the hair scattering model [S1].
3.  **Cached Radiance Lookup:** Call `GetCachedRadiance` with the fiber, position $t$, and view direction [S1].
    *   Find neighboring samples on the fiber for position $t$ [S1].
    *   **Case 1: No valid samples found.** Compute radiance directly using `IlluminateHair`, add the sample $(t, \text{radiance}, r_{\text{lookup}})$ to the cache, and return the computed radiance [S1].
    *   **Case 2: At least one sample is present and close enough.** [S1]
        *   **Subcase 2a: Only one sample is present and close enough.** Let the valid sample be `sample0` [S1]. Choose a new sample location $t_{\text{new}}$ farther along the fiber from $t_0$ [S1]. Compute radiance at $t_{\text{new}}$ using `IlluminateHair`, create `sample1` = $(t_{\text{new}}, \text{radiance}, r_{\text{lookup}})$, add it to the cache, and interpolate radiance between `sample0` and `sample1` at position $t$ [S1].
        *   **Subcase 2b: Two or more samples are present and close enough.** Interpolate radiance between the neighboring samples at position $t$ [S1].
4.  **Combine:** Return the sum of direct illumination and the result from `GetCachedRadiance` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Method parameters [S1]
NUM_STABS = 16
MAX_RADIUS = 0.01
WEIGHT = 1.0
REUSE_DISTANCE_FRACTION = 0.5

def RenderEyeRay(ray):
    # Not given in the sources.
    hair, t = IntersectScene(ray)
    singleScatter = GetDirectIllumination(hair, t, ray.dir)
    multipleScatter = GetCachedRadiance(hair, t, ray.dir)
    return singleScatter + multipleScatter

def GetCachedRadiance(hair, t, viewDir):
    sample0, sample1 = FindNeighboringSamplesOnHair(hair, t)
    # Check if at least one sample is present and close enough [S1]
    if sample0 is not None and IsCloseEnough(sample0, t):
        if sample1 is None or not IsCloseEnough(sample1, t):
            # Only one sample is present and close enough [S1]
            valid_sample = sample0
            tnew = ChooseNewSampleLocation(valid_sample, t)
            radiance_new, r_lookup_new = IlluminateHair(hair, tnew, viewDir)
            new_sample = (tnew, radiance_new, r_lookup_new)
            AddSample(hair, new_sample)
            radiance = InterpolateSamples(valid_sample, new_sample, t)
        else:
            # Two or more samples are present and close enough [S1]
            radiance = InterpolateSamples(sample0, sample1, t)
    else:
        # No valid samples found [S1]
        radiance, r_lookup = IlluminateHair(hair, t, viewDir)
        AddSample(hair, (t, radiance, r_lookup))
    return radiance

def IlluminateHair(hair, t, viewDir):
    shadingPoint = hair.position(t)
    reflectedRadiance = 0.0
    min_r_lookup = float('inf')
    for i in range(1, NUM_STABS + 1):
        atten, dir = ChooseScatteredDirection(hair, viewDir)
        inRadiance, r_lookup = PhotonMapLookup(shadingPoint, dir)
        reflectedRadiance += inRadiance * atten / NUM_STABS
        if r_lookup < min_r_lookup:
            min_r_lookup = r_lookup
    return reflectedRadiance, min_r_lookup

def PhotonMapLookup(point, dir):
    photonList, r = LocatePhotons(point, dir, MAX_RADIUS)
    totalPower = sum(photon.power for photon in photonList)
    lookupMeasure = (4.0 / 3.0) * (math.pi ** 2) * (r ** 5) / WEIGHT
    return totalPower / lookupMeasure, r

# Helper definitions (standard operations or comments where sources lack detail)
def IntersectScene(ray):
    # Not given in the sources.
    pass

def GetDirectIllumination(hair, t, viewDir):
    # Not given in the sources.
    pass

def FindNeighboringSamplesOnHair(hair, t):
    # Not given in the sources.
    pass

def IsCloseEnough(sample, t_current):
    # Checks if distance is within the reuse distance threshold [S1]
    # Reuse distance is a fraction of the minimum photon map lookup radius used to compute the cached value [S1]
    return abs(sample[0] - t_current) <= REUSE_DISTANCE_FRACTION * sample[2]

def ChooseNewSampleLocation(sample0, t):
    # Choose a new sample location farther along the fiber from sample0 [S1]
    # Not given in the sources.
    pass

def AddSample(hair, sample):
    # Adds sample to the per-fiber list in the hash table [G]
    hair.sample_list.append(sample)

def InterpolateSamples(sample0, sample1, t):
    # Linear interpolation between sample0 and sample1 at parameter t [G]
    t0, L0, _ = sample0
    t1, L1, _ = sample1
    if t1 == t0: return L0
    return L0 + (L1 - L0) * (t - t0) / (t1 - t0)

def ChooseScatteredDirection(hair, viewDir):
    # Generates a scattered direction and attenuation using the cylinder model [S1]
    # Not given in the sources.
    pass

def LocatePhotons(point, dir, max_radius):
    # Finds photons within max_radius along dir, returns list and effective radius r [G]
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Memory Usage:** The cache can grow large if not managed [S1]. The image is computed in blocks, and the cache is emptied before starting each block to prevent excessive memory usage [S1].
*   **Fiber Twist:** Interpolation assumes that scattered radiance varies smoothly along the fiber [S1]. This holds provided the amount of fiber twist is small over the typical distance of interpolation [S1].
*   **Reuse Distance:** The reuse distance is defined as a fraction of the *minimum* photon map lookup radius used to compute the cached value [S1]. Using a fraction of $0.5$ ensures lookup volumes overlap by at least a full radius [S1].

## Subtopics

### Hair Radiance Computation Pass
This is the rendering pass that utilizes the fiber radiance cache [S1]. It traces eye rays into the hair volume [S1]. At the first intersection, it computes direct illumination [S1]. It then attempts to retrieve scattered radiance from the fiber radiance cache via interpolation [S1]. If interpolation is not possible (no nearby samples), it generates `NUM_STABS` directions according to the cylinder scattering procedure, performs a 5D photon map lookup for each direction, and averages the results weighted by attenuation [S1]. The resulting radiance estimate is added to the cache for future interpolation by nearby calculations on the same fiber [S1].

## Operating characteristics
*   **Performance:** The method is 1–2 orders of magnitude faster than Monte Carlo path tracing, the only method previously available for rendering these scenes correctly [S1].
*   **Efficiency:** The cache performs very well in test cases, reducing the number of photon map lookups per block by 90% or more [S1].
*   **Memory:** Memory usage is controlled by processing the image in blocks and emptying the cache between blocks [S1]. Only lists for visible fibers in the current block are created [S1].
*   **Accuracy:** The method produces results that are accurate and comparable to Monte Carlo path tracing and photographs of light spreading through real hair [S1].
*   **Limitations:** The method assumes that fiber twist is small over the interpolation distance [S1]. It is specifically designed for discrete fiber assemblies where surface interpolation is not applicable [S1].

## Background
Fiber Radiance Caching was introduced in the paper "Simulating multiple scattering in hair using a photon mapping approach" [S1]. It is analogous to an irradiance cache in traditional photon mapping but adapted for discrete fiber assemblies [S1]. The method was validated by comparing its output to Monte Carlo path tracing and photographs of real hair [S1].

## Sources
[S1] Simulating multiple scattering in hair using a photon mapping approach, https://doi.org/10.1145/1141911.1141995, fetched 2026-11-01
