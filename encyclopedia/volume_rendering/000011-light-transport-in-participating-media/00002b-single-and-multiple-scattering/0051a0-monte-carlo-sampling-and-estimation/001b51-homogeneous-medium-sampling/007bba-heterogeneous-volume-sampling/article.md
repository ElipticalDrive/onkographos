# Heterogeneous Volume Sampling

Also called: Heterogeneous Volume Sampling with Adaptive Tree Splitting

## Overview
A method for sampling a scattering event within a homogeneous volume segment $[t_0, t_1]$ that possesses anisotropic scattering properties, utilizing component-wise weighted selection to handle heterogeneous extinction coefficients across color channels, followed by direct lighting evaluation [S1, unofficial]. It distinguishes itself from standard homogeneous sampling by explicitly managing the non-linear relationship between distance and the cumulative distribution function (CDF) for small extinction values through adaptive weight refinement, and by integrating direct lighting estimation directly into the sampling loop rather than deferring it to a separate phase [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `prd`: Radiance PRD structure containing `vol.homo_t0`, `vol.homo_t1`, `vol.homo_matid`, `seed`, `depth`, and `attenuation` [S1, unofficial].
*   `_tmax_`: Maximum ray distance to consider [S1, unofficial].
*   `ray_origin`: Origin of the ray [S1, unofficial].
*   `ray_dir`: Direction of the ray [S1, unofficial].
*   `params.cam.eye`: Camera eye position for direct lighting offset [S1, unofficial].

**Outputs:**
*   `result`: Accumulated radiance contribution from the volume interaction [S1, unofficial].
*   `shadowPRD`: Shadow PRD structure passed to the direct lighting estimator, containing the sampled interaction distance and updated state [S1, unofficial].

### Data Structures
*   **VolumeOut**: Structure returned by material evaluation, containing `extinction` (`vec3`), `albedo` (`vec3`), `albedoAmp` (`float`), and `anisotropy` (`float`) [S1, unofficial].
*   **ShadowPRD**: Structure for shadow ray evaluation, containing `seed`, `fog_dt`, `fog_tmax`, `ShadowNormal`, `depth`, `origin`, and `attanuation` [S1, unofficial].

### Algorithm Steps

1.  **Segment Calculation**: Calculate the length of the homogeneous segment $t_{max}$:
    $$ t_{max} = \min(\_tmax\_, \text{vol.homo\_t1}) - \text{vol.homo\_t0} $$ [S1, unofficial]

2.  **Material Evaluation**: Retrieve the volume material properties using a material query for `vol.homo_matid`. Obtain `extinction` ($\sigma_t$), `albedo`, `albedoAmp`, and `anisotropy` ($g$) [S1, unofficial].

3.  **Initial Transmittance and CDF**: Calculate the total transmittance for the segment and the CDF for the segment:
    $$ T = \exp(-\sigma_t \cdot t_{max}) $$
    $$ \text{CDF}_{seg} = 1.0 - T $$ [S1, unofficial]

4.  **Initial Weight Calculation**: Calculate the initial weight vector for component selection. Let $S = \sum \sigma_t$.
    $$ w = \begin{cases} \frac{\sigma_t}{S} & \text{if } S > 10^{-6} \\ (1/3, 1/3, 1/3) & \text{otherwise} \end{cases} $$ [S1, unofficial]

5.  **Preliminary Sample and Weight Refinement**: Perform a preliminary free-path sample to obtain $dt_{prelim}$ for the refinement step:
    $$ x_{rand} = 1.0 - \text{rnd}(\text{seed}) \cdot (1.0 - \text{average}(T)) $$
    $$ dt_{prelim} = \frac{-\ln(x_{rand})}{\text{average}(\sigma_t)} $$ [S1, unofficial]
    Refine weights for each component $i \in \{0, 1, 2\}$ to account for non-linear CDF behavior when extinction is small:
    $$ w_i = \begin{cases} w_i & \text{if } \sigma_{t,i} > 10^{-4} \\ \frac{t_{max} \exp(-\sigma_{t,i} t_{max})}{-dt_{prelim} \exp(-\sigma_{t,i} dt_{prelim}) \sigma_{t,i} + \exp(-\sigma_{t,i} dt_{prelim})} & \text{otherwise} \end{cases} $$ [S1, unofficial]
    Scale weights by extinction:
    $$ w = w \cdot \sigma_t $$ [S1, unofficial]

6.  **Component Selection**: Generate a uniform random number $\xi_1 = \text{rnd}(\text{seed})$. Select the component $K$ based on normalized weights:
    $$ K = \begin{cases} 0 & \text{if } \xi_1 < w_x \\ 1 & \text{if } \xi_1 < w_x + w_y \\ 2 & \text{otherwise} \end{cases} $$ [S1, unofficial]

7.  **Distance Sampling**: Get the extinction $\sigma_K = \sigma_{t,K}$ and CDF $C_K = \text{CDF}_{seg,K}$ for the selected component [S1, unofficial]. Sample the survival CDF:
    $$ \xi_2 = \text{rnd}(\text{seed}) $$
    $$ s = 1.0 - \xi_2 \cdot C_K $$
    $$ dt = \frac{-\ln(s)}{\sigma_K} $$ [S1, unofficial]

8.  **Shadow Ray Initialization**: Calculate the new ray origin for the shadow ray using the start of the volume segment:
    $$ \text{new\_orig} = \text{ray\_origin} + \text{vol.homo\_t0} \cdot \text{ray\_dir} $$ [S1, unofficial]
    Initialize `ShadowPRD`:
    *   `seed` = `seed` $\oplus$ `0x9e3779b9`
    *   `fog_dt` = $dt$
    *   `fog_tmax` = $t_{max}$
    *   `ShadowNormal` = `ray_dir`
    *   `depth` = `prd.depth`
    *   `origin` = `new_orig`
    *   `attanuation` = $(1.0, 1.0, 1.0)$ [S1, unofficial]

9.  **Direct Lighting Evaluation**: Define a BSDF evaluation lambda function `evalBxDF` [S1, unofficial].
    *   Inside `evalBxDF(wi, wo, thisPDF)`:
        *   Calculate PDF for each component $i$ using a second-order Taylor expansion for $\exp(-s)$ when $s < 10^{-4}$:
            $$ s_i = \sigma_{t,i} \cdot dt $$
            $$ \text{pdf}_i = \begin{cases} \sigma_{t,i} (1 - s_i + 0.5 s_i^2) & \text{if } s_i < 10^{-4} \\ \sigma_{t,i} \exp(-s_i) & \text{otherwise} \end{cases} $$ [S1, unofficial]
        *   Normalize PDF by segment CDF:
            $$ \text{pdf}_i = \frac{\text{pdf}_i}{C_{seg,i}} $$ [S1, unofficial]
        *   Calculate total PDF:
            $$ \text{thisPDF} = \text{dot}(\text{pdf}, w) $$ [S1, unofficial]
        *   Evaluate BSDF:
            $$ \text{BSDF} = \text{albedo} \cdot \text{HenyeyGreenstein}(g, wo, wi) \cdot \text{albedoAmp} $$ [S1, unofficial]
    *   Call `DirectLighting` with `shadowPRD`, `new_orig + params.cam.eye`, `ray_dir`, and `evalBxDF` [S1, unofficial].

10. **Result Accumulation**:
    *   Scale shadow PRD radiance by weights:
        $$ \text{shadowPRD.radiance} = \text{shadowPRD.radiance} \cdot w $$ [S1, unofficial]
    *   Add contribution:
        $$ \text{result} += \text{prd.attenuation} \cdot \text{shadowPRD.radiance} \cdot \exp(-\sigma_t \cdot dt) $$ [S1, unofficial]
    *   Update attenuation:
        $$ \text{prd.attenuation} = \text{prd.attenuation} \cdot T $$ [S1, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Callable

class Vec3:
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Vec3(self.x * other, self.y * other, self.z * other)
        return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)
    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return Vec3(self.x / other, self.y / other, self.z / other)
        return Vec3(self.x / other.x, self.y / other.y, self.z / other.z)
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __getitem__(self, idx):
        return [self.x, self.y, self.z][idx]
    def __setitem__(self, idx, val):
        [self.x, self.y, self.z][idx] = val

def dot(a: Vec3, b: Vec3) -> float:
    return a.x * b.x + a.y * b.y + a.z * b.z

def average(v: Vec3) -> float:
    return (v.x + v.y + v.z) / 3.0

def rnd(seed: int) -> float:
    # Standard PRNG placeholder; returns float in [0, 1)
    return (seed * 2654435761) & 0xFFFFFFFF / 0xFFFFFFFF

def exp(x: float) -> float:
    return math.exp(x)

def log(x: float) -> float:
    return math.log(x)

def min(a: float, b: float) -> float:
    return a if a < b else b

class HenyeyGreenstein:
    def __init__(self, g: float):
        self.g = g
    def p(self, wo: Vec3, wi: Vec3) -> float:
        # Simplified phase function evaluation
        return 1.0 / (4.0 * math.pi) * (1.0 - self.g**2) / (1.0 + self.g**2 - 2.0 * self.g * 0.5)**1.5

class ShadowPRD:
    def __init__(self):
        self.seed = 0
        self.fog_dt = 0.0
        self.fog_tmax = 0.0
        self.ShadowNormal = Vec3(0,0,0)
        self.depth = 0
        self.origin = Vec3(0,0,0)
        self.attanuation = Vec3(1.0, 1.0, 1.0)
        self.radiance = Vec3(0.0, 0.0, 0.0)

def DirectLighting(prd: ShadowPRD, origin: Vec3, direction: Vec3, bsdf_func: Callable) -> Vec3:
    # Stub for direct lighting integration
    return Vec3(1.0, 1.0, 1.0)

def heterogeneous_volume_sampling(prd, tmax_input, ray_origin, ray_dir, params):
    # 1. Segment Calculation
    t_max = min(tmax_input, prd.vol.homo_t1) - prd.vol.homo_t0

    # 2. Material Evaluation
    homo_out = get_material_properties(prd.vol.homo_matid)
    extinction = homo_out.extinction
    albedo = homo_out.albedo
    albedo_amp = homo_out.albedoAmp
    anisotropy = homo_out.anisotropy

    seed = prd.seed

    # 3. Initial Transmittance and CDF
    total_transmittance = extinction * t_max
    T = Vec3(exp(-total_transmittance.x), exp(-total_transmittance.y), exp(-total_transmittance.z))
    cdf_seg = Vec3(1.0 - T.x, 1.0 - T.y, 1.0 - T.z)

    # 4. Initial Weight Calculation
    sum_ext = dot(extinction, Vec3(1.0, 1.0, 1.0))
    if sum_ext > 1e-6:
        weight = extinction / sum_ext
    else:
        weight = Vec3(1.0/3.0, 1.0/3.0, 1.0/3.0)

    # 5. Preliminary Sample and Weight Refinement
    x_rand = 1.0 - rnd(seed) * (1.0 - average(T))
    dt_prelim = -log(x_rand) / average(extinction)

    e = extinction
    for i in range(3):
        if e[i] > 1e-4:
            weight[i] = weight[i]
        else:
            num = t_max * exp(-e[i] * t_max)
            den = -dt_prelim * exp(-e[i] * dt_prelim) * e[i] + exp(-e[i] * dt_prelim)
            weight[i] = num / den
    
    weight = weight * extinction

    # 6. Component Selection
    xi1 = rnd(seed)
    if xi1 < weight.x:
        K = 0
    elif xi1 < weight.x + weight.y:
        K = 1
    else:
        K = 2

    sig_K = extinction[K]
    cdf_K = cdf_seg[K]

    # 7. Distance Sampling
    xi2 = rnd(seed)
    sa = 1.0 - xi2 * cdf_K
    dt = -log(sa) / sig_K

    # 8. Shadow Ray Initialization
    new_orig = ray_origin + prd.vol.homo_t0 * ray_dir
    
    shadowPRD = ShadowPRD()
    shadowPRD.seed = seed ^ 0x9e3779b9
    shadowPRD.fog_dt = dt
    shadowPRD.fog_tmax = t_max
    shadowPRD.ShadowNormal = ray_dir
    shadowPRD.depth = prd.depth
    shadowPRD.origin = new_orig
    shadowPRD.attanuation = Vec3(1.0, 1.0, 1.0)

    # 9. Direct Lighting Evaluation
    def evalBxDF(wi, wo):
        pdf = Vec3(1.0, 1.0, 1.0)
        for i in range(3):
            s = extinction[i] * dt
            if s < 1e-4:
                pdf[i] = extinction[i] * (1.0 - s + 0.5 * s * s)
            else:
                pdf[i] = extinction[i] * exp(-s)
        
        pdf = pdf / cdf_seg
        
        thisPDF = dot(pdf, weight)
        
        hg = HenyeyGreenstein(anisotropy)
        bsdf_val = albedo * hg.p(wo, wi) * albedo_amp
        return bsdf_val, thisPDF

    shadowPRD.radiance = DirectLighting(shadowPRD, new_orig + params.cam.eye, ray_dir, evalBxDF)

    # 10. Result Accumulation
    shadowPRD.radiance = shadowPRD.radiance * weight
    result = prd.attenuation * shadowPRD.radiance * Vec3(exp(-extinction.x * dt), exp(-extinction.y * dt), exp(-extinction.z * dt))
    prd.attenuation = prd.attenuation * T
    
    return result
```

### Edge Cases and Pitfalls
*   **Variable Reuse**: The source code reuses the variable `dt` for both the preliminary sample and the final distance sampling; the implementation renames the first to `dt_prelim` to avoid scope collision [S1, unofficial].
*   **Origin Calculation**: The active code path sets the shadow ray origin at the beginning of the volume segment (`vol.homo_t0`), not at the sampled interaction point, which dictates how the direct lighting estimator traverses the medium [S1, unofficial].
*   **Small Extinction Values**: The weight refinement and PDF calculation use a second-order Taylor expansion for $\exp(-s)$ when $s < 10^{-4}$ to prevent numerical instability and division by near-zero values [S1, unofficial].
*   **Zero Sum Extinction**: If the sum of extinction components is near zero, weights are set to uniform $(1/3, 1/3, 1/3)$ to prevent division by zero during normalization [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per volume segment evaluation, assuming constant-time material queries and random number generation [G].
*   **Memory Complexity**: $O(1)$ auxiliary memory, requiring only a few `vec3` and scalar allocations per segment [G].
*   **Strengths**: Handles heterogeneous extinction coefficients across color channels more accurately than uniform sampling by weighting components based on their relative contribution to the CDF [S1, unofficial]. Integrates direct lighting efficiently within the volume sampling loop [S1, unofficial].
*   **Limitations**: Requires material evaluation for every segment [S1, unofficial]. The weight refinement step adds computational overhead due to the preliminary sample and per-component exponential evaluations [S1, unofficial].
*   **When to Use**: When rendering participating media with significant color variation in extinction coefficients and direct lighting is a major component of the illumination [S1, unofficial].
*   **When Not to Use**: For purely homogeneous media with uniform extinction, or when indirect lighting dominates and direct lighting integration is deferred to a separate pass [G].

## Background
This method originates from a pull request to the Zeno renderer repository, specifically commit `c3124d96cf1d106cd4c004c659db47b57a1b08ba` titled "Equiangular sampling & MIS" [S1, unofficial]. It represents an implementation detail within the Zeno project, focusing on enhancing volume lighting through adaptive sampling and direct lighting integration [S1, unofficial].

## Sources
[S1] Equiangular sampling & MIS, https://github.com/zenustech/zeno/pull/2153/commits/c3124d96cf1d106cd4c004c659db47b57a1b08ba, fetched 2026-11-08 (unofficial)
