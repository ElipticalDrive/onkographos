# Cloud Density Sampling

Also called: Base Cloud Density Generation, Low-Frequency Cloud Density, SampleCloudDensity, Schneider's Cloud Noise

## Overview
Cloud Density Sampling generates the base volumetric density of clouds by combining low-frequency 3D noise textures using a weighted sum (Fractal Brownian Motion, FBM) and remapping the result to control cloud shape and coverage [S1, unofficial]. It differs from its siblings by explicitly separating the low-frequency base shape generation from high-frequency detail erosion and atmospheric distortion, utilizing a specific 3D texture channel layout to encode FBM weights directly [S1, unofficial].

## How it works
**Inputs:**
- `samplepoint`: `vec3`, world or texture space coordinate for density evaluation.
- `weather_data`: `vec4`, containing coverage information (typically `r` channel) and other atmospheric parameters.
- `lowFrequencyTexture`: `sampler3D`, precomputed noise texture.
- `highFrequencyTexture`: `sampler3D`, optional high-frequency noise texture.
- `curlNoiseTexture`: `sampler2D` or `sampler3D`, 2D curl noise for distortion.
- `iscCheap`: `bool`, if true, skips high-frequency sampling.
- `wind_direction`: `vec3`, default `(1.0, 0.0, 0.0)`.
- `cloud_speed`: `float`, default `10.0`.
- `cloud_top_offset`: `float`, default `5.0`.
- `Time`: `float`, global time variable.
- `relativeHeight`: `float`, normalized height in the atmosphere (0.0 to 1.0).
- `earthCenter`: `vec3`, center of the planet.
- `ATMOSPHERE_OUTER_RADIUS`: `float`, radius of the atmosphere.
- `THICK_ATMOSPHERE`: `float`, thickness of the atmosphere layer.
- `cone_spread_multiplier`: `float`, for cone tracing variants.
- `noise_kernel`: `array<vec3>`, pre-generated kernel points.

**Outputs:**
- `base_cloud`: `float`, the final cloud density value at the sample point.

**Data Structures:**
The `lowFrequencyTexture` is a 3D texture where channels store specific noise components for FBM calculation:
- Channel `R`: Base noise values [S1, unofficial].
- Channel `G`: Component weighted by 0.625 [S1, unofficial].
- Channel `B`: Component weighted by 0.250 [S1, unofficial].
- Channel `A`: Component weighted by 0.125 [S1, unofficial].

**Steps:**

1.  **Wind Skew:** Adjust the sample point based on wind direction and height [S1, unofficial].
    $$ \mathbf{p}_{skewed} = \mathbf{p} + \text{relativeHeight} \cdot \mathbf{wind\_direction} \cdot \text{cloud\_top\_offset} \cdot 0.005 $$

2.  **Time-based Movement:** Animate the sample point [S1, unofficial].
    $$ \mathbf{p}_{animated} = \mathbf{p}_{skewed} + (\mathbf{wind\_direction} + \text{vec3}(0.0, 1.0, 0.0)) \cdot \text{Time} \cdot \text{cloud\_speed} \cdot 0.001 $$

3.  **Low-Frequency Sampling:** Sample the low-frequency texture [S1, unofficial].
    $$ \mathbf{N}_{low} = \text{SampleLowFrequencyTexture}(\mathbf{p}_{animated}) $$

4.  **Low-Frequency FBM:** Compute the weighted sum of G, B, and A channels [S1, unofficial].
    $$ F_{low} = N_{low}.g \cdot 0.625 + N_{low}.b \cdot 0.250 + N_{low}.a \cdot 0.125 $$

5.  **Base Cloud Remap:** Remap the R channel using the FBM value to create the base cloud shape [S1, unofficial].
    $$ \text{base\_cloud} = \text{Remap}(N_{low}.r, -(1.0 - F_{low}), 1.0, 0.0, 1.0) $$
    Where $\text{Remap}(v, v_{min}, v_{max}, u_{min}, u_{max}) = u_{min} + \frac{v - v_{min}}{v_{max} - v_{min}}(u_{max} - u_{min})$ [S1, unofficial].

6.  **Height Gradient:** Calculate the density height gradient for the point [S1, unofficial].
    $$ \text{density\_height\_gradient} = \text{GetDensityHeightGradientForPoint}(\mathbf{p}_{animated}, \text{weather\_data}, \text{relativeHeight}) $$

7.  **Apply Height Gradient:** Modulate base cloud by height [S1, unofficial].
    $$ \text{base\_cloud} = \text{base\_cloud} \cdot \text{density\_height\_gradient} $$

8.  **Coverage Mask:** Apply global cloud coverage [S1, unofficial].
    $$ \text{cloud\_coverage} = \text{weather\_data}.r $$
    $$ \text{base\_cloud\_with\_coverage} = \text{Remap}(\text{base\_cloud}, \text{cloud\_coverage}, 1.0, 0.0, 1.0) $$

9.  **Clamp and Enhance:** Clamp the result and enhance aesthetics [S1, unofficial].
    $$ \text{base\_cloud\_with\_coverage} = \text{clamp}(\text{base\_cloud\_with\_coverage}, 0.0, 1.0) $$
    $$ \text{base\_cloud\_with\_coverage} = \text{base\_cloud\_with\_coverage} \cdot \text{cloud\_coverage} \cdot 4.0 $$

10. **High-Frequency Details (if !iscCheap):** [S1, unofficial]
    a.  **Curl Noise Displacement:**
        $$ \mathbf{N}_{curl} = \text{SampleCurlNoiseTexture}(\mathbf{p}_{animated}.xy) $$
        $$ \mathbf{p}_{displaced}.xy = \mathbf{p}_{animated}.xy + \mathbf{N}_{curl}.xy \cdot (1.0 - \text{relativeHeight}) $$
        $$ \mathbf{p}_{displaced}.z = \mathbf{p}_{animated}.z $$
    b.  **High-Frequency Sampling:**
        $$ \mathbf{N}_{high} = \text{SampleHighFrequencyTexture}(\mathbf{p}_{displaced} \cdot 0.1) $$
    c.  **High-Frequency FBM:**
        $$ F_{high} = N_{high}.r \cdot 0.625 + N_{high}.g \cdot 0.250 + N_{high}.b \cdot 0.125 $$
    d.  **Noise Modifier:**
        $$ \text{high\_freq\_noise\_modifier} = \text{mix}(F_{high}, 1.0 - F_{high}, \text{clamp}(\text{relativeHeight} \cdot 10.0, 0.0, 1.0)) $$
    e.  **Erosion:**
        $$ \text{base\_cloud\_with\_coverage} = \text{clamp}(\text{base\_cloud\_with\_coverage}, 0.2 \cdot \text{high\_freq\_noise\_modifier}, 1.0) $$
        $$ \text{final\_cloud} = \text{Remap}(\text{base\_cloud\_with\_coverage}, 0.2 \cdot \text{high\_freq\_noise\_modifier}, 1.0, 0.0, 1.0) $$

11. **Return:** Return `final_cloud` (or `base_cloud_with_coverage` if `iscCheap` is true) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SampleCloudDensity(samplepoint, weather_data, ischeap, wind_direction, cloud_speed, cloud_top_offset, Time, relativeHeight, earthCenter, ATMOSPHERE_OUTER_RADIUS, THICK_ATMOSPHERE):
    # Step 1: Wind Skew
    p = samplepoint + relativeHeight * wind_direction * cloud_top_offset * 0.005
    
    # Step 2: Time-based Movement
    p = p + (wind_direction + vec3(0.0, 1.0, 0.0)) * Time * cloud_speed * 0.001
    
    # Step 3: Low-Frequency Sampling
    low_frequency_noises = SampleLowFrequencyTexture(p)
    
    # Step 4: Low-Frequency FBM
    low_freq_FBM = low_frequency_noises.g * 0.625 + low_frequency_noises.b * 0.250 + low_frequency_noises.a * 0.125
    
    # Step 5: Base Cloud Remap
    base_cloud = Remap(low_frequency_noises.r, -(1.0 - low_freq_FBM), 1.0, 0.0, 1.0)
    
    # Step 6: Height Gradient
    density_height_gradient = GetDensityHeightGradientForPoint(p, weather_data, relativeHeight)
    
    # Step 7: Apply Height Gradient
    base_cloud = base_cloud * density_height_gradient
    
    # Step 8: Coverage Mask
    cloud_coverage = weather_data.r
    base_cloud_with_coverage = Remap(base_cloud, cloud_coverage, 1.0, 0.0, 1.0)
    
    # Step 9: Clamp and Enhance
    base_cloud_with_coverage = clamp(base_cloud_with_coverage, 0.0, 1.0)
    base_cloud_with_coverage = base_cloud_with_coverage * cloud_coverage * 4.0
    
    # Step 10: High-Frequency Details (if !iscCheap)
    if not ischeap and base_cloud_with_coverage > 0.0:
        # Curl Noise Displacement
        curl_noise = SampleCurlNoiseTexture(p.xy)
        displaced_uv = p.xy + curl_noise.xy * (1.0 - relativeHeight)
        
        # High-Frequency Sampling
        high_frequency_noises = SampleHighFrequencyTexture(vec3(displaced_uv, p.z) * 0.1)
        
        # High-Frequency FBM
        high_freq_FBM = high_frequency_noises.r * 0.625 + high_frequency_noises.g * 0.250 + high_frequency_noises.b * 0.125
        
        # Noise Modifier
        height_factor = clamp(relativeHeight * 10.0, 0.0, 1.0)
        high_freq_noise_modifier = mix(high_freq_FBM, 1.0 - high_freq_FBM, height_factor)
        
        # Erosion
        base_cloud_with_coverage = clamp(base_cloud_with_coverage, 0.2 * high_freq_noise_modifier, 1.0)
        final_cloud = Remap(base_cloud_with_coverage, 0.2 * high_freq_noise_modifier, 1.0, 0.0, 1.0)
        return final_cloud
    else:
        return base_cloud_with_coverage

def SampleLowFrequencyTexture(p):
    # Standard 3D texture lookup returning a vec4
    return lowFrequencyTexture.sample(p)

def GetDensityHeightGradientForPoint(p, weather_data, relativeHeight):
    # Returns the density height gradient scalar for the point
    return weather_data.height_gradient

def SampleCurlNoiseTexture(p):
    # Standard 2D texture lookup returning a vec2
    return curlNoiseTexture.sample(p)

def SampleHighFrequencyTexture(p):
    # Standard 3D texture lookup returning a vec4
    return highFrequencyTexture.sample(p)

def Remap(v, v_min, v_max, u_min, u_max):
    return u_min + (v - v_min) / (v_max - v_min) * (u_max - u_min)
```

## Subtopics

### [Procedural 3D Worley-Perlin Fractal Noise Density](5267-procedural-3d-worley-perlin-fractal-noise-density.md)
Generates billowy cloud shapes by synthesizing cloud density $\rho(\mathbf{x})$ procedurally using inverted Worley fractal Brownian motion (FBM), vertical gradient attenuation, and coverage thresholding. It differs from standard Perlin-based cloud noise by using the distance-to-nearest-cell metric of Worley noise, inverted to create bright, puffy "billowy" structures characteristic of cumulus clouds, rather than the smooth, turbulent gradients of Perlin noise. Choose this when aiming for realistic cumulus billows. See [Procedural 3D Worley-Perlin Fractal Noise Density](5267-procedural-3d-worley-perlin-fractal-noise-density.md).

### [Full Cloud Density Function](5875-full-cloud-density-function.md)
The Full Cloud Density Function is a procedural volume sampling method that synthesizes cloud density by combining a vertical atmospheric profile, a global horizontal coverage mask, and multi-scale noise functions. It provides a comprehensive single-function approach to density evaluation. See [Full Cloud Density Function](5875-full-cloud-density-function.md).

### [Cloud Texturing with Contour Surfaces](22573-cloud-texturing-with-contour-surfaces.md)
This method renders cloud density variables as contour surfaces with transparency, using a 3D volume texture function to determine color and opacity, allowing partial cloud cover detail within a single grid element. It differs from direct volume rendering by providing a more faithful representation of the cloud density variable's meaning (percent cloud cover) by creating transparency where the texture function is below a threshold. See [Cloud Texturing with Contour Surfaces](22573-cloud-texturing-with-contour-surfaces.md).

### Cone Tracing Cloud Sampling
Samples cloud density along a cone by iterating through a pre-generated noise kernel, transforming positions to weather map coordinates, and summing densities [S1, unofficial]. It initializes `density_along_cone = 0.0`, loops `i` from 0 to 5, calculates `lightpos = posInAtm + (cone_spread_multiplier * noise_kernel[i] * float(i))`, gets weather map coordinates via `GetRelativePointToWeatherMap(lightpos, rayOrigin, earthCenter, ATMOSPHERE_OUTER_RADIUS)`, samples weather data, gets `relativeHeight = GetRelativeHeightInAtmosphere(lightpos, earthCenter)`, computes atmosphere position `p = GetPositionInAtmosphere(lightpos, earthCenter, THICK_ATMOSPHERE) * 0.5`, and accumulates density via `density_along_cone += SampleCloudDensity(p, weather_data, relativeHeight, false)` [S1, unofficial].

### Two-Level Cloud Modeling
A procedural method to generate volumetric cloud shapes using two levels of detail: a low-frequency base shape and high-frequency detail/distortion, driven by a weather system or custom textures [S2, unofficial]. It uses a two-level detail approach (base shape + detail) rather than a single monolithic noise function, allowing for distinct control over low-frequency form and high-frequency turbulence [S2, unofficial]. Steps include: 1. Sample 3DTexture1 and multiply by a height signal to build the low-resolution cloud base [S2, unofficial]. 2. Erode the result, multiply by a coverage signal (range 0 to 1), and reduce density at the base of the cloud to create whispy bottoms [S2, unofficial]. 3. Sample 3DTexture2 and use it to erode the base cloud at its edges [S2, unofficial]. 4. Distort 3DTexture2 using 2D curl noise to simulate atmospheric turbulence swirly distortions [S2, unofficial]. Pitfalls include inverting the Worley noise before using it for erosion to achieve whispy shapes at the base of clouds [S2, unofficial].

## Operating characteristics
Time and memory complexity are not given in the sources. High-frequency sampling can be skipped for distant clouds or lower quality settings (`iscCheap`) [S1, unofficial]. Measured performance is not given in the sources.

## Background
The method is used in real-time volumetric cloud rendering pipelines, often driven by weather systems or custom textures, and animated by wind direction [S1, unofficial][S2, unofficial].

## Sources
[S1] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S2] The Real-time Volumetric Cloudscapes of Horizon, https://advances.realtimerendering.com/s2015/The%20Real-time%20Volumetric%20Cloudscapes%20of%20Horizon%20-%20Zero%20Dawn%20-%20ARTR.pdf, fetched 2026-10-29 (unofficial)
