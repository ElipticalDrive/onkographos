# Atmospheric Height Gradient

Also called: Cloud Type Vertical Profile, GetDensityHeightGradientForPoint, GetGradientHeightFactor, Height Density Gradient, Vertical Density Profile Gradient

## Overview
The Atmospheric Height Gradient method computes a vertical density profile (shape factor) for volumetric cloud layers based on altitude and cloud type, creating bell-shaped or plateau-shaped density distributions relative to the cloud layer thickness [S1, unofficial][S2, unofficial]. It serves as the foundational vertical falloff function in procedural cloud parameterization, determining where cloud density rises from zero, peaks, and falls back to zero within a defined vertical slab [S1, unofficial][S2, unofficial]. Unlike sibling methods that focus on spatial noise erosion or raymarching integration, this method isolates the vertical structural envelope, ensuring physically plausible vertical coverage for Stratus, Cumulus, Cumulonimbus, and Cirrus types [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `altitude` (float, altitude in kilometers), `cloud_type` (string or integer identifier), `layer_bounds` (struct containing `bottomAltitudeKm` and `topAltitudeKm`) [S2, unofficial].
*   **Output:** `density_gradient` (float, representing the vertical shape factor) [S2, unofficial].

**Data Structures:**
The method relies on a preset structure `CloudAltitudeLayer` [S2, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class CloudAltitudeLayer:
    bottomAltitudeKm: float  # Lower bound of cloud layer in km
    topAltitudeKm: float     # Upper bound of cloud layer in km
    coverage: float          # Spatial coverage threshold modifier
    densityMultiplier: float # Base density scaling factor
    precipitationFactor: float # Precipitation likelihood factor
```

**Parameters:**
Typical presets for cloud types [S2, unofficial]:
*   **Stratus:** `bottom=1.0`, `top=2.2`, `coverage=0.85`, `densityMultiplier=0.6`, `precipitationFactor=0.1`.
*   **Cumulus:** `bottom=1.5`, `top=4.5`, `coverage=0.45`, `densityMultiplier=1.2`, `precipitationFactor=0.0`.
*   **Cumulonimbus:** `bottom=1.2`, `top=9.0`, `coverage=0.70`, `densityMultiplier=2.5`, `precipitationFactor=0.85`.
*   **Cirrus:** `bottom=7.0`, `top=10.5`, `coverage=0.30`, `densityMultiplier=0.25`, `precipitationFactor=0.0`.

**Algorithm Steps (S2 Approach):**
1.  **Boundary Check:** If `altitude` < `bottomAltitudeKm` or `altitude` > `topAltitudeKm`, return `0.0` [S2, unofficial].
2.  **Normalize Height:** Calculate the normalized height fraction $h$ within the layer:
    $$ h = \frac{\text{altitude} - \text{bottomAltitudeKm}}{\text{topAltitudeKm} - \text{bottomAltitudeKm}} $$
3.  **Type-Specific Profile Calculation:** Apply the shape function based on `cloud_type` [S2, unofficial]:
    *   **Stratus:** Returns a symmetric bell curve with soft edges:
        $$ \text{result} = \sin(h \cdot \pi) \cdot 0.9 $$
    *   **Cumulus:** Returns a profile with flatter bottoms and rounded tops:
        $$ \text{result} = \sin(h^{0.7} \cdot \pi) $$
    *   **Cumulonimbus:** Returns a profile with an anvil flare at the top. If $h > 0.8$, return `1.2`. Otherwise:
        $$ \text{result} = 0.6 + 0.4 \cdot \sin(h \cdot \pi) $$
    *   **Cirrus:** Uses the preset bounds, but the exact shape function is not detailed in the sources.

**Alternative Implementation (S1 Logic):**
Some implementations use a piecewise sinusoidal approach with explicit rise/fall widths [S1, unofficial]:
1.  Define `starttimeup`, `timewidthup`, `starttimedown` based on cloud type [S1, unofficial]:
    *   Stratus: `starttimeup=0.08`, `timewidthup=0.08`, `starttimedown=0.2`.
    *   Cumulus: `starttimeup=0.1`, `timewidthup=0.14`, `starttimedown=0.5`.
    *   Cumulonimbus: `starttimeup=0.10`, `timewidthup=0.2`, `starttimedown=0.7`.
2.  If `height` < `starttimeup`, return `0.0` [S1, unofficial].
3.  If `starttimeup` <= `height` < `starttimeup` + `timewidthup`:
    $$ \text{factor} = \frac{2.0 \cdot \pi}{2.0 \cdot \text{timewidthup}} $$
    $$ \text{density\_gradient} = 0.5 \cdot \sin(\text{factor} \cdot \text{height} - \frac{\pi}{2} - \text{factor} \cdot \text{starttimeup}) + 0.5 $$
4.  If `starttimedown` <= `height` < `starttimedown` + `timewidthup`:
    $$ \text{density\_gradient} = 0.5 \cdot \sin(\text{factor} \cdot \text{height} - \frac{\pi}{2} - \text{factor} \cdot (\text{starttimedown} + \text{timewidthup})) + 0.5 $$
5.  If `starttimeup` + `timewidthup` <= `height` < `starttimedown`, return `1.0` (plateau) [S1, unofficial].
6.  If `height` >= `starttimedown` + `timewidthup`, return `0.0` [S1, unofficial].
7.  Cloud type selection: In some systems, cloud type is derived from a `weather_data.z` value: $<0.1$ is Stratus, $>0.9$ is Cumulonimbus, else Cumulus [S1, unofficial].

**Pseudocode (Unified S2 Approach):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_vertical_profile(altitude_km: float, cloud_type: str) -> float:
    # Presets from [S2, unofficial]
    presets = {
        'stratus': {'bottom': 1.0, 'top': 2.2},
        'cumulus': {'bottom': 1.5, 'top': 4.5},
        'cumulonimbus': {'bottom': 1.2, 'top': 9.0},
        'cirrus': {'bottom': 7.0, 'top': 10.5}
    }
    
    if cloud_type not in presets:
        return 0.0
        
    layer = presets[cloud_type]
    bottom = layer['bottom']
    top = layer['top']
    
    # Boundary check
    if altitude_km < bottom or altitude_km > top:
        return 0.0
        
    # Normalized height fraction
    h = (altitude_km - bottom) / (top - bottom)
    
    # Type-specific shape
    if cloud_type == 'stratus':
        return math.sin(h * math.pi) * 0.9
    elif cloud_type == 'cumulus':
        return math.sin(math.pow(h, 0.7) * math.pi)
    elif cloud_type == 'cumulonimbus':
        if h > 0.8:
            return 1.2  # Anvil flare
        else:
            return 0.6 + 0.4 * math.sin(h * math.pi)
    elif cloud_type == 'cirrus':
        # Cirrus profile not explicitly defined in S2 snippet
        return math.sin(h * math.pi) * 0.9
    else:
        return 0.0
```

**Edge Cases and Pitfalls:**
*   **Precision:** Division by zero if `top` equals `bottom`. Ensure presets have `top > bottom` [S2, unofficial].
*   **Anvil Flare:** Cumulonimbus returns values > 1.0 (1.2) [S2, unofficial].

## Subtopics

### Finite Layer Vertical Envelope
Creates a 3D envelope for layer clouds that does not touch boundaries, using independent low-frequency random height fields for top and bottom surfaces to prevent coherent tilting, and local thickness variation for natural dilution [S3, unofficial]. It calculates local half-height with thickness noise, derives top and bottom surfaces using wobble parameters, and applies smoothstep-based rise/fall factors clipped to $[0, 1]$ [S3, unofficial]. A key pitfall is ensuring thickness noise amplitude is limited so the top surface remains above the bottom surface everywhere [S3, unofficial].

### Height-Based Density Modification
A simpler variant that modifies cloud density by directly increasing it with height using a volume wrangle or shader operation [S4, unofficial]. Used in Houdini-based pipelines to enhance vertical density gradients by increasing density with height [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, as it involves basic arithmetic and trigonometric functions [S2, unofficial].
*   **Memory Complexity:** $O(1)$, requiring only the preset parameters [S2, unofficial].
*   **Strengths:** Computationally cheap, physically plausible vertical distribution, easy to integrate into raymarching or voxel-based renderers [S1, unofficial][S2, unofficial].
*   **When to Use:** When generating the base vertical falloff for volumetric clouds before applying spatial noise or raymarching [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When detailed spatial variation or anvil flare dynamics require more complex 3D noise-based envelopes [S3, unofficial].

## Background
The Atmospheric Height Gradient method is used in procedural cloud parameterization for real-time volumetric cloudscapes [S1, unofficial]. It was formalized in open-source implementations for real-time rendering, such as `realtime-volumetric-cloudscapes` [S1, unofficial] and `volumetric-clouds-wgsl` [S2, unofficial], to provide a standardized way to define vertical cloud profiles for different meteorological types (Stratus, Cumulus, Cumulonimbus, Cirrus) [S1, unofficial][S2, unofficial].

## Sources
[S1] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S2] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S3] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
[S4] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
