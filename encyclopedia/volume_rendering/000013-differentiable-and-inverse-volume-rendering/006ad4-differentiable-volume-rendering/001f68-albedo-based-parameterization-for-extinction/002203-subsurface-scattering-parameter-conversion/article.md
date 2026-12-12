# Subsurface Scattering Parameter Conversion

Also called: Chiang et al. 2016 remap, Chiang et al. conversion, KdSubsurfaceMaterial, Random Walk Subsurface Scattering Remap, SubsurfaceFromDiffuse, albedo to scattering coefficients conversion

## Overview
This method converts artistic subsurface scattering parameters—specifically visual albedo (diffuse color) and scattering distance—into physical macroscopic attenuation ($\sigma_t$) and scattering ($\sigma_s$) coefficients for a homogeneous medium [S1, S2, unofficial]. It solves the problem that visual appearance (albedo) does not map linearly to physical scattering coefficients, which are non-intuitive for artists [S1, unofficial]. It builds on [Albedo-based Parameterization for Extinction](2015-albedo-based-parameterization-for-extinction.md) by providing the specific numerical conversion required to instantiate the albedo/distance parameterization in a path tracer [S1, S2, unofficial].

## How it works
**Inputs:**
- $A$: Input albedo value (diffuse color intensity), typically a scalar or vector [S1, S2, unofficial].
- $d$: Input scattering distance parameter [S1, S2, unofficial].

**Outputs:**
- $\sigma_t$: Output attenuation (extinction) coefficient [S1, S2, unofficial].
- $\sigma_s$: Output scattering coefficient [S1, S2, unofficial].
- $\sigma_a$: Output absorption coefficient, derived as $\sigma_t - \sigma_s$ [S2, unofficial].

**Data Structures:**
No complex data structures are required [S1, S2, unofficial]. The method uses scalar or vector arithmetic [S2, unofficial]. If $A$ is a vector (RGB), the operations are applied component-wise [S2, unofficial].

**Steps:**
1. Compute the intermediate variable $a$ (representing the effective albedo/scattering ratio) from $A$ using a cubic polynomial inside an exponential:
   $$ a = 1.0 - \exp(A \cdot (-5.09406 + A \cdot (2.61188 - A \cdot 4.31805))) $$
   [S1, S2, unofficial]. Note: [S2, unofficial] writes this as $\alpha = 1 - \exp(-5.09406 A + 2.61188 A^2 - 4.31805 A^3)$, which is algebraically equivalent.

2. Compute the intermediate variable $s$ (a scaling factor for distance) from $A$:
   $$ s = 1.9 - A + 3.5 \cdot (A - 0.8)^2 $$
   [S1, S2, unofficial].

3. Calculate the attenuation coefficient $\sigma_t$:
   $$ \sigma_t = \frac{1.0}{\max(d \cdot s, 10^{-16})} $$
   [S1, S2, unofficial]. The maximum function prevents division by zero if $d \cdot s$ is zero or negative due to precision errors [S1, unofficial].

4. Calculate the scattering coefficient $\sigma_s$:
   $$ \sigma_s = \sigma_t \cdot a $$
   [S1, S2, unofficial].

5. Calculate the absorption coefficient $\sigma_a$ (if needed for the renderer):
   $$ \sigma_a = \sigma_t - \sigma_s $$
   [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def subsurface_scattering_parameter_conversion(A: float, d: float) -> tuple[float, float]:
    """
    Convert albedo A and scattering distance d to sigma_t and sigma_s.
    
    Args:
        A: Albedo value (scalar or component-wise vector).
        d: Scattering distance.
        
    Returns:
        (sigma_t, sigma_s)
    """
    # Step 1: Compute intermediate 'a'
    # Formula: a = 1.0 - exp(A * (-5.09406 + A * (2.61188 - A * 4.31805)))
    poly_a = -5.09406 + A * (2.61188 - A * 4.31805)
    a = 1.0 - math.exp(A * poly_a)
    
    # Step 2: Compute intermediate 's'
    # Formula: s = 1.9 - A + 3.5 * (A - 0.8)^2
    s = 1.9 - A + 3.5 * ((A - 0.8) ** 2)
    
    # Step 3: Compute sigma_t
    # Formula: sigma_t = 1.0 / max(d * s, 1e-16)
    denominator = d * s
    if denominator < 1e-16:
        denominator = 1e-16
    sigma_t = 1.0 / denominator
    
    # Step 4: Compute sigma_s
    # Formula: sigma_s = sigma_t * a
    sigma_s = sigma_t * a
    
    return sigma_t, sigma_s
```

**Parameters:**
- $A$: Albedo. Typical range is not given in the sources.
- $d$: Scattering distance. Typical range is not given in the sources.
- Coefficients: $-5.09406, 2.61188, -4.31805$ for $a$; $1.9, 3.5, 0.8$ for $s$ [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $d \cdot s$ is zero, the denominator becomes zero [S1, unofficial]. The implementation must clamp the denominator to a small positive value (e.g., $10^{-16}$) [S1, unofficial].
- **Vector vs Scalar:** If $A$ is a vector (RGB), the formulas are applied per-channel [S2, unofficial]. This can lead to different $\sigma_t$ and $\sigma_s$ for each color channel, which is physically correct for colored subsurface scattering but requires the renderer to support per-channel coefficients [S2, unofficial].

## Subtopics

### Numerical Albedo Inversion
A two-stage curve fitting process to invert the mapping from scattering albedo and anisotropy to surface color, enabling artist control over surface color in the path traced model [S4, unofficial]. It differs from the forward conversion above by solving for albedo $\alpha$ given a target surface color $x$ and anisotropy $g$ [S4, unofficial]. It uses a linear blend of two arctan functions: $\alpha(x) = (1 - x^{0.25}) \cdot A \tan^{-1}(Bx)^C + x^{0.25} \cdot D \tan^{-1}(Ex)^F$ [S4, unofficial]. The coefficients $A, C, D, F$ are polynomials of $g$, and $B, E$ are exponential-of-polynomials of $g$ [S4, unofficial]. This is used when the artist specifies a desired surface color and the system must find the corresponding scattering parameters [S4, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per voxel/pixel [S1, S2, unofficial]. The method involves a fixed number of arithmetic operations (polynomials, exponential, division) [S1, S2, unofficial].
- Memory: $O(1)$ [S1, S2, unofficial]. No lookup tables or large data structures are required for the basic Chiang et al. conversion [S1, S2, unofficial]. The Numerical Albedo Inversion variant requires storing polynomial coefficients for $A, B, C, D, E, F$ as functions of $g$ [S4, unofficial].

**Measured Performance:**
- Not given in the sources. The method is a simple analytical conversion, so performance is dominated by the subsequent path tracing simulation [S1, S2, unofficial].

**Scaling:**
- The method scales linearly with the number of samples/voxels, as each is converted independently [S1, S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Intuitive parameterization for artists [S1, S3, unofficial]. Decouples color from density [S1, unofficial]. Based on fitting from Monte Carlo simulations [S1, unofficial].
- **Limitations:** The conversion is based on fitting from Monte Carlo simulations for a homogeneous medium [S1, S2, unofficial]. The Numerical Albedo Inversion variant is more complex to implement and requires pre-computed coefficients [S4, unofficial].

**When to Use:**
- Use when artists need to specify subsurface scattering by color and distance [S1, S2, unofficial].

**When Not to Use:**
- Do not use if the medium is highly heterogeneous and requires per-voxel physical coefficients derived from other measurements [S1, S2, unofficial].

## Background
The method originates from "Practical and Controllable Subsurface Scattering for Production Path Tracing" by Matt Jen-Yuan Chiang, Peter Kutz, and Brent Burley, SIGGRAPH 2016 [S1, S4, unofficial]. It was implemented in the Cycles renderer (Blender) to allow artists to control subsurface scattering via albedo and distance [S1, unofficial]. The conversion is based on fitting from Monte Carlo simulations [S1, unofficial]. The Numerical Albedo Inversion variant was developed by Pixar for their path traced subsurface scattering model, extending the conversion to include anisotropy $g$ [S4, unofficial]. The method is used in production renderers like Cycles and pbrt (via `KdSubsurfaceMaterial`) to provide intuitive parameterization [S1, S3, unofficial].

## Sources
[S1] 2018 年, ナウでヤングな path tracing based subsurface scattering を実装する, https://qiita.com/syoyo/items/a5469f9e399f80fc62df, fetched 2026-10-27 (unofficial)
[S2] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S3] Physically Based Rendering：体积散射 - YangWC's Blog, https://yangwc.com/2020/04/19/VolumeScattering/, fetched 2026-10-30 (unofficial)
[S4] Path Traced Subsurface Scattering Model, https://www.scribd.com/document/965284472/Pixar-Path-Traced-SSS-Paper, fetched 2026-10-29 (unofficial)
