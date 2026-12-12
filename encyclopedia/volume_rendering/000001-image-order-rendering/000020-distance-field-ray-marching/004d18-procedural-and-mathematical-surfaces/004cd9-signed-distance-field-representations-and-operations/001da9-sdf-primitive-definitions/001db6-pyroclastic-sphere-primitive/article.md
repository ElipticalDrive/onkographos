# Pyroclastic Sphere Primitive
## Overview
The Pyroclastic Sphere Primitive is a procedural signed distance field (SDF) primitive that generates organic, turbulent surface topologies by displacing a base sphere's distance function with procedural noise [S1, unofficial]. It solves the problem of creating complex, non-convex shapes with overhangs and disconnected density regions from a simple volumetric primitive, distinguishing itself from standard solid primitives by incorporating noise-driven displacement directly into the distance evaluation [S1, unofficial]. Unlike constructive SDF modeling which combines separate primitives, this method modifies a single primitive's internal distance field [S1, unofficial].

## How it works
**Inputs:**
- World position of the sample point $wsP$ [S1, unofficial].
- World center of the sphere $wsCenter$ [S1, unofficial].
- Sphere radius $radius$ [S1, unofficial].
- Noise function evaluator $fractal$ (typically Fractal Brownian Motion) [S1, unofficial].
- Noise amplitude $amplitude$ [S1, unofficial].
- Noise gamma correction $gamma$ [S1, unofficial].
- 2D displacement flag $displace2D$ (boolean) [S1, unofficial].
- Sample density scale $density$ [S1, unofficial].
- World voxel size $wsVoxelSize$ (for antialiasing) [S1, unofficial].

**Outputs:**
- Sample value $sample.value$ representing the density at $wsP$ [S1, unofficial].

**Data Structures:**
- `RasterizationState`: Contains $wsP$, $wsVoxelSize$ [S1, unofficial].
- `RasterizationSample`: Contains $value$ (float) [S1, unofficial].
- Primitive attributes: $radius$, $fractal$, $gamma$, $amplitude$, $density$, $displace2D$ [S1, unofficial].

**Steps:**
1. **Transform to Local Space:** Convert the world position $wsP$ to the sphere's local coordinate system $lsP$ by subtracting the center and dividing by the radius:
   $$ lsP = \frac{wsP - wsCenter}{radius} $$
2. **Determine Noise Sample Point:** Calculate the point $nsP$ used to sample the noise function. If $displace2D$ is true, project $lsP$ onto the unit sphere surface by normalizing it; otherwise, use $lsP$ directly:
   $$ nsP = \begin{cases} \frac{lsP}{|lsP|} & \text{if } displace2D \\ lsP & \text{otherwise} \end{cases} $$
   Projecting the noise lookup onto the sphere surface ensures displacement is constant along the radial normal, preventing density disconnection from the main body [S1, unofficial].
3. **Evaluate Noise Function:** Evaluate the fractal noise function at $nsP$:
   $$ fractalFunc = fractal.eval(nsP) $$
4. **Apply Gamma and Amplitude:** Apply gamma correction and scale by the amplitude:
   $$ fractalFunc = amplitude \cdot \gamma(fractalFunc) $$
   where $\gamma(x) = x^{1/\gamma}$ [G].
5. **Compute Sphere Distance:** Calculate the signed distance of the base sphere in local space:
   $$ sphereFunc = |lsP| - 1.0 $$
6. **Compute Filter Width:** Determine the antialiasing threshold width based on the voxel size and radius:
   $$ filterWidth = |wsVoxelSize| $$
   $$ thresholdWidth = \frac{filterWidth \cdot 0.5}{radius} $$
7. **Compute Final Pyroclastic Value:** Use a smoothstep-like fitting function to blend the distance and noise, creating a gradual transition:
   $$ pyroValue = \text{fit}(sphereFunc - fractalFunc, -thresholdWidth, thresholdWidth, 1.0, 0.0) $$
   The `fit` function maps values from $[-thresholdWidth, thresholdWidth]$ to $[1.0, 0.0]$, providing antialiased density falloff [S1, unofficial].
8. **Set Sample Density:** Multiply by the base density:
   $$ sample.value = density \cdot pyroValue $$

**Formulas:**
- Base pyroclastic density: $pyroclasticDensity(P) = \max(radius - |P/radius| + |m(P)|, 0)$ where $m(P)$ is the noise function value [S1, unofficial].
- Final density with antialiasing: $density = \text{smoothStep}(pyroclasticDensity, 0, 0.05)$ [S1, unofficial].

**Parameters:**
- `displace2D`: Boolean flag. If true, noise is sampled on the sphere surface (2D displacement), preventing overhangs from disconnecting [S1, unofficial]. Default: Not given in the sources.
- `radius`: Radius of the base sphere. Typical values: Not given in the sources.
- `amplitude`: Scaling factor for the noise displacement. Typical values: Not given in the sources.
- `gamma`: Gamma correction exponent for the noise function. Typical values: Not given in the sources.
- `density`: Base density multiplier. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Overhangs and Disconnection:** Without 2D displacement, noise can create overhangs where parts of the density disconnect from the main body [S1, unofficial]. Use `displace2D=true` to project noise onto the sphere surface, making displacement constant along the normal vector [S1, unofficial].
- **Precision:** Ensure `wsVoxelSize` is non-zero to avoid division by zero in `thresholdWidth` [G].
- **Center Singularity:** Normalizing a zero-length local position $lsP$ causes division by zero; clamp or default to a zero vector when $|lsP| < \epsilon$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_pyroclastic_sample(wsP, wsCenter, radius, fractal_eval, amplitude, gamma, displace2D, density, wsVoxelSize):
    # 1. Transform to local space
    lsP = (wsP - wsCenter) / radius
    
    # 2. Determine noise sample point
    lsP_len = length(lsP)
    if displace2D and lsP_len > 1e-6:
        nsP = lsP / lsP_len
    else:
        nsP = lsP
        
    # 3. Evaluate noise function
    fractalFunc = fractal_eval(nsP)
    
    # 4. Apply gamma and amplitude
    fractalFunc = amplitude * pow(fractalFunc, 1.0 / gamma)
    
    # 5. Compute sphere distance
    sphereFunc = lsP_len - 1.0
    
    # 6. Compute filter width and threshold width
    filterWidth = length(wsVoxelSize)
    thresholdWidth = (filterWidth * 0.5) / radius
    
    # 7. Compute final pyroclastic value using smoothstep-like fitting
    val = sphereFunc - fractalFunc
    if val <= -thresholdWidth:
        pyroValue = 1.0
    elif val >= thresholdWidth:
        pyroValue = 0.0
    else:
        t = (val + thresholdWidth) / (2.0 * thresholdWidth)
        pyroValue = 1.0 - t
        
    # 8. Set sample density
    return density * pyroValue
```

## Subtopics

### [Deforming SDF Sphere with Noise](1759-deforming-sdf-sphere-with-noise.md)
This method defines an implicit surface by displacing the radius of a base sphere using animated procedural noise, creating a time-varying organic shape. It distinguishes itself from static SDF primitives by combining a low-frequency sinusoidal "breathing" modulation with high-frequency fractal Brownian motion (fBM) and sinusoidal products to generate complex surface topology.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Scaling:** Scales linearly with the number of samples [G].
- **Strengths:** By varying the noise parameters (amplitude, scale, gain), and animating the noise offset, it is possible to create a wide range of looks even from such a simple primitive [S1, unofficial].
- **Limitations:** The displacement is applied per-voxel on the distance function itself, which can produce overhangs where parts of the density disconnect from the main body if 2D displacement is disabled [S1, unofficial].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The Pyroclastic Sphere Primitive was introduced in the context of production volume rendering, specifically in the "Production Volume Rendering" seminar materials from the University of Freiburg [S1, unofficial]. It builds on the concept of pyroclastic noise functions, which use distance fields combined with procedural noise to create volcanic or organic textures [S1, unofficial].

## Sources
[S1] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
