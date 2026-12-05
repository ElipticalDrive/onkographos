# Low-Albedo Illumination Model for Gases
## Overview
The Low-Albedo Illumination Model for Gases is a rendering technique for visualizing three-dimensional gaseous volumes in Computational Fluid Dynamics (CFD) visualization [S1, unofficial]. It addresses the problem of making subtle density variations visible in low-scattering media by increasing contrast and accurately displaying shadows cast by the gas [S1, unofficial]. It is distinguished from its parent, the [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md), by its specific application to low-albedo scenarios and its integration of a fast, table-based volume shadowing technique [S1, unofficial]. It operates alongside sibling models such as the [Schlick Approximation](1442-schlick-approximation.md), [Multiple Octaves Phase Function](4939-multiple-octaves-phase-function.md), [HG-Draine Blend Mie Approximation](10011-hg-draine-blend-mie-approximation.md), [Jendersie-d’Eon Phase Function](10716-jendersie-d-eon-phase-function.md), and [Exponential Phase Function](18395-exponential-phase-function.md).
## How it works
The method computes the illumination of a gas element based on incident light and a phase function derived from Henyey-Greenstein functions [S1, unofficial].
**Inputs and Outputs:**
- Input: Incident light intensity ($I_0$), phase function value $p(\theta)$.
- Output: Reflected light intensity ($I$).
**Data Structures:**
Not given in the sources.
**Steps:**
1. Determine the angle $\theta$ between the direction to the light source and the direction to the eye [S1, unofficial].
2. Evaluate the phase function $p(\theta)$, which is based on a summation of Henyey-Greenstein functions [S1, unofficial].
3. Compute the reflected light intensity using the illumination model formula:
   $$ I = I_0 \cdot p(\theta) $$
   where $I$ is the amount of light reflected from the element, $I_0$ is the incident light, and $p(\theta)$ characterizes the total brightness of a particle as a function of the angle between the light and the eye [S1, unofficial].
**Formulas:**
- Illumination Model: $I = I_0 \cdot p(\theta)$ [S1, unofficial].
**Parameters:**
- $\theta$: Angle between light and eye direction.
- $p(\theta)$: Phase function value derived from a summation of Henyey-Greenstein functions [S1, unofficial].
**Edge Cases and Pitfalls:**
- The model relies on a fast, accurate table-based volume shadowing technique to increase visual realism, but its implementation details are not provided in the sources [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_albedo_illumination(I0, phase_function_value):
    """
    Computes the reflected light intensity for a gas element.
    
    Args:
        I0 (float): Incident light intensity.
        phase_function_value (float): The value of the phase function p(theta)
                                      based on the summation of Henyey-Greenstein functions.
    
    Returns:
        float: The amount of light reflected from the element.
    """
    I = I0 * phase_function_value
    return I
```
## Subtopics

### Anisotropic Albedo Calculation
A formula to calculate albedo from reflectance ($r$) and anisotropy parameter ($g$), considering anisotropic phase functions [S2, unofficial]. It is used when deriving scattering coefficients from a target reflectance in anisotropic media [S2, unofficial]. To compute it:
1. Compute intermediate variable $s$ using reflectance $r$:
   $$ s = 4.09712 + 4.20863 \cdot r - \sqrt{9.59271 + r \cdot (41.6808 + 17.7126 \cdot r)} $$
2. Compute $s^2$:
   $$ s2 = s \cdot s $$
3. Calculate albedo:
   $$ \text{albedo} = \frac{1.0 - s2}{1.0 - g \cdot s2} $$
Parameters: $r$ is the input reflectance value, $g$ is the input anisotropy parameter [S2, unofficial].

## Operating characteristics
- **Strengths:** Allows contrast in density changes to be increased; accurately displays three-dimensional gases and the shadows they cast [S1, unofficial].
- **Limitations:** The specific implementation details of the phase function summation and the shadowing table are not provided, limiting direct implementation without further research [S1, unofficial].
- **When to use:** For rendering gaseous volumes where low albedo (low scattering) is a characteristic and realistic shadowing is required [S1, unofficial].
## Background
The Low-Albedo Illumination Model for Gases was described in the context of volume rendering methods for Computational Fluid Dynamics (CFD) visualization [S1, unofficial]. It utilizes a phase function based on the summation of Henyey-Greenstein functions [S1, unofficial]. The approach is noted for its ability to accurately display 3D gases and their shadows, comparing favorably to traditional volumetric rendering techniques in terms of visual realism [S1, unofficial].
## Sources
[S1] PDF Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
[S2] 2018 年, ナウでヤングな path tracing based subsurface scattering を実装する, https://qiita.com/syoyo/items/a5469f9e399f80fc62df, fetched 2026-10-27 (unofficial)
