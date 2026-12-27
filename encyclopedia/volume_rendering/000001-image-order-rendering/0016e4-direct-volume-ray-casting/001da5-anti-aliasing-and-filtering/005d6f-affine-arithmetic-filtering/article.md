# Affine Arithmetic Filtering

Also called: Affine Arithmetic for Shader Averaging, Heidrich et al. filtering

## Overview
Affine Arithmetic Filtering is a method to obtain an average value of a procedural shader with an error bound over a finite area using affine arithmetic [S1, S2]. It operates analytically on the shader's input domain to propagate spatial uncertainty, rather than post-processing rendered image buffers or relying solely on statistical approximations [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A procedural shader function $f(\mathbf{x})$ evaluating at coordinate $\mathbf{x}$, and a finite spatial footprint (e.g., pixel area) over which to average [G].
*   **Output:** The filtered average value and an error bound $\delta$ representing the maximum deviation over the footprint [S1, S2].

**Data Structures:**
Values are represented as affine forms [G]. An affine form $\hat{x}$ is defined as:
$$ \hat{x} = x_0 + \sum_{i=1}^{n} x_i \epsilon_i $$
where $x_0$ is the central value, $x_i$ are perturbation coefficients, and $\epsilon_i$ are independent noise symbols bounded in $[-1, 1]$ [G].

**Steps:**
1.  Represent the spatial footprint coordinates as affine forms centered on the footprint midpoint, with perturbation magnitudes equal to half the footprint dimensions [G].
2.  Evaluate the procedural shader using affine arithmetic operations, propagating the footprint uncertainty through the shader's mathematical functions [G].
3.  Extract the central term $x_0$ of the resulting affine form as the average shader value over the area [G].
4.  Calculate the error bound $\delta$ as the sum of the absolute values of all perturbation coefficients in the output affine form [G].
5.  Note that computing the loss in noise variance due to filtering requires an available analytical expression for the noise variance [S1, S2].

**Formulas:**
The error bound $\delta$ bounds the output variation over the footprint: $\delta = \sum_{i=1}^{n} |x_i|$ [G]. The central value $x_0$ represents the mean response [G]. Calculating the variance loss $\Delta \sigma^2$ requires the analytical noise variance model $\sigma^2(\mathbf{x})$ [S1, S2].

**Parameters:**
*   **Noise Variance Model:** Requires an analytical expression of the noise variance to quantify filtering loss [S1, S2]. Not given in the sources for general shaders.

**Edge Cases and Pitfalls:**
*   **Symbol Growth:** The number of perturbation coefficients $n$ increases with shader complexity, raising computational cost [G].
*   **Analytical Variance:** The method's variance analysis is only feasible when an analytical expression is available for the specific procedural noise function [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class AffineForm:
    def __init__(self, center, perturbations):
        self.center = center
        self.perturbations = list(perturbations)

    def __add__(self, other):
        if isinstance(other, AffineForm):
            return AffineForm(self.center + other.center, self.perturbations + other.perturbations)
        return AffineForm(self.center + other, self.perturbations)

    def __mul__(self, other):
        if isinstance(other, AffineForm):
            new_center = self.center * other.center
            new_pert = [other.center * e for e in self.perturbations] + [self.center * e for e in other.perturbations]
            return AffineForm(new_center, new_pert)
        return AffineForm(self.center * other, [p * other for p in self.perturbations])

def affine_arithmetic_filtering(shader_func, footprint_center, footprint_size):
    # Represent footprint as affine forms for spatial coordinates [G]
    eps_x = AffineForm(0.0, [1.0])
    eps_y = AffineForm(0.0, [1.0])
    input_x = AffineForm(footprint_center[0], [footprint_size[0] * 0.5 * eps_x.perturbations[0]])
    input_y = AffineForm(footprint_center[1], [footprint_size[1] * 0.5 * eps_y.perturbations[0]])
    
    # Evaluate shader using affine arithmetic operations [G]
    output_affine = shader_func(input_x, input_y)
    
    # Extract central value as the average [G]
    average_value = output_affine.center
    
    # Calculate error bound as sum of absolute perturbations [G]
    error_bound = sum(abs(p) for p in output_affine.perturbations)
    
    return average_value, error_bound
```

## Subtopics

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Likely scales with the number of perturbation symbols and shader operation count [G].
*   **Memory Complexity:** Not given in the sources. Scales linearly with the number of perturbation symbols [G].
*   **Strengths:** Provides a rigorous error bound for procedural shader averaging over a finite area [S1, S2].
*   **Limitations:** Requires an analytical expression of the noise variance to compute filtering loss [S1, S2]. Perturbation vectors grow with shader complexity [G].
*   **When to use:** When a rigorous error bound for procedural shader averaging is required and analytical noise variance expressions are available [S1, S2].
*   **When not to use:** When analytical variance expressions are unavailable [S1, S2].

## Background
Affine Arithmetic Filtering was presented by Heidrich et al. in 1998 [S1, S2]. It was developed as part of broader investigations into filtering procedural textures [S1, S2].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
