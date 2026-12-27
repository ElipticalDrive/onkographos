# Gaussian Fiber Distribution
## Overview
The Gaussian Fiber Distribution is a microflake normal distribution function (NDF) used within the Microflake Model to statistically describe the orientation of microflakes in anisotropic participating media [S1]. It was introduced by Zhao et al. [ZJMB11] as a more efficient alternative to the original implementation of Jakob et al. [JAM* 10] [S1]. Unlike later models, it does not provide a closed-form expression for the attenuation coefficient, relying instead on an efficient approximation [S1].

## How it works
**Inputs and outputs:** The method takes the mean microflake normal direction $\mathbf{v}$ (unit vector), the sharpness parameter $n$ (scalar), and the evaluation direction $\omega$ (unit vector) as inputs [G]. It outputs the distribution value $D(\omega)$ and sampled visible normal directions [G].
**Data structures:** The distribution is defined by a scalar function $D(\omega)$; sampling requires storing $\mathbf{v}$ and $n$ [G].
**Numbered steps:**
1. Evaluate the distribution at direction $\omega$ using the distribution formula [S1].
2. Approximate the attenuation coefficient $\sigma_t$ using the method from Jakob [S1].
3. Sample the distribution of visible normals using a rejection algorithm based on sampling a normal distribution [S1].
**Formulas:** The exact mathematical formula for the Gaussian Fiber Distribution is not provided in the sources [S1]; the sources only provide formulas for the sibling Power of Sine/Cosine distributions [S1].
**Parameters:** The method is parameterized by the mean normal $\mathbf{v}$ and sharpness $n$ [G]. Typical values are not given in the sources.
**Edge cases and pitfalls:** The rejection sampling algorithm for visible normals is inefficient in some configurations [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_distribution(v, n, omega):
    # The exact functional form for the Gaussian Fiber Distribution is not provided in the sources [S1].
    # Not given in the sources.
    pass

def compute_attenuation_coefficient(v, n):
    # No closed-form expression is provided [S1].
    # Uses an efficient approximation from Jakob [S1].
    # Not given in the sources.
    pass

def sample_visible_normals(v, n):
    # Uses a rejection algorithm based on sampling a normal distribution [S1].
    # Inefficient in some configurations [S1].
    # Specific rejection criteria and sampling procedure are not detailed in the sources.
    # Not given in the sources.
    pass
```

## Subtopics

### Power of Sine/Cosine Distributions
These distributions were introduced by Jakob et al. [JAM* 10] and serve as a baseline for comparison [S1]. The surface distribution is defined as $D_{\text{surf}}(\omega) = \cos^n(\mathbf{v}, \omega)$, and the fiber distribution as $D_{\text{fiber}}(\omega) = \sin^n(\mathbf{v}, \omega)$, where $\mathbf{v}$ is the microflake normal direction and $\omega$ is the view direction [S1]. Neither distribution has a closed-form expression for the attenuation coefficient, and the original work used spherical harmonic approximations for evaluation and sampling [S1]. The Gaussian Fiber Distribution is cited as more efficient than the original implementation of these distributions [S1].

## Operating characteristics
- **Efficiency:** The implementation by Zhao et al. [ZJMB11] is more efficient than the original implementation of Jakob et al. [JAM* 10] [S1].
- **Attenuation calculation:** It does not provide a closed-form expression for the attenuation coefficient and relies on an efficient approximation [S1].
- **Sampling:** Uses a rejection algorithm for sampling the distribution of visible normals [S1].
- **Limitations:** The rejection algorithm based on sampling the normal distribution is inefficient in some configurations [S1].
- **Complexity:** Not given in the sources.

## Background
- **Origin:** The distribution was used by Zhao et al. [ZJMB11] [S1].
- **Context:** It was developed within the microflake model framework to provide efficient anisotropic scattering distributions [S1].
- **Development:** Zhao et al. provided an efficient implementation but did not provide a closed-form attenuation coefficient, relying on Jakob's approximation [S1]. Subsequent work by Heitz et al. [HDCD15] introduced the SGGX distribution to overcome limitations of previous distributions, including the lack of closed-form attenuation and efficient sampling [S1].

## Sources
[S1] A new microflake model with microscopic self-shadowing for accurate volume downsampling, https://doi.org/10.1111/cgf.13346, fetched 2026-10-26
