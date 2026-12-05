# Homogeneous Emission Estimator
## Overview
The Homogeneous Emission Estimator computes the radiance contribution from a participating medium that emits light but has no absorption or scattering ($\sigma_a = \sigma_s = 0$) [S1, unofficial]. It is distinguished from its parent, [Homogeneous Emission + Absorption (Importance Sampling)](23693-homogeneous-emission-absorption-importance-sampling.md), by assuming zero optical depth ($\tau=1$), which allows for a simplified uniform sampling estimator that achieves zero variance when the emission is spatially constant [S1, unofficial].
## How it works
### Inputs and outputs
- **Inputs**: Ray segment endpoints $\mathbf{x}$ and $\mathbf{y}$, emission coefficient function $\epsilon(\mathbf{x}', \omega)$, and direction $\omega$ [S1, unofficial].
- **Outputs**: Estimated radiance $L(\mathbf{x}, \omega)$ contributed by the medium along the segment [S1, unofficial].

### Data structures
No complex data structures are required; the method operates on scalar values (distance, emission intensity) and vector positions [G].

### Steps
1. Calculate the Euclidean distance of the ray segment: $d = \|\mathbf{x} - \mathbf{y}\|$ [G].
2. Sample a point $\mathbf{x}'$ uniformly along the segment between $\mathbf{x}$ and $\mathbf{y}$ [S1, unofficial].
3. Evaluate the emission coefficient at the sampled point: $e = \epsilon(\mathbf{x}', \omega)$ [G].
4. Compute the estimator value: $g = e \cdot d$ [S1, unofficial].

### Formula
The radiance in a medium with emission only is given by the integral [S1, unofficial]:
$$ L(\mathbf{x}, \omega) = \int_{\mathbf{x}}^{\mathbf{y}} \epsilon(\mathbf{x}', \omega) \, d\mathbf{x}' $$
Using uniform sampling with respect to distance along the ray, the probability density function (pdf) is $p(\mathbf{x}') = \frac{1}{\|\mathbf{x} - \mathbf{y}\|}$ [G]. The Monte Carlo estimator is [S1, unofficial]:
$$ g = \epsilon(\mathbf{x}', \omega) \|\mathbf{x} - \mathbf{y}\| $$

### Parameters
- **Sampling strategy**: Uniform distance sampling [S1, unofficial].
- **Number of samples**: 1 sample provides an unbiased estimate; for spatially varying emission, multiple samples reduce variance [S1, unofficial].

### Edge cases and pitfalls
- **Homogeneous Emission**: If $\epsilon$ is constant, the estimator yields $g = \epsilon \|\mathbf{x} - \mathbf{y}\|$ with zero variance because the pdf is proportional to the integrand, representing perfect importance sampling [S1, unofficial].
- **Dense Media**: This estimator is only applicable when $\sigma_a = 0$; if absorption is present, uniform sampling becomes inefficient compared to importance sampling techniques that account for the exponential decay term [S1, unofficial].
- **Boundary Conditions**: The ray segment must be fully contained within the medium or the emission function must be defined as zero outside the medium boundaries [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def homogeneous_emission_estimator(x, y, epsilon_func):
    """
    Estimates radiance from a homogeneous medium with emission only.
    
    Args:
        x: Start point of the ray segment (vec3).
        y: End point of the ray segment (vec3).
        epsilon_func: Function returning emission coefficient at a point and direction.
                      Signature: epsilon_func(point, direction) -> float.
    
    Returns:
        Estimated radiance contribution.
    """
    # 1. Calculate segment length
    direction = y - x
    distance = length(direction)
    
    # Handle degenerate case where start and end are the same
    if distance == 0:
        return 0.0
    
    # 2. Sample a point uniformly along the segment
    t = random.random()
    x_prime = x + direction * t
    
    # 3. Evaluate emission at the sampled point
    epsilon = epsilon_func(x_prime, normalize(direction))
    
    # 4. Compute estimator: g = epsilon * distance
    radiance = epsilon * distance
    
    return radiance
```
## Subtopics

### Homogeneous Absorption Estimator
This is not a Monte Carlo estimator but a direct analytical solution for a medium with absorption only ($\epsilon = \sigma_s = 0$) [S1, unofficial]. The radiance is computed directly as $L(\mathbf{x}, \omega) = \tau(\mathbf{x}, \mathbf{y}) L_e(\mathbf{y}, \omega)$, where $\tau(\mathbf{x}, \mathbf{y}) = \exp(-\sigma_a \|\mathbf{x} - \mathbf{y}\|)$ is the transmittance and $L_e(\mathbf{y}, \omega)$ is the background radiance at the end of the ray [S1, unofficial]. Since there is no integral, no sampling is required.

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample [G].
- **Memory Complexity**: $O(1)$ [G].
- **Performance**: Extremely fast for homogeneous emission; if emission is spatially varying, variance may be high with a single sample, requiring multiple samples for convergence [S1, unofficial].
- **Strengths**: Simple to implement; zero variance for constant emission [S1, unofficial].
- **Limitations**: Inefficient or incorrect if absorption is present; high variance for highly spatially varying emission with few samples [S1, unofficial].
- **When to use**: When $\sigma_a = \sigma_s = 0$ and emission is the only source of radiance [S1, unofficial].
- **When not to use**: When absorption or scattering is significant; use [Homogeneous Emission + Absorption (Importance Sampling)](23693-homogeneous-emission-absorption-importance-sampling.md) instead [S1, unofficial].
## Background
This estimator is derived from the general line integral solution for radiative transfer in participating media [S1, unofficial]. It is discussed in the context of volumetric path tracing as a special case where the medium is purely emissive [S1, unofficial]. The analysis of its zero-variance property for homogeneous emission highlights the concept of importance sampling in rendering [S1, unofficial].
## Sources
[S1] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
