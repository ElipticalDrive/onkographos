# Differentiable Shadow Kernel Sampling via Normal Distribution

Also called: ICDF sampling for differentiable shadows, Normal distribution kernel for shadow offset

## Overview
This method enables differentiable path tracing by importance sampling shadow offsets using a Normal distribution kernel in parameter space [S1]. It analytically derives an Inverse CDF (ICDF) to sample offsets that respect the probabilistic structure of the kernel [S1].

## How it works
The method defines a kernel $\kappa$ as a Normal distribution centered at $0$ with a specified bandwidth $\bandwidth$ [S1]. This kernel is used to offset current parameters $\theta' = \theta - \kappa(\tau)$ [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $\bandwidth$: The bandwidth parameter of the Normal distribution, controlling the spread of the shadow offset [S1].
    *   $\uniformRandom$: A uniform random variable $\xi \in (0, 1)$ used for sampling [S1].
*   **Outputs:**
    *   $\offset$: The sampled shadow offset value [S1].

### Data Structures

### Steps
1.  **Define the Kernel:** The probability density function (PDF) for the offset is defined as a Normal distribution $\mathcal{N}(0, \bandwidth)$ [S1]:
    $$ \kappa(\offset) = \frac{1}{\bandwidth \sqrt{2\pi}} \exp \left( -\frac{\offset^2}{2\bandwidth^2} \right) $$
2.  **Handle Halfspaces:** The domain is split into positive ($\offset > 0$) and negative ($\offset < 0$) halfspaces [S1]. The PDF is normalized such that it integrates to $0.5$ on the positive halfspace [S1]. The normalized PDF on the positive halfspace is given by:
    $$ \text{PDF}_+(\offset) = \frac{\offset}{2\bandwidth^2} \exp \left( \frac{-\offset^2}{2\bandwidth^2} \right) $$
3.  **Derive the CDF:** Integrate the PDF to obtain the Cumulative Distribution Function (CDF) [S1]. For the positive halfspace, the CDF is:
    $$ \text{CDF}_+(\offset) = -0.5 \exp \left( \frac{-\offset^2}{2\bandwidth^2} \right) + \cplus $$
    where $\cplus$ is the integration constant [S1]. Handling the negative halfspace analogously yields the same equation with a flipped sign and $\cminus$ as the integration constant [S1].
4.  **Set Integration Constants:** To ensure the CDF is continuous, monotonically increasing, and defined in the range $(0, 1)$, the constants are set to $\cplus = 1$ for the positive halfspace and $\cminus = 0$ for the negative halfspace [S1].
5.  **Invert the CDF (ICDF):** Solve for $\offset$ in terms of a uniform random variable $\xi$ to enable importance sampling [S1]. The general inverse form is:
    $$ \text{ICDF}(\xi) = \begin{cases} \sqrt{2\bandwidth^2 \log(2(1-\xi))} & \text{if } \offset > 0 \\ \sqrt{2\bandwidth^2 \log(2\xi)} & \text{if } \offset < 0 \end{cases} $$
6.  **Simplify Domain Constraints:** The ICDF for the positive halfspace is defined for $\xi \in [0.5, 1)$ and the negative counterpart for $\xi \in (0, 0.5]$ [S1]. Given $\xi \in (0, 1)$, the piecewise definition simplifies to the final equation:
    $$ \text{ICDF}(\xi) = \sqrt{-2\bandwidth^2 \log(\xi)} $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_shadow_offset(bandwidth: float, uniform_random: float) -> float:
    """
    Samples a shadow offset using the simplified Inverse CDF of the Normal distribution kernel.
    
    Args:
        bandwidth: The sigma parameter of the Normal distribution.
        uniform_random: A uniform random variable in (0, 1).
        
    Returns:
        The sampled offset value.
    """
    # Guard against log(0) as the logarithm is undefined at zero [G]
    if uniform_random <= 0.0:
        uniform_random = 1e-9
        
    # Final simplified ICDF equation from source [S1]
    return math.sqrt(-2.0 * (bandwidth ** 2) * math.log(uniform_random))
```

### Parameters
*   $\bandwidth$: The bandwidth parameter. Typical values are not specified in the sources [S1].
*   $\uniformRandom$: Uniform random variable in $(0, 1)$ [S1].

### Edge Cases and Pitfalls
*   **Logarithm Domain:** The ICDF involves $\log(\xi)$ [S1]. If $\xi = 0$, the logarithm is undefined [G].
*   **Continuity:** The choice of $\cplus = 1$ and $\cminus = 0$ ensures the CDF is continuous, monotonically increasing, and defined in $(0, 1)$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides analytically differentiable shadow sampling [S1].
*   **Limitations:** Not given in the sources.

## Background
This method originates from the work on Plateau-Reduced Differentiable Path Tracing [S1].

## Sources
[S1] Plateau-Reduced Differentiable Path Tracing, https://doi.org/10.1109/cvpr52729.2023.00417, fetched 2026-10-26
