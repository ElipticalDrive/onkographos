# Linear Approximation of Activation Functions for Probabilistic Affine Forms

Also called: Analytical least-squares activation approximation

## Overview
This method approximates nonlinear activation functions with linear functions to enable the analytical propagation of probabilistic affine forms (PAFs) through Implicit Neural Representations (INRs) [S1]. It solves the least-squares optimization problem analytically to determine the slope and intercept of the linear approximation, allowing uncertainty to be propagated efficiently without the conservative bounds associated with range analysis [S1]. It is distinct from range analysis by maintaining efficiency and accuracy for periodic functions like Sine, where range analysis suffers from high approximation error [S1].

## How it works
**Inputs and Outputs**
*   **Input:** The mean $\mu$ and standard deviation $\sigma$ of the estimated Gaussian probability density function (PDF) for the input probabilistic affine form [S1]. Note: The source caption for Table V defines $\sigma$ as the variance, but the formulas and context treat it as the standard deviation parameter of the Gaussian PDF [S1].
*   **Output:** Linear approximation coefficients $\alpha$ (slope) and $\beta$ (intercept), and the mean squared error $\gamma^2$ of the approximation [S1].

**Data Structures**
No complex data structures are required. The method computes scalar coefficients based on the input $\mu$ and $\sigma$ [S1].

**Steps**
1.  Select the activation function type (ReLU, Sine, or ELU) [S1].
2.  Compute the intermediate variables $a$, $b$, and $c$ using $\mu$ and $\sigma$ [S1].
3.  Compute the linear approximation slope $\alpha$ and intercept $\beta$ using the derived equations [S1].
4.  Compute the mean squared error $\gamma^2$ to quantify the approximation quality [S1].

**Formulas**
The linear approximation is defined as $f(x) \approx \alpha x + \beta$ [S1]. The coefficients are solved analytically using the least squares method according to eq. (10) [S1].

**1. ReLU Approximation**
$$ a = \text{erf}\left(\frac{-\mu-\sigma}{\sqrt{2}\sigma}\right) $$
$$ b = \left[1 + \text{erf}\left(\frac{-\mu-\sigma}{2\sigma}\right)\right]e^{\mu+2\sigma} $$
$$ \alpha = \frac{1}{2}(1 - a + b) $$
$$ \beta = \mathbb{E}[f(X)] - \alpha \mu \quad \text{[G]} $$
$$ \gamma^2 = \frac{1}{4}(1 - a^2)(\mu^2 + \sigma^2) + a\mu\beta - \beta^2 $$
*Note: The source table omits the explicit formula for $\beta$ in the ReLU case [S1]. The standard least-squares intercept formula is provided as [G].*

**2. Sine Approximation**
$$ a = \text{erf}\left(\frac{-\mu}{\sqrt{2}\sigma}\right) $$
$$ \beta = \sqrt{\frac{2}{\pi}}e^{\frac{-\mu}{2\sigma^2}} $$
$$ \alpha = a \cos \mu $$
$$ \gamma^2 = -a^2 (\sigma^2 \cos^2 \mu + \sin^2 \mu) + \frac{1}{2} [1 - a^4 \cos (2\mu)] $$

**3. ELU Approximation**
$$ a = \text{erf}\left(\frac{-\mu}{\sqrt{2}\sigma}\right) $$
$$ c = \sqrt{\frac{1}{2\pi}}e^{\frac{-\mu^2}{2\sigma^2}} $$
$$ \beta = \frac{1}{2}b(1 - \mu) - \frac{1}{2}(1 + a) + c\sigma $$
$$ \alpha = \frac{1}{2}(1 - a) $$
$$ \gamma^2 = \frac{1}{4}(1 - a^2)(\mu^2 + \sigma^2) + \left(\frac{1}{2}ab - c^2 - \frac{1}{4}b^2 - \frac{1}{2}b\right)\sigma^2 + ac\mu\sigma + (a - b + 1)c\sigma + \frac{1}{2}(ab - b - a^2 + 1)\mu + \frac{1}{4}\left[1 + \text{erf}\left(\frac{-\mu-2\sigma}{2\sigma}\right)\right]e^{2\mu+2\sigma} + \frac{1}{4}(a - b) - \frac{1}{4}b $$
*Note: The variable $b$ is not defined in the source table for the ELU case [S1].*

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_activation_approx(mu, sigma, activation):
    # Compute shared intermediate variable a
    if activation == 'ReLU':
        a = math.erf((-mu - sigma) / (math.sqrt(2) * sigma))
    else:
        a = math.erf(-mu / (math.sqrt(2) * sigma))

    if activation == 'ReLU':
        b = (1 + math.erf((-mu - sigma) / (2 * sigma))) * math.exp(mu + 2 * sigma)
        alpha = 0.5 * (1 - a + b)
        # Standard least-squares intercept formula [G]
        beta = mu * math.erfc(-mu / (math.sqrt(2) * sigma)) / 2 + sigma * math.exp(-mu**2 / (2 * sigma**2)) / math.sqrt(2 * math.pi) - alpha * mu
        gamma2 = 0.25 * (1 - a**2) * (mu**2 + sigma**2) + a * mu * beta - beta**2
    elif activation == 'Sine':
        beta = math.sqrt(2 / math.pi) * math.exp(-mu / (2 * sigma**2))
        alpha = a * math.cos(mu)
        gamma2 = -a**2 * (sigma**2 * math.cos(mu)**2 + math.sin(mu)**2) + 0.5 * (1 - a**4 * math.cos(2 * mu))
    elif activation == 'ELU':
        c = math.sqrt(1 / (2 * math.pi)) * math.exp(-mu**2 / (2 * sigma**2))
        # Variable b is not defined in the source table for ELU [S1]
        # b = # Not given in the sources.
        beta = 0.5 * b * (1 - mu) - 0.5 * (1 + a) + c * sigma
        alpha = 0.5 * (1 - a)
        gamma2 = 0.25 * (1 - a**2) * (mu**2 + sigma**2) + (0.5 * a * b - c**2 - 0.25 * b**2 - 0.5 * b) * sigma**2 + a * c * mu * sigma + (a - b + 1) * c * sigma + 0.5 * (a * b - b - a**2 + 1) * mu + 0.25 * (1 + math.erf((-mu - 2 * sigma) / (2 * sigma))) * math.exp(2 * mu + 2 * sigma) + 0.25 * (a - b) - 0.25 * b
    return alpha, beta, gamma2
```

**Parameters**
*   $\mu$: Mean of the estimated Gaussian PDF for the input probabilistic affine form [S1].
*   $\sigma$: Standard deviation of the estimated Gaussian PDF for the input probabilistic affine form [S1].

**Edge Cases and Pitfalls**
*   **Division by Zero:** If $\sigma = 0$, the terms involving $\sigma$ in the denominator of the error function arguments become undefined [S1].
*   **Periodic Functions:** Range analysis is less efficient on periodic functions like Sine due to high approximation error and conservative bounds, whereas this linear approximation remains efficient [S1].
*   **Missing Definitions:** The source table omits $\beta$ for ReLU and $b$ for ELU [S1]. Implementers must use the standard least-squares intercept formula [G] or consult the full paper for the missing ELU term [S1].

## Operating characteristics
*   **Time Complexity:** Analytical solution, $O(1)$ per activation function evaluation [S1].
*   **Memory Complexity:** $O(1)$ additional memory for coefficients [S1].
*   **Performance:** Uncertainty propagation (UP) using this method is more efficient than range analysis (RA) under all tested activation functions [S1]. The benefit is most significant for Sine functions [S1].
    *   ReLU: UP 0.091s vs RA 0.120s [S1].
    *   Sine: UP 0.099s vs RA 0.235s [S1].
    *   ELU: UP 0.096s vs RA 0.121s [S1].
*   **Strengths:** Efficient for periodic functions (Sine) where range analysis fails; analytical solution avoids iterative optimization [S1].
*   **Limitations:** Approximation error $\gamma^2$ exists; relies on the assumption that the input PAF can be approximated by a Gaussian PDF [S1].

## Background
The method originates from the paper "Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation" [S1]. It was developed to address the inefficiency of range analysis when propagating uncertainty through nonlinear activation functions in INRs, particularly for periodic activations like Sine [S1]. It builds on the concept of Propagation of Affine Forms (PAF) [18502-propagation-of-affine-forms-paf.md].

## Sources
[S1] Improving Efficiency of Iso-Surface Extraction on Implicit Neural Representations Using Uncertainty Propagation, https://doi.org/10.1109/tvcg.2024.3365089, fetched 2026-10-26
