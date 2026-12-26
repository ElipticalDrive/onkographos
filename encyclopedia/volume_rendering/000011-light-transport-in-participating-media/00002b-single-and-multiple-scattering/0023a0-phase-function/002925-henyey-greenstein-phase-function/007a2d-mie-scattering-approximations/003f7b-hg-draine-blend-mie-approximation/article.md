# HG-Draine Blend Mie Approximation
Also called: Fog Phase Function, HG+Draine

## Overview
The HG-Draine Blend Mie Approximation is a parametric phase function designed to accurately approximate Mie scattering for fog and cloud rendering by combining a Henyey-Greenstein (HG) lobe with a Draine phase function [S1, unofficial]. It solves the problem of efficiently modeling the strong forward-scattering lobe of water droplets while providing fully analytic evaluation and importance sampling, which previous analytic approximations like Cornette-Shanks and Draine lacked [S1, unofficial]. It achieves a close fit to 95% of the energy (the forward half) of the Mie phase function for water droplets typical of fog and clouds [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Mean droplet diameter $d$ (in $\mu m$), scattering angle $\theta$ (or $\cos \theta$) [S1, unofficial].
*   **Output:** Phase function value $\phi_{\text{fog}}(\theta)$ and sampled direction cosine $\cos \theta'$ for importance sampling [S1, unofficial].

**Data Structures:**
No complex data structures are required, as the method relies on closed-form analytic expressions [S1, unofficial]. Parameters are computed on-the-fly from $d$ [S1, unofficial].

**Parameters:**
The model is parameterized by the mean droplet diameter $d$ [S1, unofficial]. The parameter mappings are fitted for $5 < d < 50$ $\mu m$ [S1, unofficial]. For smaller diameters, additional mappings exist in the supplemental material but are not detailed in the primary text [S1, unofficial].

**Step 1: Compute Model Parameters from Diameter**
Given $d$, compute the four parameters $g_{HG}$, $g_D$, $\alpha$, and $w_D$ using the following exponential mappings [S1, unofficial]:

$$
g_{HG}(d) = e^{-\frac{0.0990567}{d - 1.67154}}
$$

$$
g_D(d) = e^{-\frac{2.20679}{d + 3.91029} - 0.428934}
$$

$$
\alpha(d) = e^{3.62489 - \frac{8.29288}{d + 5.52825}}
$$

$$
w_D(d) = e^{-\frac{0.599085}{d - 0.641583} - 0.665888}
$$

**Step 2: Evaluate the Phase Function**
The combined phase function is a linear combination of the HG phase function (with shape parameter 0) and the Draine phase function [S1, unofficial]:

$$
\phi_{\text{fog}}(\theta) = (1 - w_D) \cdot \phi_{HG}(\theta, g_{HG}) + w_D \cdot \phi_{D}(\theta, g_D, \alpha)
$$

Where:
*   $\phi_{HG}(\theta, g) = \frac{1-g^2}{4\pi (1+g^2-2g\cos\theta)^{3/2}}$ is the standard Henyey-Greenstein phase function [S1, unofficial].
*   $\phi_{D}(\theta, g, \alpha) = \frac{1}{4\pi} \frac{1-g^2}{(1+g^2-2g\cos\theta)^{3/2}} \frac{1+\alpha\cos^2\theta}{1+\alpha(1+2g^2)/3}$ is the Draine phase function [S1, unofficial].

**Step 3: Importance Sampling**
To sample $\cos \theta$ from the Draine component $\phi_D$, one must invert its Cumulative Distribution Function (CDF) [S1, unofficial]. The CDF is obtained analytically [S1, unofficial]. To solve for the random variate, the source instructs to substitute $u = (1 + g^2 - \cos\theta)/(2g)$ to remove the square root in the CDF derivation, then solve the resulting quartic equation for the random variate [S1, unofficial]. (Note: The source notes contain a typographical error in the substitution formula; the standard substitution for this class of phase functions replaces the second $g^2$ with $\cos\theta$ [G]). The blend sampling requires mixture sampling: pick HG with probability $1-w_D$ and Draine with probability $w_D$, then sample from the chosen component [G]. HG sampling uses the standard inverse CDF [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_params(d):
    """Compute parameters from droplet diameter d in microns."""
    g_hg = math.exp(-0.0990567 / (d - 1.67154))
    g_d = math.exp(-2.20679 / (d + 3.91029) - 0.428934)
    alpha = math.exp(3.62489 - 8.29288 / (d + 5.52825))
    w_d = math.exp(-0.599085 / (d - 0.641583) - 0.665888)
    return g_hg, g_d, alpha, w_d

def phase_hg(cos_theta, g):
    """Evaluate Henyey-Greenstein phase function."""
    denom = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * math.pi * (denom ** 1.5))

def phase_draine(cos_theta, g, alpha):
    """Evaluate Draine phase function."""
    denom_base = 1.0 + g * g - 2.0 * g * cos_theta
    term1 = (1.0 - g * g) / (denom_base ** 1.5)
    term2 = (1.0 + alpha * cos_theta * cos_theta) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
    return term1 * term2 / (4.0 * math.pi)

def evaluate_phase(d, cos_theta):
    """Evaluate the blended HG-Draine phase function."""
    g_hg, g_d, alpha, w_d = compute_params(d)
    phi_hg = phase_hg(cos_theta, g_hg)
    phi_d = phase_draine(cos_theta, g_d, alpha)
    return (1.0 - w_d) * phi_hg + w_d * phi_d

def sample_draine_cos_theta(g, alpha, rand_val):
    """
    Sample cos_theta from Draine phase function via CDF inversion.
    The source instructs to substitute u = (1 + g^2 - cos_theta) / (2g) to remove the square root,
    then solve the resulting quartic equation for u [S1, unofficial].
    Exact quartic coefficients are omitted in the sources, so we invert the CDF numerically [G].
    """
    def pdf(t):
        denom = 1.0 + g * g - 2.0 * g * t
        if denom <= 0: return 0.0
        t1 = (1.0 - g * g) / (denom ** 1.5)
        t2 = (1.0 + alpha * t * t) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
        return t1 * t2 / (4.0 * math.pi)
    
    def cdf(t):
        if t <= -1.0: return 0.0
        if t >= 1.0: return 1.0
        n_steps = 200
        h = 2.0 / n_steps
        integral = 0.0
        for i in range(n_steps):
            t_mid = -1.0 + (i + 0.5) * h
            if t_mid <= t:
                integral += pdf(t_mid) * h
        return integral
    
    # Invert CDF using bisection [G]
    low, high = -1.0, 1.0
    for _ in range(50):
        mid = (low + high) / 2.0
        if cdf(mid) < rand_val:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0

def sample_phase(d, rand1, rand2):
    """
    Sample direction from the blended phase function.
    rand1: uniform [0,1] for mixture selection.
    rand2: uniform [0,1] for component sampling.
    """
    g_hg, g_d, alpha, w_d = compute_params(d)
    
    if rand1 < (1.0 - w_d):
        # Sample from HG using standard inverse CDF [G]
        if g_hg == 0.0:
            cos_theta = 2.0 * rand2 - 1.0
        else:
            cos_theta = (1.0 + g_hg * g_hg - ((1.0 - g_hg * g_hg) / (1.0 - g_hg + 2.0 * g_hg * rand2)) ** 2) / (2.0 * g_hg)
    else:
        # Sample from Draine
        cos_theta = sample_draine_cos_theta(g_d, alpha, rand2)
        
    return cos_theta
```

**Edge Cases and Pitfalls:**
*   **Back-scattering:** The model fails to produce weak back-scattering peaks (fogbow and glory features) [S1, unofficial]. These are noted as not observable in most scenes [S1, unofficial].
*   **Diameter Range:** The parameter mappings are fitted for $5 < d < 50$ $\mu m$ [S1, unofficial].
*   **Sampling Complexity:** While HG sampling is standard, Draine sampling requires solving a quartic equation, which is more complex than simple inverse CDF methods [S1, unofficial].

## Subtopics

### [Geometrical Optics Approximation (GOA)](10022-geometrical-optics-approximation-goa.md)
A method for calculating light scattering by large spherical particles ($r \ge 2 \mu m$) by superposing diffraction, reflection, and transmission. It is computationally efficient and radius-independent at runtime, unlike the analytic blend which is always analytic but less physically rigorous for very large particles [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ for evaluation and sampling, as it uses closed-form analytic expressions [G].
*   **Memory Complexity:** $O(1)$, requiring only a few floating-point variables for parameters [G].
*   **Performance:** The model provides fully analytic importance sampling, which is essential for real-time applications and outperforms previous work like Cornette-Shanks and Draine that lacked analytic sampling [S1, unofficial].
*   **Accuracy:** Fits 95% of the energy (the forward half) of the Mie phase function for water droplets typical of fog and clouds [S1, unofficial]. It is noted as the most accurate on average in the forward region compared to other analytic approximations [S1, unofficial].
*   **Limitations:** Does not model back-scattering features (fogbow, glory) [S1, unofficial]. Accuracy depends on the validity of the parameter mappings for the given droplet diameter [S1, unofficial].

## Background
The HG-Draine Blend Mie Approximation was presented in a SIGGRAPH '23 Talk [S1, unofficial]. It was developed to address the limitations of existing analytic models like Cornette-Shanks and Draine, which had significant errors and lacked analytic importance sampling [S1, unofficial]. The authors found that while the Von Mises-Fisher (vMF) distribution is the asymptotic peak of Mie scattering, the Henyey-Greenstein (HG) function provided a better fit when including fluctuations in particle size and averaging over wavelength [S1, unofficial]. The model combines HG and Draine to create a two-lobe, parametric, fully-analytic Mie approximation [S1, unofficial].

## Sources
[S1] An Approximate Mie Scattering Function for Fog and Cloud Rendering - NVIDIA, https://research.nvidia.com/labs/rtr/approximate-mie/publications/approximate-mie.pdf, fetched 2026-10-27 (unofficial)
