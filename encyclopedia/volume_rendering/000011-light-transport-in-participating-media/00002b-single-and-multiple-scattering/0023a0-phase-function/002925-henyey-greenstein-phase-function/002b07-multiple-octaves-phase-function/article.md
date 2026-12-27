# Multiple Octaves Phase Function
## Overview
The Multiple Octaves Phase Function is a composite scattering model that layers multiple Henyey-Greenstein (HG) lobes with decaying asymmetry parameters and weights to approximate complex, multi-lobed scattering distributions [S1, unofficial]. It extends the single-parameter HG model by using a fixed sequence of octaves to capture both forward and backward scattering characteristics for artistic volumetric effects [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Inputs: total extinction coefficient $\sigma_T$, medium density, and scattering direction cosine $\cos\theta$ (required by the HG function) [G].
- Output: accumulated radiance $L$ [S1, unofficial].

**Data Structures:**
- Four scalar variables: accumulated radiance $L$, attenuation factor $a$, contribution factor $b$, and phase attenuation factor $c$ [S1, unofficial].

**Parameters:**
- Octave count: $4$ [S1, unofficial].
- Base asymmetry parameters: $-0.1$ and $0.3$ [S1, unofficial].
- Mixing weights: $0.3$ for the negative lobe and $0.7$ for the positive lobe [S1, unofficial].
- Decay factors: $0.2$ for attenuation, $0.5$ for contribution scaling, and $0.5$ for phase scaling [S1, unofficial].

**Steps:**
1. Initialize $L = 0$, $a = 1.0$, $b = 1.0$, and $c = 1.0$ [S1, unofficial].
2. Loop for $i$ from $0$ to $3$:
   a. Calculate asymmetry parameters: $g_1 = -0.1 \times c$ and $g_2 = 0.3 \times c$ [S1, unofficial].
   b. Compute the phase function value $P$ by mixing two HG functions with $g_1$ and $g_2$, weighted by $0.3$ and $0.7$ respectively [S1, unofficial].
   c. Calculate the radiance contribution: $\Delta L = b \times P \times \exp(-\sigma_T \times \text{density} \times a)$ [S1, unofficial].
   d. Add $\Delta L$ to $L$ [S1, unofficial].
   e. Update factors: $a \leftarrow a \times 0.2$, $b \leftarrow b \times 0.5$, $c \leftarrow c \times 0.5$ [S1, unofficial].
3. Return $L$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multiple_octaves_phase_function(sigma_T, density, cos_theta):
    """
    Computes accumulated radiance using a fixed 4-octave composite Henyey-Greenstein phase function.
    
    Args:
        sigma_T (float): Total extinction coefficient.
        density (float): Density of the participating medium.
        cos_theta (float): Cosine of the scattering angle (required by HG function) [G].
        
    Returns:
        float: Accumulated radiance.
    """
    L = 0.0
    a = 1.0
    b = 1.0
    c = 1.0
    
    for i in range(4):
        g1 = -0.1 * c
        g2 = 0.3 * c
        
        P = 0.3 * henyey_greenstein(g1, cos_theta) + 0.7 * henyey_greenstein(g2, cos_theta)
        
        contribution = b * P * math.exp(-sigma_T * density * a)
        
        L += contribution
        
        a *= 0.2
        b *= 0.5
        c *= 0.5
        
    return L

def henyey_greenstein(g, cos_theta):
    """
    Standard Henyey-Greenstein phase function [G].
    P(g, cos_theta) = (1 - g^2) / (4 * pi * (1 + g^2 - 2*g*cos_theta)^(3/2))
    """
    if abs(g) >= 1.0:
        return 1.0 / (4.0 * math.pi)
    numerator = 1.0 - g * g
    denominator = 4.0 * math.pi * math.pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5)
    return numerator / denominator
```

**Edge Cases and Pitfalls:**
- The source does not specify how the scattering direction $\cos\theta$ is determined; it must be provided by the calling routine [G].
- If $c$ decays to near zero, $g_1$ and $g_2$ approach zero, making the lobes isotropic [S1, unofficial].
- The weights $0.3$ and $0.7$ sum to $1.0$, preserving normalization if the individual HG functions are normalized [S1, unofficial].
- Degenerate asymmetry values ($|g| \ge 1$) require clamping or fallback to isotropic scattering to avoid division by zero [G].
## Subtopics

### [Dual-Lobe Henyey-Greenstein Phase Function](5231-dual-lobe-henyey-greenstein-phase-function.md)
The Dual-Lobe Henyey-Greenstein (DLHG) phase function linearly combines exactly two HG lobes with opposite asymmetry signs to model bimodal scattering. It sets itself apart from the general Multiple Octaves method by fixing the number of lobes to two and targeting solid/liquid materials like jade, milk, and skin. Choose it when simulating materials that require distinct forward and backward scattering peaks without additional octave decay.

### [Weighted Sum of Phase Functions](6650-weighted-sum-of-phase-functions.md)
The Weighted Sum of Phase Functions generalizes composite scattering by combining any number of phase function instances with arbitrary parameters into a single normalized model. It differs from the Multiple Octaves method by allowing arbitrary phase function types and non-decaying weights rather than a fixed HG-based octave sequence. Choose it when the scattering distribution requires non-HG functional forms or custom weight distributions.

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is $O(1)$ due to the fixed 4-iteration loop [S1, unofficial].
- Memory complexity is $O(1)$ as it only maintains four scalar variables [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- The algorithm uses fixed decay factors and a constant octave count, so computational cost does not scale with resolution or scene complexity [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Simple to implement, captures complex multi-lobed scattering with minimal parameters [S1, unofficial].
- Limitations: Not scientifically accurate, relies on hardcoded artistic weights, and requires external direction input [S1, unofficial].

**When to Use:**
- Use for artistic volumetric fog or clouds where a fixed, stylized multi-lobed scattering pattern is desired [S1, unofficial].
- Avoid for physically accurate simulations of participating media where parameterized or measured phase functions are required [S1, unofficial].
## Background
**Origin:**
- The method originates from an unofficial GitHub repository [S1, unofficial].
- It is explicitly noted as not scientifically correct but designed for visual aesthetics [S1, unofficial].

**History and Development:**
- The specific origin and development history are not provided in the sources [S1, unofficial].

**Where it is Used:**
- Artistic rendering of participating media, volumetric fog, and clouds [S1, unofficial].
## Sources
[S1] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
