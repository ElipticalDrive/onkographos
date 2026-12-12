# Beam Spreading Width Model

Also called: Gaussian beam spread model, Spatial beam spread width

## Overview
The Beam Spreading Width Model provides a closed-form analytical expression for the spatial width $w$ of a collimated light beam as it propagates through a participating medium, approximating the spatial blurring effects caused by multiple scattering [S1][S2, unofficial]. It is used to efficiently compute the spatial extent of the light beam for use in light volume lookups, avoiding the complexity of rigorous path integration frameworks [S1][S2, unofficial]. Unlike its sibling [Variation Along and Across Light Rays (SVD Approximation)](6391-variation-along-and-across-light-rays-svd-approximation.md) which models directional variations, this model assumes a Gaussian distribution of scattering paths and does not explicitly account for angular blur [S1][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $S$: Distance along the beam path from the source [S1][S2, unofficial].
*   $a$: Absorption coefficient of the medium [S1][S2, unofficial].
*   $b$: Scattering coefficient of the medium [S1][S2, unofficial].
*   $\langle \theta^2 \rangle$: Mean square scattering angle, derived from the phase function $P$ [S1][S2, unofficial].

**Output:**
*   $w(S)$: The spatial width (standard deviation) of the beam at distance $S$ [S1][S2, unofficial].

### Data Structures
The calculation requires no specific data structures; it is a direct function evaluation of scalar parameters [S1][S2, unofficial].

### Parameters and Definitions
*   **Mean Square Scattering Angle ($\langle \theta^2 \rangle$):** Derived from the phase function $P(\omega, \omega')$ as $\langle \theta^2 \rangle = 2\pi \int_0^\pi \theta^2 P(\omega, \omega') \sin \theta \, d\theta$ [S2, unofficial]. Typical value for a Henyey-Greenstein phase function with asymmetry factor $g=0.9$ is $0.24$ [S1][S2, unofficial].
*   **Diffusive Path Length ($l$):** Defined as $l^2 = \frac{1}{ab\langle \theta^2 \rangle}$ [S1][S2, unofficial].
*   **Parameter $\alpha$:** Defined as $\alpha = \frac{1}{2\langle \theta^2 \rangle}$ [S1][S2, unofficial].

### Formula
The square of the beam width $w^2(S)$ at distance $S$ is given by:

$$ w^2(S) = \frac{1}{2} \left( \frac{2a}{3S} + \frac{16\alpha}{bS^3} \right)^{-1} = \frac{\langle \theta^2 \rangle b S^3}{16(1 + S^2/12l^2)} $$

[S1][S2, unofficial]

Source [S1] contains a typo in the first form of the equation, writing $\frac{16\alpha}{bS^2}$, but source [S2, unofficial] and the algebraic equivalence to the second form confirm the term should be $\frac{16\alpha}{bS^3}$ [S1][S2, unofficial]. The second form is preferred for implementation as it clearly shows the dependence on $l$ and avoids potential division by zero issues at $S=0$ when combined with a shift parameter [S1][S2, unofficial].

### Limiting Cases
1.  **Long paths ($S \gg l$):** The width grows linearly with distance: $w^2 = \frac{3}{4} \langle \theta^2 \rangle b S l^2$ [S1][S2, unofficial].
2.  **No absorption ($l \to \infty$):** The width grows with the cube of distance: $w^2 = \frac{b \langle \theta^2 \rangle S^3}{16}$ [S1][S2, unofficial].

### Comparison with Other Models
Compared to the rigorous derivation by Tessendorf [Tes87], this model has the correct functional dependence on $S$ and medium parameters but differs by a constant factor of $3/2$ in the limiting cases [S1][S2, unofficial]. Specifically, Tessendorf obtains $w^2 = \frac{b \langle \theta^2 \rangle S^3}{24}$ for no absorption and $w^2 = \frac{b \langle \theta^2 \rangle S l^2}{2}$ with absorption, whereas this model yields factors of $1/16$ and $3/4$ respectively [S1][S2, unofficial]. This discrepancy can be corrected by multiplying the result by a constant factor of $2/3$ [S1][S2, unofficial].

### Pitfalls and Edge Cases
*   **No Upper Bound:** The beam spread width expression has no upper bound, which may seem physically problematic, but the attenuation of the beam increases at an even faster rate, mitigating this issue [S1][S2, unofficial].
*   **Initial Blurring Distance:** Noticeable blurring starts only after the beam travels some distance in the medium. To match experimental or Monte Carlo data, the distance $S$ in the formula should be shifted by $8/b$ to account for the initial distance before noticeable blurring starts [S2, unofficial].
*   **Angular Blur:** The model does not explicitly consider angular blur; it assumes the angular distribution is handled separately or is negligible for the spatial width calculation [S1][S2, unofficial].
*   **Non-Gaussian Components:** While a significant portion of the beam profile is well approximated by a Gaussian, a wider non-Gaussian component exists which is not captured by this model [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def beam_spreading_width(S, a, b, mean_square_scattering_angle):
    """
    Calculate the spatial width of a collimated light beam spreading in a participating medium.
    
    Args:
        S (float): Distance along the beam path from the source.
        a (float): Absorption coefficient of the medium.
        b (float): Scattering coefficient of the medium.
        mean_square_scattering_angle (float): <theta^2>, derived from the phase function.
        
    Returns:
        float: The spatial width w(S).
    """
    # Shift S to account for initial distance before noticeable blurring starts [S2, unofficial]
    shift = 8.0 / b
    effective_S = max(S - shift, 0.0)
    
    # Calculate diffusive path length squared l^2 [S1][S2, unofficial]
    l_squared = 1.0 / (a * b * mean_square_scattering_angle)
    
    # Calculate w^2 using the second form of the equation [S1][S2, unofficial]
    numerator = mean_square_scattering_angle * b * (effective_S ** 3)
    denominator = 16.0 * (1.0 + (effective_S ** 2) / (12.0 * l_squared))
    
    w_squared = numerator / denominator
    
    # Return the width w
    return w_squared ** 0.5
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per evaluation, as the formula involves only basic arithmetic operations [G].
*   **Memory Complexity:** $O(1)$. No additional memory is required beyond the input parameters [G].
*   **Strengths:** Simple, easy-to-evaluate closed-form expression. Provides a good approximation for spatial blurring in computer graphics applications where rigorous solutions are too complex or lack general closed-form solutions [S1][S2, unofficial].
*   **Limitations:** Does not capture non-Gaussian components of the beam profile [S1][S2, unofficial]. Requires a shift in distance $S$ to match experimental data [S2, unofficial]. Accuracy is sufficient for graphics but may differ from rigorous physical models by a constant factor [S1][S2, unofficial].
*   **When to Use:** When an efficient approximation for spatial blurring due to multiple scattering is needed in real-time or interactive rendering contexts, particularly as part of a light volume lookup system [S1][S2, unofficial].

## Background
The model was derived using a path integration framework and presented in the paper "Practical Rendering of Multiple Scattering Effects in Participating Media" by Premoze et al. [S1][S2, unofficial]. The detailed derivation is available in a companion document [APRN04] [S1][S2, unofficial]. It is used in computer graphics to provide an efficient expression for spatial blurring, avoiding the complexity of rigorous path integration frameworks [S1][S2, unofficial]. The model is validated against Monte Carlo simulations and experimental data [S1][S2, unofficial].

## Sources
[S1] Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S2] Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
