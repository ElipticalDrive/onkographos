# Poisson Scattering Probability and Phase Function Convolution

Also called: Multiple scattering phase function, Scattering order probability

## Overview
This method approximates the contribution of multiple scattering events in participating media by combining a Poisson distribution of scattering counts with precomputed convolutions of the single-scattering phase function [S1, unofficial]. It solves the problem of efficiently estimating radiance from light that has scattered two or more times, which is computationally expensive to simulate via path tracing [S1, unofficial]. It differs from sibling methods like the [Zonal Method](1891-zonal-method.md) or [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by explicitly modeling the probability of the *number* of scattering events ($i$) rather than just the total optical depth or spatial zones, and by using analytical phase function convolution properties (specifically for Henyey-Greenstein) to avoid numerical integration at render time [S1, unofficial].

## How it works
The method operates on a viewing ray discretized into segments $S_j$ [S1, unofficial]. For each segment, it calculates the contribution $E_j$ by summing the contributions of exactly $i$ scattering events, weighted by the probability of that event count occurring [S1, unofficial].

**Inputs:**
*   Segment optical depth $D_j$ for segment $S_j$ [S1, unofficial].
*   Base single-scattering phase function $p(\omega, \omega')$ [S1, unofficial].
*   Radiance images on the faces of a "viewing cube" aligned with the viewing ray direction [S1, unofficial].

**Outputs:**
*   Total radiance contribution $E = \sum_j E_j$ for the pixel [S1, unofficial].

**Data Structures:**
*   **Viewing Cube:** A set of radiance images stored on the faces of a cube. The x-axis of the cube is aligned with the viewing ray direction [S1, unofficial].
*   **Precomputed Phase Functions:** For a Henyey-Greenstein phase function, the $i$-th order convolution $p_i(\omega, \omega')$ is stored. As derived from the Legendre series expansion, $p_i$ uses the same formula as the base phase function but with the anisotropy parameter $g$ replaced by $g^i$ [S1, unofficial]. These are saved for each pixel on the cube faces [S1, unofficial].

**Steps:**
1.  **Compute Optical Depth:** Determine the optical depth $D_j$ for each segment $S_j$ along the viewing ray [S1, unofficial].
2.  **Calculate Scattering Probabilities:** For each segment $S_j$ and for each possible number of scattering events $i$ (typically $i=0, 1, 2, \dots$), compute the probability $q_{ij}$ using the Poisson distribution [S1, unofficial]:
    $$q_{ij} = \frac{\exp(-D_j) D_j^i}{i!}$$
    where $D_j$ is the optical depth of segment $S_j$ and $i$ is the number of scattering events [S1, unofficial].
3.  **Compute Convolution Samples ($K_{ij}$):**
    *   Retrieve the precomputed $i$-th order multiple scattering phase function $p_i(\omega, \omega')$ for the current pixel on the viewing cube faces [S1, unofficial].
    *   If using a Henyey-Greenstein phase function, use the base formula with $g$ replaced by $g^i$ [S1, unofficial].
    *   Multiply $p_i(\omega, \omega')$ pixelwise by the radiance images on the cube faces corresponding to the incoming and outgoing directions [S1, unofficial].
    *   Sum these products to obtain the convolution sample $K_{ij}$ for segment $S_j$ and scattering order $i$ [S1, unofficial].
4.  **Weight and Sum:** For each segment $S_j$, compute its total contribution $E_j$ by summing the weighted convolution samples over all scattering orders $i$ [S1, unofficial]:
    $$E_j = \sum_i q_{ij} K_{ij}$$
5.  **Final Radiance:** Sum $E_j$ over all segments $S_j$ along the ray to get the final pixel radiance [S1, unofficial].

**Parameters:**
*   $g$: Anisotropy factor of the Henyey-Greenstein phase function [S1, unofficial].
*   $i$: Number of scattering events. The summation is truncated when $q_{ij}$ becomes negligible [G].

**Edge Cases and Pitfalls:**
*   **Directional Change Approximation:** The Poisson distribution assumes scattering events occur along a straight line, ignoring that scattering changes the ray direction [S1, unofficial]. This is an approximation that is valid primarily for media with small water droplets (like clouds) where scattering is highly peaked in the forward direction, making the first few orders of scattering well-approximated by this model [S1, unofficial].
*   **Truncation:** The sum over $i$ must be truncated. For large $i$, the higher-order convolutions $K_{ij}$ become blurred and change slowly with pixel index, allowing for interpolation from sparser pixel sampling to speed up computation, while $q_{ij}$ must still be computed per pixel [S1, unofficial].

## Subtopics

### Tessendorf and Wasson Phase Function
An approximation for the probability of light scattering through an angle $\theta$ after $\ell$ scattering events, which becomes isotropic as $\ell$ grows large [S2]. It is defined as:
$$P_{MS}(\theta, \ell) = \frac{1}{N} P\left(\theta \sqrt{\frac{\ell}{1 - \exp(-\ell)}}\right)$$
where $N$ is a normalization constant such that $\int_{4\pi} P_{MS}(\theta, \ell) d\omega = 1$, and $P$ is an arbitrary base phase function [S2]. The average scattering angle is given by $\langle \Theta_{MS} \rangle = \frac{\ell}{1 - \exp(-\ell)}$ [S2]. When $\ell$ is large, the phase function becomes isotropic because the probability of scattering in any direction becomes equal [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the number of scattering orders $i$ summed and the cost of evaluating the phase function convolution [S1, unofficial]. For Henyey-Greenstein, phase function evaluation is $O(1)$ per pixel per order [G]. The method avoids expensive Monte Carlo integration for multiple scattering but requires precomputation or storage of phase function variants [S1, unofficial].
*   **Memory Complexity:** Requires storing radiance images on the viewing cube faces and precomputed phase function parameters (e.g., $g^i$) for each pixel [S1, unofficial].
*   **Strengths:** Efficient for forward-scattering media like clouds where the Poisson approximation holds well [S1, unofficial]. Analytical convolution for Henyey-Greenstein simplifies implementation [S1, unofficial].
*   **Limitations:** Accuracy degrades for highly back-scattering media or large scattering angles where the directional change assumption fails [S1, unofficial]. The approximation is less valid for large $\ell$ unless modified (e.g., by the Tessendorf and Wasson approach) [S1, unofficial][S2].
*   **When to use:** Cloud rendering, fog with small particles, or any medium with strong forward scattering where multiple scattering contributions are significant but computationally prohibitive to trace directly [S1, unofficial].
*   **When not to use:** Media with strong back-scattering or isotropic scattering where the forward-peaked assumption is invalid, or when high accuracy for large scattering angles is required without modification [S1, unofficial].

## Background
The method originates from the work on diffusion and multiple anisotropic scattering for global illumination in clouds [S1, unofficial]. It leverages the Poisson distribution to model scattering event counts and the analytical properties of the Henyey-Greenstein phase function to simplify convolution [S1, unofficial]. The Tessendorf and Wasson variant provides a correction for the angular spread of the phase function as the number of scattering events increases, derived from WKB approximation concepts [S2].

## Sources
[S1] Diffusion and multiple anisotropic scattering for global illumination in clouds, https://digital.library.unt.edu/ark:/67531/metadc1410406/?q=multiple scattering rendering, fetched 2026-10-29 (unofficial)
[S2] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
