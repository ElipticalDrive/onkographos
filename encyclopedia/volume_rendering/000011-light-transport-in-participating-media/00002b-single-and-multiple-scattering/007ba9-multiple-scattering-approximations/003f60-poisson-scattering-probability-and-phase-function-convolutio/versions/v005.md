# Poisson Scattering Probability and Phase Function Convolution

Also called: Multiple scattering phase function, Scattering order probability

## Overview
This method approximates the contribution of multiple scattering events in participating media by combining a Poisson distribution of scattering counts with precomputed convolutions of the single-scattering phase function [S1, unofficial]. It solves the problem of efficiently estimating radiance from light that has scattered two or more times, which is computationally expensive to simulate via path tracing [S1, unofficial]. It differs from sibling methods like the [Zonal Method](1891-zonal-method.md) or [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by explicitly modeling the probability of the number of scattering events ($i$) rather than just total optical depth or spatial zones, and by using analytical phase function convolution properties to avoid numerical integration at render time [S1, unofficial].

## How it works
**Inputs and Outputs:** The method takes the segment optical depth $D_j$ for each segment $S_j$ along a viewing ray, a base single-scattering phase function $p(\omega, \omega')$, and radiance images stored on the faces of a viewing cube aligned with the viewing ray direction as inputs [S1, unofficial]. It outputs the total radiance contribution $E = \sum_j E_j$ for the corresponding pixel [S1, unofficial].

**Data Structures:** The viewing cube stores radiance images on its faces with its x-axis aligned to the viewing ray direction [S1, unofficial]. Precomputed phase functions store the $i$-th order convolution $p_i(\omega, \omega')$ for each pixel on the cube faces [S1, unofficial]. For a Henyey-Greenstein phase function, $p_i$ uses the base formula with the anisotropy parameter $g$ replaced by $g^i$ [S1, unofficial].

**Numbered Steps:**
1. Compute the optical depth $D_j$ for each segment $S_j$ along the viewing ray [S1, unofficial].
2. For each segment $S_j$ and scattering order $i$, compute the probability $q_{ij}$ of exactly $i$ scattering events [S1, unofficial].
3. Compute the convolution sample $K_{ij}$ for segment $S_j$ and order $i$ by multiplying the precomputed phase function $p_i(\omega, \omega')$ pixelwise by the radiance images on the cube faces and summing the results [S1, unofficial].
4. Compute the segment contribution $E_j$ by summing the weighted convolution samples over all scattering orders [S1, unofficial].
5. Sum $E_j$ over all segments $S_j$ along the ray to obtain the final pixel radiance [S1, unofficial].

**Formulas:** The probability of exactly $i$ scattering events along segment $S_j$ is given by the Poisson distribution:
$$q_{ij} = \frac{\exp(-D_j) D_j^i}{i!}$$
where $D_j$ is the optical depth of segment $S_j$ and $i$ is the number of scattering events [S1, unofficial]. The contribution of segment $S_j$ to the viewing ray is:
$$E_j = \sum_i q_{ij} K_{ij}$$
where $K_{ij}$ is the convolution sample for $i$ scatterings [S1, unofficial].

**Parameters:** $g$ is the anisotropy factor of the Henyey-Greenstein phase function [S1, unofficial]. The summation over $i$ is truncated when $q_{ij}$ becomes negligible [G].

**Edge Cases and Pitfalls:** The Poisson distribution assumes scattering events occur along a straight line, ignoring that scattering changes the ray direction [S1, unofficial]. This approximation is valid primarily for media with small water droplets where scattering is highly peaked in the forward direction, making the first few orders of scattering well-approximated by this model [S1, unofficial]. For large $i$, the higher-order convolutions $K_{ij}$ become blurred and change slowly with pixel index, allowing interpolation from sparser pixel sampling to speed up computation while $q_{ij}$ must still be computed per pixel [S1, unofficial].

## Subtopics

### Tessendorf and Wasson Phase Function
An approximation for the probability of light scattering through an angle $\theta$ after $\ell$ scattering events, which becomes isotropic as $\ell$ grows large [S2]. It is defined as:
$$P_{MS}(\theta, \ell) = \frac{1}{N} P\left(\theta \sqrt{\frac{\ell}{1 - \exp(-\ell)}}\right)$$
where $N$ is a normalization constant such that $\int_{4\pi} P_{MS}(\theta, \ell) d\omega = 1$, and $P$ is an arbitrary base phase function [S2]. The average scattering angle is given by $\langle \Theta_{MS} \rangle = \frac{\ell}{1 - \exp(-\ell)}$ [S2]. When $\ell$ is large, the phase function becomes isotropic because the probability of scattering in any direction becomes equal [S2].

## Operating characteristics
Time complexity depends on the number of scattering orders $i$ summed and the cost of evaluating the phase function convolution [S1, unofficial]. For Henyey-Greenstein, phase function evaluation is $O(1)$ per pixel per order [G]. The method avoids expensive Monte Carlo integration for multiple scattering but requires precomputation or storage of phase function variants [S1, unofficial]. Memory complexity requires storing radiance images on the viewing cube faces and precomputed phase function parameters for each pixel [S1, unofficial]. Strengths include efficiency for forward-scattering media like clouds where the Poisson approximation holds well, and analytical convolution for Henyey-Greenstein simplifies implementation [S1, unofficial]. Limitations include accuracy degradation when the directional change assumption fails, and the approximation is less valid for large $\ell$ unless modified by approaches like the Tessendorf and Wasson method [S1, unofficial][S2].

## Background
The method originates from work on diffusion and multiple anisotropic scattering for global illumination in clouds [S1, unofficial]. It leverages the Poisson distribution to model scattering event counts and the analytical properties of the Henyey-Greenstein phase function to simplify convolution [S1, unofficial]. The Tessendorf and Wasson variant provides a correction for the angular spread of the phase function as the number of scattering events increases, derived from WKB approximation concepts [S2].

## Sources
[S1] Diffusion and multiple anisotropic scattering for global illumination in clouds, https://digital.library.unt.edu/ark:/67531/metadc1410406/?q=multiple scattering rendering, fetched 2026-10-29 (unofficial)
[S2] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
