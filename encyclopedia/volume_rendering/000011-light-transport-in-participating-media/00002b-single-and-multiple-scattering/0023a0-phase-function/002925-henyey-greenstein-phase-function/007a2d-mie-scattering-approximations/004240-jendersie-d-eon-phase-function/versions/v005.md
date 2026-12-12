# Jendersie-d’Eon Phase Function

Also called: Jendersie-d'Eon

## Overview
The Jendersie-d’Eon phase function is a parametric model that approximates the true Mie scattering phase function of water droplets, providing a more realistic forward scattering peak than the Henyey-Greenstein phase function [S1][S2, unofficial]. It is available in the Redshift renderer specifically for cloud rendering [S2, unofficial]. It differs from its sibling, the HG-Draine Blend Mie Approximation, by focusing on water droplet optical properties rather than a general blend [G].

## How it works
The sources do not provide the explicit mathematical formula, data structures, or sampling algorithm for the Jendersie-d’Eon phase function [S1][S2, unofficial]. It is described as a newer model compared to the 1941 Henyey-Greenstein function [S1][S2, unofficial].

Inputs:
- Anisotropy parameter $g$ (or equivalent Mie parameters not detailed in sources) [S1][S2, unofficial].

Outputs:
- Scattering distribution for a given scattering angle $\theta$ [S1][S2, unofficial].

Parameters:
- Anisotropy: The sources illustrate the effect of varying anisotropy values (-0.9, 0, 0.85) but do not specify the internal parameterization of the Jendersie-d’Eon model itself [S1][S2, unofficial].

## Subtopics

### Mie Scattering Approximations
The parent category. These methods approximate the Mie phase function $F_M(\theta, g)$, focusing on forward scattering lobes in fog and clouds [G].

## Operating characteristics
- **Time and Memory Complexity**: Not given in the sources [S1][S2, unofficial].
- **Measured Performance**: Not given in the sources [S1][S2, unofficial].
- **Strengths**: Captures a more realistic forward scattering peak than Henyey-Greenstein for water droplets [S1][S2, unofficial].
- **Limitations**: Limited to specific implementations (e.g., Redshift) as per available documentation [S2, unofficial].
- **When to use**: When rendering clouds or fog where realistic Mie scattering of water droplets is required and the Henyey-Greenstein approximation is insufficient [S1][S2, unofficial].

## Background
The Henyey-Greenstein phase function is a classic model dating back to a 1941 astrophysics paper [S1][S2, unofficial]. The Jendersie-d’Eon model was introduced later as a more accurate alternative for cloud rendering in the Redshift renderer [S1][S2, unofficial].

## Sources
[S1] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S2] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
