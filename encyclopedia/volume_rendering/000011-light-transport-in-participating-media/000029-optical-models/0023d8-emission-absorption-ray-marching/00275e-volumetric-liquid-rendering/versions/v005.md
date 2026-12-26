# Volumetric Liquid Rendering

Also called: Simulation of scattering effects in a participating medium (liquid)

## Overview
Volumetric Liquid Rendering simulates the scattering effects of a participating medium (liquid) defined as the region enclosed by liquid-air and liquid-glass boundary surfaces [S2, unofficial]. The liquid is typically illuminated from below and masked by the depth of a surrounding medium such as wax [S1, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources.

**Data Structures:**
* **Volumetric Body:** Implicitly defined as the region enclosed between the liquid-air and liquid-glass boundary surfaces [S2, unofficial].
* **Volumetric Photon Map:** Stores photon interaction points to estimate indirect illumination and multiple scattering [S2, unofficial].

**Steps:**
1. Trace a ray from the camera. If it intersects a volumetric surface, determine reflection or refraction according to Fresnel and Snell equations [S2, unofficial].
2. If the ray refracts into the liquid, execute a ray-marching procedure along the refracted segment within the volumetric body [S2, unofficial].
3. For each differential segment of the ray, gather direct illumination incident on that segment [S2, unofficial].
4. Attenuate the incoming radiance by the distance the light ray travels within the volumetric body [S2, unofficial].
5. Simulate multiple scattering (indirect illumination) using the volumetric photon map [S2, unofficial]. Photons are emitted from light sources, and the distance to the next interaction is stochastically chosen according to the extinction coefficient of the medium [S2, unofficial]. At each interaction point, the probability of scattering versus absorption is given by the albedo, and the scattered direction is computed by importance-sampling the phase function [S2, unofficial].
6. Handle boundary misses by performing a reverse ray trace in the opposite direction to check if a surface was missed on the way out [S2, unofficial].

**Formulas:** Not given in the sources.

**Parameters:** Extinction coefficient, albedo, and phase function are used to govern photon interactions and attenuation [S2, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:** Defining the volume by enclosed boundary surfaces causes issues with the standard epsilon hack, where surfaces are missed if they are too close to the ray start point (e.g., at liquid edges or near boundaries) [S2, unofficial]. The reverse ray trace check required to resolve these misses is expensive and significantly slows down rendering [S2, unofficial].

## Subtopics

### Height Field Ray-Casting
A ray-casting method based on a height field (a 2D grid containing elevation in each cell) used for real-time rendering of liquid volumes [S3, unofficial]. It allows handling of reflections, refractions, and complex effects like light absorption, refracted shadows, and caustics [S3, unofficial]. Used by [BD06] [S3, unofficial].

## Operating characteristics
* **Complexity:** High, due to ray-marching within the volume and potential reverse ray traces for boundary checks [S2, unofficial].
* **Performance:** The reverse ray trace check significantly slows down volumetric rendering [S2, unofficial].
* **Strengths:** Accurately simulates scattering and caustics in participating media [S2, unofficial].
* **Limitations:** Boundary definition issues require expensive fallback checks [S2, unofficial].

## Background
The method is described in a project report by Ong [S2, unofficial] and implemented in a lava lamp simulation [S1, unofficial]. The concept of using height fields for real-time liquid volume rendering was previously explored by [BD06] [S3, unofficial].

## Sources
[S1] Étape 4 : surface de cire raymarchée et liquide volumique, https://github.com/nathanddrl/lava-lamp/pull/4, fetched 2026-10-27 (unofficial)
[S2] 348B Project Report, http://www-graphics.stanford.edu/courses/cs348b-competition/cs348b-02/ong/, fetched 2026-10-30 (unofficial)
[S3] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
