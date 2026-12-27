# Photon Beam Tracing

Also called: Photon beams

## Overview
Photon Beam Tracing is a volumetric radiance estimation method where photon paths are stored as beam segments rather than points, enabling density estimation via beam intersection [S1]. It differs from standard volumetric photon tracing by storing beam segments up to the point of intersection with solid objects, rather than discarding the photon upon contact [S1].

## How it works
**Inputs and Outputs:** Photons are shot from light sources into the scene [S1]. The output is a photon beams map containing beam segments and their associated radiance information [S1].

**Data Structures:** Not given in the sources. The photon beams map stores beam segments wherever standard volume photons are stored, containing a superset of the information in a standard photon map [S1]. Each segment is defined by a start point originating at the light source or a previous scattering event, and an end point at the next scattering event or solid object intersection [S1].

**Steps:**
1. **Photon Shooting:** Shoot photon paths from light sources into the scene [S1].
2. **Propagation & Storage:** Propagate the photon through the participating medium [S1]. The photon shooting preprocess remains almost completely unchanged from standard volumetric photon tracing, with beam segments stored at each interaction point [S1].
3. **Object Intersection:** If the photon path intersects a solid object before reaching its propagation distance limit, calculate the intersection point [S1]. Store a beam segment from the current position to the intersection point [S1]. Unlike standard volumetric photon tracing which discards the photon upon object intersection, photon beam tracing retains this segment [S1].
4. **Termination:** If the photon reaches its propagation distance limit without intersecting an object or scattering, store the final segment [S1].

**Formulas:** Not given in the sources.

**Parameters:**
* **Beam Radius:** The radius of the cylindrical kernel used for density estimation [S1].
* **Propagation Distance:** The maximum distance a photon travels before being terminated or stored as a segment [S1].

**Edge Cases and Pitfalls:**
* **Fixed Beam Width:** Choosing a single blurring width that works well for the whole domain is often impossible [S1]. Adaptive beam width is a known challenge [S1].
* **Density Estimation:** To estimate radiance at a query point, a Beam × Point 3D estimate is used [S1]. This involves determining the local density of beams intersecting or near the query point [S1]. The theory assumes an abstract, fixed blurring kernel, which can be implemented by interpreting each photon beam as a cylinder of a specified radius [S1]. A minor modification to the standard Point × Point 3D beam radiance estimate (BRE) is required to obtain the Beam × Point 3D estimate [S1].

## Subtopics

### Volume Photon Map Lookup
Volume Photon Map Lookup is the process of estimating inscattering contribution during eye ray traversal using the pre-computed volume photon map [S2, unofficial]. For each step during eye ray traversal, a lookup is performed in the volume photon map [S2, unofficial]. Unlike surface photon map lookups which always use final gathering, volume photon map lookups are performed without a final gather step [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Captures light transport up to object boundaries, providing more complete information about indirect illumination near surfaces [S1]. It allows for efficient implementation of standard Point × Point 3D and Beam × Point 2D beam radiance estimates (BRE) [S1].
* **Limitations:** Density estimation is more complex than point-based methods due to the need to handle beam intersections and potentially varying beam widths [S1]. Fixed beam widths may lead to inaccurate estimates in regions with varying photon densities [S1].
* **When to use:** Scenes with participating media and solid objects where light transport near boundaries is important [S1].
* **When not to use:** Not given in the sources.

## Background
Photon Beam Tracing was introduced by [S1] as a comprehensive theory for volumetric radiance estimation using photon points and beams. It extends standard volumetric photon mapping by incorporating beam segments [S1]. The method can be easily integrated into existing volumetric photon mapping implementations [S1].

## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26
[S2] CS348b Final Project - Rendering Underwater Scenes, http://www.graphics.stanford.edu/courses/cs348b-competition/cs348b-04/underwater/index.html, fetched 2026-10-30 (unofficial)
