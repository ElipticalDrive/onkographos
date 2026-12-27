# FogSettings
## Overview
FogSettings is a configuration class that defines parameters for area-based fog rendering, specifically supporting fog volumes and indoor zones along the view ray [S1, unofficial]. It solves the problem of efficiently integrating volumetric lighting through complex, hard-edged geometric boundaries by limiting ray traversal cost via a maximum regions-per-ray cap and a cull distance [S1, unofficial]. It is distinct from general smoke settings by focusing on closed-form integration of homogeneous regions and handling occlusion between indoor and outdoor environments [S1, unofficial].

## Shared principles
The family operates on the principle of dividing the view ray into discrete regions (volumes) and integrating radiance transfer within each region [S1, unofficial]. Integration uses a maximum of `regionsPerRay` (typically ≤ 16) and a `cullDistance` beyond which regions are omitted [S1, unofficial]. The integration is performed in homogeneous steps (Hillaire 2015), which is exact for hard-edged uniform regions [S1, unofficial]. The system supports indoor zones that dim outdoor light, ensuring that in-scattering comes only from the relevant outdoor part of the ray when viewed from inside [S1, unofficial].

## Subtopics
Not given in the sources.

## Background
The method was introduced in the "atmosphere-fog" project, which implements area-based fog, fog volumes, and indoor zones along the view ray [S1, unofficial]. The build logic was part of version 0.19.0, involving shading hooks that rebuild the engine's shading with the hook [S1, unofficial]. The implementation includes GPU tests validated against closed-form values, such as emissive walls on black [S1, unofficial]. A known approximation is that the sun's shadows are not in the media, meaning no light shafts are produced [S1, unofficial].

## Sources
[S1] atmosphere-fog: area-based fog, fog volumes and indoor zones along the view ray, https://github.com/true-sim/effects-atmosphere/pull/5, fetched 2026-11-08 (unofficial)
