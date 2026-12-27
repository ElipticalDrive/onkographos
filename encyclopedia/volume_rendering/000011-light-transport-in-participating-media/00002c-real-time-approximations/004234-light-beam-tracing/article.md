# Light Beam Tracing
## Overview
Light Beam Tracing approximates light transport in participating media by representing light paths as expanding geometric beams rather than discrete rays [S1]. It simulates light shafts within complex refractive volumetric boundaries defined by triangle meshes [S1]. Unlike ray aggregation methods, it defers explicit ray sampling until the final evaluation step [S1].
## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.
**Steps:** The exact algorithmic steps are Not given in the sources. Conceptually, beams propagate through participating media, intersect polygonal boundaries, and accumulate in-scattered radiance [S1].
**Formulas:** The eye radiance is computed as:
$$ L(x_c \leftarrow \omega_c) = L(x_s \leftarrow \omega_c) + L_i(x_{tc} \leftarrow \omega_c) $$
where $L(x_c \leftarrow \omega_c)$ is the eye radiance, $L(x_s \leftarrow \omega_c)$ is the surface radiance, and $L_i(x_{tc} \leftarrow \omega_c)$ is the accumulated in-scattered radiance along the view ray [S1].
**Parameters:** Beam expansion rate, maximum beam depth, and scattering integration details are Not given in the sources.
**Edge Cases and Pitfalls:**
*   **Area Lights:** The method cannot easily handle area light sources [S1].
*   **Artifacts:** The technique suffers from blurring or approximation artifacts due to geometric aggregation [S1].
*   **Geometry Limitation:** It fits only polygonal objects and cannot directly handle arbitrary volumetric data structures without boundary approximation [S1].
## Subtopics

### [Beam Tracing](12801-beam-tracing.md)
Beam tracing represents a thick ray as a pyramid or frustum to shoot several rays at once, creating new beams at polygon surfaces. It differs from ray aggregation by deferring explicit ray sampling until the final step, making it competitive with frustum-based tracers for eye and shadow rays. It fits only polygonal objects, so it is chosen when scenes are defined by triangle meshes rather than raw volumetric grids.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Can produce light shafts within complex refractive volumetric boundaries [S1].
*   **Limitations:** Cannot easily handle area light sources [S1]. Suffers from blurring or approximation artifacts [S1]. Performance is tied to the geometric complexity of the boundary mesh [S1].
*   **When to use:** Suitable for scenes with complex refractive volumetric boundaries defined by triangle meshes [S1].
*   **When not to use:** Unsuitable for scenes requiring area light simulation or direct handling of arbitrary volumetric data structures [S1].
## Background
Introduced in the 2010 SIGGRAPH paper "A comprehensive theory of volumetric radiance estimation using photon points and beams" [S1]. It is used to simulate light paths within participating media and produce light shafts within complex refractive volumetric boundaries [S1].
## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26
