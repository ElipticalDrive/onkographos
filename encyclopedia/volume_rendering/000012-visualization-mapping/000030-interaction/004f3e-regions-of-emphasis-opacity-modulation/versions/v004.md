# Regions of Emphasis (Opacity Modulation)
Also called: Focus + context opacity modulation

## Overview
Regions of Emphasis (Opacity Modulation) is a focus + context technique that enhances the perception of specific volumetric features by modulating opacity based on a user-defined region of density values [S1, unofficial]. It solves occlusion in dense volumes by emphasizing selected density ranges while suppressing surrounding context, distinguishing itself from geometric deformation methods by preserving the original spatial structure [S1, unofficial].

## How it works
**Inputs and Outputs:**
Input: A volume dataset with density values $\rho$, a transfer function mapping density to color and initial opacity, and a user-defined region of emphasis defined by a density range $[\rho_{min}, \rho_{max}]$ [S1, unofficial]. Output: A rendered image where features within $[\rho_{min}, \rho_{max}]$ retain high opacity, and features outside this range have reduced opacity [S1, unofficial].

**Data Structures:**
Volume data (a 3D grid of scalar density values) [G]. Transfer function mapping $\rho$ to color $C$ and base opacity $\alpha_{base}$ [G]. Emphasis mask defining $[\rho_{min}, \rho_{max}]$ [S1, unofficial].

**Steps:**
1. User Selection: The user defines the region of emphasis by selecting a range of density values $[\rho_{min}, \rho_{max}]$ [S1, unofficial].
2. Opacity Calculation: For each sample point with density $\rho$, the final opacity $\alpha_{final}$ is computed [S1, unofficial]. If $\rho \in [\rho_{min}, \rho_{max}]$, $\alpha_{final} = \alpha_{base}$ [S1, unofficial]. If $\rho \notin [\rho_{min}, \rho_{max}]$, $\alpha_{final}$ is decreased by a suppression factor [S1, unofficial]. [G] Standard implementations use a binary mask or smooth falloff: $\alpha_{final} = \alpha_{base} \cdot (\mathbb{I}(\rho \in [\rho_{min}, \rho_{max}]) + \epsilon \cdot \mathbb{I}(\rho \notin [\rho_{min}, \rho_{max}]))$, where $\epsilon \in [0, 1)$ controls context visibility.
3. Rendering: The volume is rendered using standard volume rendering techniques with the modified opacity values [S1, unofficial].

**Parameters:**
Region of Emphasis: Defined by $[\rho_{min}, \rho_{max}]$ [S1, unofficial]. Typical values: Not given in the sources. Suppression Factor: The degree to which out-of-range opacities are reduced [G].

**Edge Cases and Pitfalls:**
Precision: Density values near the boundaries $\rho_{min}$ and $\rho_{max}$ may cause sharp transitions [G]. Implementers should consider using a smooth transition function near the boundaries to avoid aliasing artifacts [G].

## Subtopics

### [ClearView](14255-clearview.md)
ClearView is a focus + context technique that enhances perception of specific volumetric features by modulating opacity of segmented layers based on their importance relative to a user-defined focus region. It solves occlusion in dense volumes by rendering layers in a first pass and adjusting transparency in a second pass, distinguishing itself from single-pass methods by explicitly separating layer rendering from opacity modulation.

### [Feature Isolation](17578-feature-isolation.md)
Feature Isolation is a focus + context technique that emphasizes a specific feature by reducing color saturation or opacity of nearby non-target features. It extends standard opacity modulation by applying simultaneous color saturation reduction to achieve finer visual separation of complex or bifurcated structures.

### Temporal Opacity Modulation
Temporal Opacity Modulation is a technique to view the approximate time-history of a feature in a single image by presenting instances from previous time-steps with transparency and blurriness increasing backwards in time [S2, unofficial]. It visualizes time-varying data by presenting multiple time-instances of a feature at once, with older instances indicated by reduced color saturation, increased transparency, or line rendering [S2, unofficial]. The steps involve identifying instances from previous time-steps, presenting them at corresponding locations, and increasing transparency and blurriness for instances further back in time [S2, unofficial]. Alternatively, it presents multiple time-instances and applies reduced color saturation, increased transparency, or line rendering for older instances [S2, unofficial].

## Operating characteristics
Time complexity: Not given in the sources.
Memory complexity: Not given in the sources.
Strengths: Preserves the original spatial structure of the volume [S1, unofficial].
Limitations: Relies on the user's ability to select the correct density range [S1, unofficial].
When to use: When the user wants to highlight specific features based on their scalar values without altering the geometry [S1, unofficial].
When not to use: Not given in the sources.

## Background
Regions of Emphasis (Opacity Modulation) is a focus + context technique that uses opacity modulation based on a user-defined region of density values to emphasize features of interest while maintaining overall volume context [S1, unofficial]. It is classified within the broader family of illustrative visualization methods [S1, unofficial].

## Sources
[S1] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
[S2] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
