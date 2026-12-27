# Jiang et al. Acceleration Structure
Also called: JRZ*16 method

## Overview
The Jiang et al. acceleration structure [S1] is a hybrid object-order and image-order method designed to efficiently locate active cells for both direct and indirect volume visualization [S1]. It differs from pure image-order ray casting by leveraging a hierarchical structure to accelerate active cell identification, while remaining dependent on rendering resolution like other hybrid approaches [S1].

## How it works
**Inputs:** Scalar volume data and rendering parameters [S1].
**Outputs:** Rendered image with active cells computed via ray marching [S1].
**Data structures:** Not given in the sources.
**Formulas:** Not given in the sources.
The method builds on [Hierarchical Data Structures](15869-hierarchical-data-structures.md) [G]. Traversal begins at the root and determines intersected children by comparing the ray position to the node center [G].
1. **Structure Construction:** Build an acceleration structure from the volume data to identify active cells [S1].
2. **Ray Traversal:** For each pixel, cast a ray into the volume and traverse the hierarchy starting from the root [G].
3. **Active Cell Identification:** Use the structure to efficiently locate active cells intersected by the ray [S1].
4. **Ray Marching:** Once active cells are located, perform ray marching within those regions to compute the final color [S1].
**Parameters:**
Hierarchy depth: Not given in the sources.
Threshold for "active": Not given in the sources.
**Edge cases:**
Resolution dependence: As a hybrid approach, performance and behavior depend on the rendering resolution [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Exact traversal and construction pseudocode not provided in the sources.
```

## Subtopics

### IsoBAS Acceleration Structure
An acceleration structure introduced by Liu et al. [LCD15] for faster identification of active cells with less memory overhead than previous methods [S1]. It is chosen when memory efficiency and rapid active cell identification are prioritized over other hierarchical variants.

## Operating characteristics
* **Complexity:** Not given in the sources.
* **Performance:** Efficiently locates active cells for direct and indirect visualization [S1].
* **Scaling:** Dependent on rendering resolution due to its hybrid object-order and image-order classification [S1].
* **Strengths and limitations:** Provides efficient active cell identification but incurs resolution-dependent performance characteristics [S1].
* **Use cases:** Direct and indirect volume visualization where active cell identification is a bottleneck [S1].

## Background
The method was proposed by Jiang et al. [JRZ*16] as part of research into efficient volume rendering techniques [S1]. It is situated in the context of hybrid rendering approaches that combine object-order preprocessing with image-order rendering [S1].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
