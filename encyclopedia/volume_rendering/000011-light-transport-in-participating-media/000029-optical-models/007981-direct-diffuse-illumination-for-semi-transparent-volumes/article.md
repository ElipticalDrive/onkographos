# Direct Diffuse Illumination for Semi-Transparent Volumes
Also called: Direct Diffuse Illumination

## Overview
A method to enable direct diffuse illumination for semi-transparent volume rendering [S1, unofficial][S2, book]. It requires multiple passes through the rasterization hardware, which leads to a significant loss in rendering performance [S1, unofficial][S2, book].

## How it works
**Inputs and Outputs:**
Not given in the sources.

**Data Structures:**
Not given in the sources.

**Steps:**
Not given in the sources.

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Multiple passes through the rasterization hardware lead to a significant loss in rendering performance [S1, unofficial][S2, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode not provided in the sources.
```

## Subtopics
Not given in the sources.

## Operating characteristics
The method suffers from significant performance degradation due to the requirement of multiple passes through the rasterization hardware [S1, unofficial][S2, book]. This makes it less efficient than one-pass approaches that employ 3D texture hardware interpolation with software shading [S1, unofficial][S2, book].

## Background
The method was provided by Meißner et al. [S1, unofficial][S2, book]. It emerged as an alternative to early approaches that did not provide any shading, following pre-shading techniques by VanGelder and Kim [S1, unofficial][S2, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
