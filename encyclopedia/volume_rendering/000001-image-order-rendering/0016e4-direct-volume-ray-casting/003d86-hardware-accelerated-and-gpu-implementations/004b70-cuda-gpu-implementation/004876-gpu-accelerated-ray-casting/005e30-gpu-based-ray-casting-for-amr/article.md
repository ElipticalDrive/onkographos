# GPU-Based Ray-Casting for AMR

Also called: Kähler et al. (2006) method

## Overview
A GPU-based ray-casting approach for Adaptive Mesh Refinement (AMR) data that supports complex light models with wavelength-dependent absorption [S1, unofficial][S2, unofficial]. It improves rendering quality considerably compared to slicing-based approaches [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** AMR dataset [S1, unofficial][S2, unofficial].
*   **Output:** Rendered image [S1, unofficial][S2, unofficial].

**Data Structures:**
Not given in the sources [S1, unofficial][S2, unofficial].

**Steps:**
1.  Implement ray-casting on the GPU [S1, unofficial].
2.  Support a complex light model with wavelength-dependent absorption [S1, unofficial][S2, unofficial].

**Formulas:**
Not given in the sources [S1, unofficial][S2, unofficial].

**Parameters:**
*   Wavelength-dependent absorption coefficients: Not given in the sources [S1, unofficial][S2, unofficial].

**Edge cases and pitfalls:**
Not given in the sources [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Not given in the sources.
```

## Subtopics

## Operating characteristics
*   **Time and memory complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Measured performance:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Strengths and limitations:** Improves rendering quality considerably compared to slicing-based approaches [S2, unofficial]. Supports a more complex light model with wavelength-dependent absorption [S1, unofficial][S2, unofficial].
*   **When to use it:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **When not:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
Kähler et al. (2006) implemented this GPU-based ray-casting approach for AMR data [S1, unofficial][S2, unofficial]. It builds on the re-accelerated volume rendering approach by Kähler & Hege (2002) [S1, unofficial][S2, unofficial]. To enhance depth perception, rendered images are augmented with a background that is obtained by rendering a particle simulation of the formation of the early universe [S1, unofficial][S2, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
