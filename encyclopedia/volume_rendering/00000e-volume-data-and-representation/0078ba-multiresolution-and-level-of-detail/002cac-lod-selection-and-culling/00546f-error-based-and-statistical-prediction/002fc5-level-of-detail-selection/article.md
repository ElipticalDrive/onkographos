# Level-of-Detail Selection


## Overview
Level-of-Detail Selection is an algorithm that uses an image-based quality metric to select levels of detail for rendering large volumetric data, thereby improving image quality [S1]. It builds on [Error-based and Statistical Prediction](15224-error-based-and-statistical-prediction.md) by prioritizing visual fidelity metrics over purely statistical or time-based heuristics [G].

## How it works
The method evaluates the visual impact of LOD changes using an image-based quality metric to determine the optimal LOD assignment [S1].

**Inputs and Outputs:**
*   **Input:** Large volumetric dataset, current LOD hierarchy, image-based quality metric function [S1].
*   **Output:** Selected LOD for each data block or primitive [S1].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  Compute the image-based quality metric for candidate LODs [S1].
2.  Select the LOD that maximizes quality within the defined constraints [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Residual-Proxy Adaptive Selector
An adaptive LOD selection method using residual proxies to recover quality over fixed threshold methods at comparable primitive counts [S2, unofficial]. On the 'garden' scene, it recovers 0.49 dB over the fixed threshold at a comparable primitive count (1.05×) [S2, unofficial]. On the city-scale model, $c=4$ renders 68% of the primitives at −0.05 dB loss [S2, unofficial]. The aerial model (city) has a wider near-lossless window than the garden model because it is already tessellated at its training viewing distance, exhausting sub-pixel redundancy at small $c$, leaving surplus in super-pixel collapse [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Wang et al. developed this level-of-detail selection algorithm using an image-based quality metric for GPU-based raycasting pipelines to render large volumetric data and improve image quality [S1].

## Sources
[S1] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S2] Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD, https://arxiv.org/abs/2610.03162, fetched 2026-10-29 (unofficial)
