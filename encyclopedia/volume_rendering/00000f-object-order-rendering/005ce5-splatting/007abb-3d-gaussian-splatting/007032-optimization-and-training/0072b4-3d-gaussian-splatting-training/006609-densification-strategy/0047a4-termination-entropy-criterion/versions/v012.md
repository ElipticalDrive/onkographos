# Termination entropy criterion
## Overview
The termination entropy criterion is a metric used in active 3D reconstruction to calculate information gain and determine when to stop adding viewpoints or refining a scene representation [S1, unofficial]. It sets itself apart from projection-based metrics by monitoring the internal entropy of the radiance field, allowing agents to explore more diverse viewpoints and build better 3D models with a limited number of viewpoints compared to baselines like DVGO [S1, unofficial].
## How it works
**Inputs and Outputs:**
* **Input:** Not given in the sources.
* **Output:** Not given in the sources.
**Data Structures:**
* Not given in the sources.
**Numbered Steps:**
1. Not given in the sources.
**Formulas:**
* Not given in the sources.
**Parameters:**
* Maximum number of viewpoints: 10 in the reported experiments [S1, unofficial].
**Edge Cases:**
* Not given in the sources.
## Subtopics

### [SAES (Sliding-Window-Averaged Early Stopping)](17544-saes-sliding-window-averaged-early-stopping.md)
SAES is an intrinsic training termination criterion for 3D Gaussian Splatting that prevents over-training and the accumulation of needle-like primitives caused by null-space ambiguity in sparse-view reconstruction. It sets itself apart from projection-based metrics by monitoring internal Gaussian population dynamics rather than external render quality, and is chosen when sparse-view reconstruction risks overfitting or geometric ambiguity.

## Operating characteristics
* **Performance:** Performs consistently better than baselines across all scenes in the NeRF-Synthetic dataset [S1, unofficial].
* **Scaling:** Not given in the sources.
* **Strengths:** Effective for active mapping and planning with limited views; avoids over-training artifacts [S1, unofficial].
* **Limitations:** Not given in the sources.
## Background
The criterion is used in the context of active 3D reconstruction to optimize scene representations in an online fashion by adding new observations, contrasting with offline training methods like DVGO [S1, unofficial]. It was introduced in the ActiveRMAP framework [S1, unofficial].
## Sources
[S1] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
