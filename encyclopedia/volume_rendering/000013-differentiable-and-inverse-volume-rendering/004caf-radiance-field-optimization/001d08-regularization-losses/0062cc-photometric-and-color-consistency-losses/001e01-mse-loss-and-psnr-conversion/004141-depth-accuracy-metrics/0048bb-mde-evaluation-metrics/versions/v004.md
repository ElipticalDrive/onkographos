# MDE evaluation metrics
Also called: Depth consistency metrics, Monocular Depth Estimation metrics

## Overview
This family comprises quantitative metrics used to evaluate the accuracy of predicted depth maps against ground truth, as well as consistency metrics for multi-view alignment in Monocular Depth Estimation (MDE) [S1, unofficial]. It distinguishes itself from sibling metrics by including scene-level consistency scaling factors that evaluate view consistency without per-frame fitting [S1, unofficial].

## Shared principles
The family operates on a set of pixels $p$ in an image $I$, comparing a predicted depth map $\bar{D}$ against a ground truth depth map $D^{GT}$ [S1, unofficial]. Common metrics include:
*   **AbsRel (Mean Absolute Relative Error):**
    $$ \text{AbsRel} = \frac{1}{|I|} \sum_{p \in I} \frac{| \bar{D}(p) - D^{GT}(p) |}{D^{GT}(p)} $$
*   **SqRel (Mean Squared Relative Error):**
    $$ \text{SqRel} = \frac{1}{|I|} \sum_{p \in I} \frac{| \bar{D}(p) - D^{GT}(p) |^2}{D^{GT}(p)} $$
*   **RMSE (Root Mean Squared Error):**
    $$ \text{RMSE} = \sqrt{ \frac{1}{|I|} \sum_{p \in I} | \bar{D}(p) - D^{GT}(p) |^2 } $$
*   **RMSE log:**
    $$ \text{RMSE log} = \sqrt{ \frac{1}{|I|} \sum_{p \in I} | \log \bar{D}(p) - \log D^{GT}(p) |^2 } $$

For multi-view consistency, a single scene-level scaling factor $s$ is computed for a set of images $S$ belonging to a single scene, where $N = |S|$ [S1, unofficial]:
$$ s = \frac{1}{N} \sum_{I_i \in S} \text{median}(D_i^{GT} / \bar{D}_i) $$
This factor is used to evaluate view consistency of MDE models rather than fitting each frame to ground truth individually [S1, unofficial].

## Subtopics

### [AUSE Metric (Area Under the Sparsification Error)](21669-ause-metric-area-under-the-sparsification-error.md)
Evaluates uncertainty quantification quality by measuring how effectively a ranking scalar allows the average error to improve when least trustworthy voxels are discarded [G]. Choose when assessing calibration of uncertainty rather than just error magnitude [G].

### [Depth Accuracy Metrics](10453-depth-accuracy-metrics.md)
Metrics used to evaluate depth prior quality, specifically ABSREL and RMSE [G]. Choose for standard point-wise depth accuracy evaluation [G].

## Background
These metrics are standard for evaluating Monocular Depth Estimation (MDE) models in computer vision [G]. The scene-level consistency scaling factor was proposed to evaluate view consistency across multiple images in a single scene without per-frame fitting [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
