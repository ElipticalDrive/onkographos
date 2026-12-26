# Low Volume Resolution-based Prediction

Also called: LVRP

## Overview
Low Volume Resolution-based Prediction (LVRP) estimates the rendering time of a high-resolution volume dataset by rendering the same data at a significantly lower resolution and applying a linear transformation to the measured time [S1, unofficial]. It differs from its siblings, such as ENTIRE, which use deep learning to capture non-linear effects, by relying on a simple linear scaling model derived from the correlation between rendering times at different resolutions [S1, unofficial].

## How it works
**Inputs:** Volume dataset $V$, rendering parameters $P$ (transfer function, camera, ray step size), and pre-computed linear scaling coefficient $\alpha$ and bias $\beta$ [S1, unofficial].

**Outputs:** Predicted rendering time $T_{pred}$ for the target high resolution [S1, unofficial].

**Data Structures:** Not given in the sources.

**Steps:**
1. Downsample $V$ to a fixed low resolution of $64^3$ voxels [S1, unofficial].
2. Render the downsampled volume using identical rendering parameters $P$ [S1, unofficial].
3. Measure the actual rendering time $T_{low}$ [S1, unofficial].
4. Compute the predicted time using the linear model [S1, unofficial]:

**Formulas:**
$$ T_{pred} = \alpha \cdot T_{low} + \beta $$
where $T_{pred}$ is the predicted high-resolution time, $\alpha$ is the scaling coefficient, $T_{low}$ is the measured low-resolution time, and $\beta$ is the bias [S1, unofficial].

**Parameters:** The low resolution is fixed at $64^3$ voxels [S1, unofficial]. The coefficients $\alpha$ and $\beta$ are determined offline by rendering the same scenes at both low ($64^3$) and high resolutions with identical parameters, then fitting a linear regression model to the observed time pairs $(T_{low}, T_{high})$ [S1, unofficial].

**Pitfalls:** Volume downsampling discards fine-scale structural features that significantly influence raycasting performance, leading to limited predictive capability for complex datasets such as cosmology simulations [S1, unofficial].

## Subtopics

### [ENTIRE](17899-entire.md)
A deep learning-based method that decouples feature extraction from time prediction, capturing non-linear effects and generalizing across hardware without manual adjustment.

## Operating characteristics
The method renders at $64^3$ and applies a linear transformation [S1, unofficial]. Performance is significantly worse than learning-based methods like ENTIRE, particularly for datasets with complex timing behavior or fine-scale structures [S1, unofficial]. Accuracy degrades on datasets where fine-scale features dominate rendering cost, such as cosmology simulations [S1, unofficial]. Different renderers and compute architectures exhibit varying characteristics, with some showing higher RMSE due to more complex timing behavior [S1, unofficial].

## Background
LVRP was introduced as a baseline method in the study of volume rendering time prediction, specifically within the context of optimizing rendering workloads for in situ visualization [S1, unofficial]. It exploits the correlation between rendering times at different volume resolutions to provide a computationally cheap estimate for adaptive rendering scenarios [S1, unofficial].

## Sources
[S1] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
