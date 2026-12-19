# Interpolation Functions for Resampling

Also called: Cubic-spline

## Overview
Interpolation functions for resampling are mathematical functions used to estimate continuous values between discrete samples for edge reconstruction and shading [S1, unofficial]. They estimate the position of geometric features, such as step edges, by analyzing the re-sampled signal rather than focusing solely on grey-value reconstruction fidelity [S1, unofficial]. What sets this family apart from its siblings is the specific focus on the trade-offs between different polynomial and spline-based kernels (linear, quadratic, cubic) regarding noise sensitivity and edge location error, rather than frequency-domain optimization [S1, unofficial].

## Shared principles

## Subtopics

### Linear Interpolation
Linear interpolation uses a triangular kernel (B-spline of order 1) [G]. In the context of edge location estimation, linear interpolation performs better than cubic-spline but worse than quadratic re-sampling [S1, unofficial].

### Quadratic Re-sampling
Quadratic re-sampling uses a quadratic B-spline kernel [G]. It is noted for being less sensitive to noise in the data compared to the linear and cubic-spline functions [S1, unofficial]. Crucially, for edge location estimation, quadratic re-sampling yields the smallest edge location error among the common polynomial interpolators [S1, unofficial].

### Cubic-Spline Interpolation
Cubic-spline interpolation uses a cubic B-spline kernel [G]. While often considered the "best" for general grey-value reconstruction smoothness, it causes overshoot, producing negative values in step responses [S1, unofficial]. This is invalid for MR data due to the complex modulus operator in reconstruction, as negative values are physically impossible in magnitude images [S1, unofficial]. Furthermore, cubic-spline interpolation yields the largest edge location error when estimating step edges via mean thresholding [S1, unofficial].

### Edge location estimation via mean thresholding
#### definition
Estimates the position of a 1D step edge by finding the coordinate where the re-sampled grey-value equals the arithmetic mean of the grey-values on both sides of the step [S1, unofficial].

#### step
1. Re-sample discrete samples across the step using an interpolation function [S1, unofficial].
2. Compute the mean of the grey-values on the low and high sides of the step [S1, unofficial].
3. Locate the coordinate where the re-sampled curve intersects this mean value [S1, unofficial].

#### comparison
Quadratic re-sampling yields the smallest edge location error, linear interpolation performs better than cubic-spline but worse than quadratic, and cubic-spline interpolation yields the largest error [S1, unofficial].

## Background
The analysis of these interpolation functions in the context of edge reconstruction and medical imaging (specifically CT and MR) focuses on the accuracy of the estimated location of the step edge rather than the best reconstruction of grey-values [S1, unofficial]. The work highlights that while cubic-spline is often preferred for visual smoothness, it introduces significant artifacts in geometric accuracy (edge location) and violates physical constraints in magnitude-based modalities like MRI [S1, unofficial]. The error in edge location estimation grows approximately with the third power of the sample distance, leading to visible ripple artifacts on oblique surfaces if the sample distance is too large relative to the point-spread function width [S1, unofficial].

## Sources
[S1] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
