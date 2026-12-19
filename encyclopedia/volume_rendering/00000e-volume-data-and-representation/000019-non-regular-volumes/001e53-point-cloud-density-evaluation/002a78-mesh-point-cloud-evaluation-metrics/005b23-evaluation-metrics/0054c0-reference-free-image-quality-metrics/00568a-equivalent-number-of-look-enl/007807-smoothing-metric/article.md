# Smoothing Metric
Also called: Filter Quality Metric, Fourier Smoothing Metric

## Overview
The Smoothing Metric is a quantitative measure of filter quality representing smoothing, defined as one minus the normalized energy of the filter's Fourier transform within the Nyquist region [S1]. It evaluates reconstruction filters by measuring the difference between a particular filter and an ideal filter inside the Nyquist region in terms of energy [S1].

## How it works
**Inputs and Outputs**
- Input: A reconstruction filter kernel $h$ [S1].
- Output: A scalar value $S(h)$ representing the smoothing quality [S1].

**Data Structures**
- The filter $h$ is represented as a function or discrete array [S1].
- The Nyquist region $R_N$ is the frequency domain volume bounded by the Nyquist limits [S1].

**Steps**
1. Compute the Fourier transform $\hat{h}$ of the filter kernel $h$ [S1].
2. Define the Nyquist region $R_N$ as the frequency domain volume bounded by the Nyquist limits [S1].
3. Compute the frequency-space volume $|R_N|$ of the Nyquist region [S1].
4. Integrate the squared magnitude $|\hat{h}|^2$ over the region $R_N$ [S1].
5. Normalize the integral by dividing by $|R_N|$ [S1].
6. Subtract the result from 1 to obtain $S(h)$ [S1].

**Formulas**
The smoothing metric $S(h)$ is calculated as [S1]:
$$S(h) = 1 - \frac{1}{|R_N|} \int_{R_N} |\hat{h}|^2 dV$$
Where:
- $\hat{h}$ is the Fourier transform of the filter $h$ [S1].
- $R_N$ is the Nyquist region in frequency space [S1].
- $|R_N|$ is the frequency-space volume of $R_N$ [S1].
- $dV$ is the infinitesimal volume element in $R_N$ [S1].
- The term $\frac{1}{|R_N|} \int_{R_N} |\hat{h}|^2 dV$ represents the average energy of the filter's frequency response within the Nyquist region [S1].

**Parameters**
The metric measures the difference between a particular filter and an ideal filter inside the Nyquist region in terms of energy [S1]. The source does not specify exact normalization constants or ideal filter energy values [S1].

**Edge Cases and Pitfalls**
Not given in the sources.

## Subtopics

### Postaliasing Metric
A quantitative measure of filter quality representing postaliasing, defined as the normalized energy of the filter's Fourier transform outside the Nyquist region [S1]. It is calculated as $P(h) = \frac{1}{|R_N|} \int_{\overline{R_N}} |\hat{h}|^2 dV$, where $\overline{R_N}$ is the complement of the Nyquist region $R_N$ [S1]. This metric evaluates how much high-frequency energy leaks outside the passband [S1].

## Operating characteristics
- **Complexity**: Not given in the sources.
- **Strengths**: Provides a direct frequency-domain assessment of filter quality, separating smoothing (passband energy) from postaliasing (stopband energy) [S1].
- **Limitations**: Simple $L^2$ norms of differences from an ideal filter are not appropriate goals for filter evaluation [S1]. It does not directly account for spatial domain artifacts like ringing (overshoot), which is covered by the Overshoot Metric [S1].
- **Use Cases**: Not given in the sources.

## Background
The metric was introduced in the paper "An Evaluation of Reconstruction Filters for Volume Rendering" (1994) [S1]. The authors proposed separate metrics for smoothing, postaliasing, and overshoot to evaluate reconstruction filter quality, arguing that simple $L^2$ norms of differences from an ideal filter are not appropriate goals [S1].

## Sources
[S1] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
