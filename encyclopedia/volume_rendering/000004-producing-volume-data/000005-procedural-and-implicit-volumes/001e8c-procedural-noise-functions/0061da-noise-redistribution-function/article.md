# Noise Redistribution Function

Also called: Color spline (conceptual analog), Noise Redistribution, Redistribution function

## Overview
The Noise Redistribution Function is a technique to control a single noise layer by applying a piecewise-defined mapping function to the noise result, altering its value distribution from the typical Gaussian-like shape to an arbitrary distribution [S1, unofficial]. It allows procedural noise to match the statistical distribution of reference data, such as a height map, without changing the underlying spatial frequency or pattern of the noise [S1, unofficial]. Unlike simple power functions or linear scaling, which offer limited control, this method provides fine-grained control over the histogram of the output values [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A scalar noise value $n$ from a base noise function (e.g., Simplex, Perlin) with amplitude range $[A_{min}, A_{max}]$ [S1, unofficial].
- **Output**: A redistributed scalar value $n'$ with a modified distribution [S1, unofficial].
- **Parameters**: A set of $K$ control points $(x_i, y_i)$ defining the redistribution function [S1, unofficial].

**Data Structures**
The redistribution function is stored as a sorted array of control points [S1, unofficial].
- **Structure**: Array of tuples/structs `Point { float x; float y; }`.
- **Size**: $K$ points.
- **Constraints**: $x_0 = A_{min}$, $x_{K-1} = A_{max}$, and $x_i < x_{i+1}$ for all $i$. The $y$ values represent the target mapped values [S1, unofficial].

**Algorithm Steps**
1.  **Equalize Control Points (Preprocessing)** [S1, unofficial].
    a. Sample the base noise function at $M$ points, where $M$ is sufficiently large to capture the distribution [S1, unofficial].
    b. Sort the $M$ samples in ascending order to create a lookup table of noise values [S1, unofficial].
    c. Extract $K$ indices from this sorted array, evenly spaced in the range $[0, M]$ [S1, unofficial].
    d. Set the $x$-coordinates of the control points: $x_k = \text{sorted\_samples}[idx_k]$ [S1, unofficial].
    e. Set the $y$-coordinates based on the target distribution (e.g., from reference data) [S1, unofficial].
2.  **Evaluate Redistribution**
    a. Clamp $n$ to the range $[A_{min}, A_{max}]$ [G].
    b. Find the interval $[x_i, x_{i+1}]$ such that $x_i \le n < x_{i+1}$ [S1, unofficial].
    c. Compute the interpolation parameter $t$:
       $$ t = \frac{n - x_i}{x_{i+1} - x_i} $$
    d. Interpolate between $y_i$ and $y_{i+1}$ using the chosen interpolation method (Linear, Cosine, or Cubic) [S1, unofficial].

**Interpolation Methods**
- **Linear**: $n' = y_i + t(y_{i+1} - y_i)$. Fastest, but discontinuous derivatives at control points [S1, unofficial].
- **Cosine**: Uses a cosine function to smooth the curve between points. More expensive than linear but smoother [S1, unofficial].
- **Cubic**: Samples four points for higher smoothness. Most expensive [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class NoiseRedistributionFunction:
    def __init__(self, points):
        self.points = points
        self.k = len(points)

    def find_interval(self, x):
        """Binary search to find index i such that points[i].x <= x < points[i+1].x"""
        low = 0
        high = self.k - 2
        while low <= high:
            mid = (low + high) // 2
            if self.points[mid].x <= x:
                low = mid + 1
            else:
                high = mid - 1
        return low - 1

    def linear_interpolate(self, p0, p1, t):
        return p0.y + t * (p1.y - p0.y)

    def cosine_interpolate(self, p0, p1, t):
        ft = t * math.pi
        f = (1 - math.cos(ft)) * 0.5
        return p0.y * (1 - f) + p1.y * f

    def evaluate(self, noise_value, interpolation_method='linear'):
        min_x = self.points[0].x
        max_x = self.points[-1].x
        if noise_value < min_x:
            return self.points[0].y
        if noise_value > max_x:
            return self.points[-1].y

        i = self.find_interval(noise_value)
        if i < 0:
            i = 0
        if i >= self.k - 1:
            i = self.k - 2

        p0 = self.points[i]
        p1 = self.points[i + 1]

        denom = p1.x - p0.x
        if denom == 0:
            return p0.y
        t = (noise_value - p0.x) / denom

        if interpolation_method == 'linear':
            return self.linear_interpolate(p0, p1, t)
        elif interpolation_method == 'cosine':
            return self.cosine_interpolate(p0, p1, t)
        else:
            return self.linear_interpolate(p0, p1, t)

    @staticmethod
    def equalize_control_points(samples, num_points):
        """
        Preprocess control points by equalizing x-coordinates based on noise distribution.
        samples: List of M noise values, sufficiently large to capture distribution.
        num_points: K, number of control points.
        Returns: List of Point objects with equalized x-coordinates.
        """
        sorted_samples = sorted(samples)
        points = []
        for k in range(num_points):
            idx = int(k * len(sorted_samples) / num_points)
            if idx >= len(sorted_samples):
                idx = len(sorted_samples) - 1
            x_val = sorted_samples[idx]
            # y_val must be set separately based on target distribution
            points.append(Point(x_val, 0.0))
        return points
```

**Edge Cases and Pitfalls**
- **Uneven Control Point Influence**: If control points are evenly spaced in $[0,1]$ without equalization, points near the mean (0.5) affect a larger percentage of values than points near the tails (0.1 or 0.9) due to the Gaussian-like distribution of noise [S1, unofficial]. Equalization is required for uniform control [S1, unofficial].
- **Limited Frequency Control**: A single noise layer has a single base frequency [S1, unofficial]. The redistribution function cannot reproduce terrain with heterogeneous feature sizes (e.g., both large mountains and small rocks) if the reference data requires multiple frequency bands [S1, unofficial].
- **Linear Mapping Constraint**: The value range is mapped linearly in terms of the underlying noise amplitude [S1, unofficial]. The lowest noise values always map to the lowest target values, restricting manual adjustment capabilities for non-monotonic mappings [S1, unofficial].
- **Simple Power Functions**: Using $n^p$ is limited [S1, unofficial]. Positive exponents diminish low/middle values (creating peaks), negative exponents bring low values up [S1, unofficial]. This lacks the fine-grained control of piecewise functions [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Evaluation is $O(\log K)$ per sample due to binary search for the interval [S1, unofficial]. Interpolation is $O(1)$.
- **Memory Complexity**: $O(K)$ to store the control points [S1, unofficial].
- **Performance**: Computational overhead is minimal in real-world usage if binary search is used efficiently [S1, unofficial]. Linear interpolation is fastest; cubic is most expensive [S1, unofficial].
- **Accuracy**: Histogram similarity improves with more control points. Chi-Square distance (n=32 bins) between reference and result:
    - 4 points: 0.32
    - 8 points: 0.20
    - 16 points: 0.05
    - 32 points: 0.04
    - 64 points: 0.03
    - Unprocessed Simplex noise vs reference: 0.43 [S1, unofficial].
- **Strengths**: Fine-grained control over value distribution; matches statistical properties of reference data; preserves underlying noise pattern [S1, unofficial].
- **Limitations**: Cannot change spatial frequency; limited to monotonic mappings; single layer cannot reproduce heterogeneous feature sizes [S1, unofficial].

## Background
The Noise Redistribution Function is described in the context of terrain synthesis using noise [S1, unofficial]. It is conceptually similar to the "color spline" function presented by Ebert et al. [2002], which maps noise values to colors [S1, unofficial]. The method for equalizing control points is also attributed to Ebert et al. [2002] [S1, unofficial]. The technique is used to match the histogram of procedural noise to that of a reference height map [S1, unofficial].

## Sources
[S1] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
