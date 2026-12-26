# Curvature Field Line Tracing for Strokes

Also called: Stroke generation via RK4(3)

## Overview
Curvature Field Line Tracing for Strokes generates hatching strokes in volume illustration by tracing paths from seed points along maximal curvature directions in object space [S1, unofficial]. It differs from standard streamline tracing by following the maximal curvature direction of the scalar field rather than a velocity vector, and by employing an adaptive step size controlled by a deviation threshold to ensure strokes remain visually coherent [S1, unofficial].

## How it works
**Inputs:**
- Scalar field $f(\mathbf{x})$ [S1, unofficial].
- A set of seed points $\mathbf{x}_0$ [S1, unofficial].
- A deviation threshold angle $\theta_{\max}$ [S1, unofficial].

**Outputs:**
- A set of strokes, where each stroke is a line strip (sequence of points) [S1, unofficial].
- Each point in a stroke stores:
  - Vertex coordinates $\mathbf{p}_i$ [S1, unofficial].
  - Gray-scale gradient $\nabla f(\mathbf{p}_i)$ interpolated from the scalar field [S1, unofficial].
  - Texture coordinate $t_i$, defined as the distance from the seed point relative to the total stroke length [S1, unofficial].

**Data Structures:**
- **Curvature Field:** Derived from the scalar field, providing the maximal curvature direction in object space [S1, unofficial]. The field is tri-linearly interpolated [S1, unofficial].
- **Stroke Point:** A struct containing position, gradient, and texture coordinate [S1, unofficial].

**Algorithm Steps:**
1. For each seed, trace path along maximal curvature direction [S1, unofficial].
2. Use RK4(3) integration with adaptive step size [S1, unofficial].
3. Terminate stroke if current hatch direction deviates from original by more than a constant [S1, unofficial].
4. Store points as line strip [S1, unofficial].
5. Interpolate gray-scale gradient at each point for lighting [S1, unofficial].
6. Compute cone of normals from gradients to cull back-facing strokes [S1, unofficial].
7. Store texture coordinates (distance to seed / total length) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def mag(v):
    return math.sqrt(dot(v, v))

def normalize(v):
    m = mag(v)
    return [x / m for x in v] if m > 0 else [0.0, 0.0, 0.0]

def rk43_step(field, p, h):
    # Standard RK4(3) step with adaptive error estimation [G].
    # Sources do not specify the exact coefficients or controller formula.
    k1 = field(p)
    k2 = field([p[i] + h * k1[i] / 2.0 for i in range(3)])
    k3 = field([p[i] + h * k2[i] / 2.0 for i in range(3)])
    k4 = field([p[i] + h * k3[i] for i in range(3)])
    # Adaptive step size controller adjusts h based on local error [G].
    return [p[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0 for i in range(3)]

def generate_stroke(seed, curvature_field, scalar_field, theta_max):
    original_dir = normalize(curvature_field(seed))
    current_pos = list(seed)
    stroke_points = []
    stroke_points.append({'pos': list(current_pos), 'grad': scalar_field.gradient(current_pos), 't': 0.0})
    total_len = 0.0
    prev_pos = current_pos

    while True:
        h = 0.1  # Initial step size; controller adjusts based on local error [G]
        next_pos = rk43_step(curvature_field, current_pos, h)
        next_dir = normalize(curvature_field(next_pos))

        angle = math.acos(max(-1.0, min(1.0, dot(next_dir, original_dir))))
        if angle > theta_max:
            break

        grad = scalar_field.gradient(next_pos)
        seg_len = mag([next_pos[i] - prev_pos[i] for i in range(3)])
        total_len += seg_len

        stroke_points.append({'pos': list(next_pos), 'grad': grad, 't': mag([next_pos[i] - seed[i] for i in range(3)])})
        prev_pos = next_pos
        current_pos = next_pos

    if total_len > 0:
        for pt in stroke_points:
            pt['t'] /= total_len

    return stroke_points
```

**Parameters:**
- **Deviation Threshold ($\theta_{\max}$):** A constant angle deviation from the original hatch direction that terminates the stroke [S1, unofficial]. No specific value is given in the sources [S1, unofficial].
- **Integration Method:** RK4(3) with adaptive step size [S1, unofficial].

**Edge Cases and Pitfalls:**
- **High Curvature Variations:** The deviation threshold prevents stepping into regions where the curvature field shows high variations, which could otherwise lead to erratic strokes [S1, unofficial].
- **Back-facing Strokes:** Strokes that turn away from the viewer may be back-facing; the method computes a cone of normals from gradients to cull these [S1, unofficial].
- **Interpolation Accuracy:** Although tri-linear interpolation is used for the curvature field, the RK4(3) method ensures high accuracy in field line computation [S1, unofficial].

## Subtopics

### [Integral Surface](11268-integral-surface.md)
An integral surface is a path surface in time-varying velocity fields or a stream surface in steady flow, generated by sweeping a univariate seeding curve (or rake) through the field. It generalizes single streamline tracing by integrating trajectories simultaneously from all points on the seeding curve. Lines on a path surface for a fixed time $t$ are timelines.

## Operating characteristics
- **Time Complexity:** Depends on the number of seed points and the average stroke length [S1, unofficial]. Adaptive step size reduces the number of intermediate points, improving performance in smooth regions [S1, unofficial].
- **Memory Complexity:** Proportional to the total number of points in all strokes [S1, unofficial]. Each point stores position, gradient, and texture coordinate [S1, unofficial].
- **Strengths:** High accuracy in field line computation despite simple tri-linear interpolation [S1, unofficial]. Efficient encoding of strokes using a small number of line segments due to adaptive step size [S1, unofficial]. Effective culling of back-facing strokes using gradient-based normal cones [S1, unofficial].
- **Limitations:** Requires computation of curvature field, which may be more expensive than velocity field evaluation [G]. Termination is based on deviation from the original direction, which may not be suitable for all visualization goals [G].
- **When to Use:** When generating hatching strokes for volume illustration that need to follow the structural curvature of the scalar field and maintain visual coherence [S1, unofficial].
- **When Not to Use:** When velocity-based flow visualization is required, or when the curvature field is noisy or ill-defined [G].

## Background
The method is described in the paper "Interactive volume illustration" [S1, unofficial]. The approach leverages the fact that strokes placed entirely in front of a selected surface can effectively illustrate the volume's structure [S1, unofficial]. The use of RK4(3) with adaptive step size is chosen to balance accuracy and performance, allowing for high-quality strokes with minimal computational overhead [S1, unofficial].

## Sources
[S1] Interactive volume illustration, https://openalex.org/W2147354080, fetched 2026-10-27 (unofficial)
