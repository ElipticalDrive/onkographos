# Adaptive Step Size Calculation

Also called: Cone-angle based step size, Step Size Calculation, Step Size Determination, Step Size Heuristic

## Overview
Adaptive Step Size Calculation determines the distance between samples during ray marching by adjusting the step size based on local scene properties to balance rendering speed and accuracy [Parent]. It differs from constant step methods by dynamically varying the step count or size, and from sibling methods like [Dartmouth Distance Sampling](7211-dartmouth-distance-sampling.md) by relying on geometric cone angles or density thresholds rather than explicit distance field queries for step determination [G].

## How it works
The method calculates a step size ($dt$) that adapts to the ray's position and the volume's characteristics. Two primary approaches are documented in the sources: a cone-angle based heuristic [S1, unofficial] and a box-diagonal based step count heuristic [S2, unofficial].

### Inputs and Outputs
- **Inputs**: Ray origin, ray direction, current ray parameter ($t$), cone angle, volume bounds (`boxHalf`), minimum/maximum step sizes (`dt_min`, `dt_max`), and quality settings (`quality`) [G].
- **Outputs**: Step size ($dt$) or number of steps ($nSteps$) for the current ray segment [G].

### Data Structures
No complex data structures are required beyond standard scalar variables for ray parameters and volume bounds [G].

### Formulas and Steps

#### Approach 1: Cone-Angle Based Heuristic [S1, unofficial]
This approach scales the step size by the cone angle to account for perspective distortion, ensuring consistent visual quality across different viewing angles [G].

1. **Calculate Raw Step Size**: Multiply the current ray time $t$ by the cone angle.
   $$ dt_{raw} = t \times \text{cone\_angle} $$
2. **Clamp Step Size**: Clamp the result to the allowed range $[dt_{min}, dt_{max}]$.
   $$ dt = \text{clamp}(dt_{raw}, dt_{min}, dt_{max}) $$

**Parameters**:
- $t$: Current ray time [S1, unofficial].
- `cone_angle`: Cone angle for volume rendering [S1, unofficial].
- $dt_{min}$: Minimum step size [S1, unofficial].
- $dt_{max}$: Maximum step size [S1, unofficial].

#### Approach 2: Box-Diagonal Based Step Count [S2, unofficial]
This approach calculates a fixed number of steps based on the volume's bounding box diagonal and a quality factor, then derives the step size from the ray's entry and exit points [G].

1. **Calculate Diagonal Length**: Compute the length of the bounding box diagonal.
   $$ \text{diagLen} = \text{length}(2.0 \times \text{boxHalf}) $$
2. **Calculate Number of Steps**: Determine the number of steps based on the diagonal length and a quality-dependent scale factor.
   $$ nSteps = \left\lfloor \frac{\text{diagLen}}{0.003 / \max(\text{quality}, 0.01)} \right\rfloor $$
3. **Clamp Step Count**: Clamp $nSteps$ to the range $[50, 800]$.
   $$ nSteps = \text{clamp}(nSteps, 50, 800) $$
4. **Calculate Step Size**: Compute the step size based on the ray's entry ($t_{min}$) and exit ($t_{max}$) distances.
   $$ dt = \frac{t_{max} - t_{min}}{nSteps} $$

**Parameters**:
- `boxHalf`: Bounding box half-extent vector [G].
- `quality`: Quality setting parameter [G].
- $t_{min}$: Ray entry distance [G].
- $t_{max}$: Ray exit distance [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_step_size_cone_angle(t, cone_angle, dt_min, dt_max):
    """
    Calculate step size using cone-angle heuristic.
    """
    dt_raw = t * cone_angle
    return max(dt_min, min(dt_max, dt_raw))

def calculate_step_size_box_diagonal(box_half, quality, t_min, t_max):
    """
    Calculate step size using box-diagonal fixed-step count heuristic.
    """
    diag_len = math.sqrt(sum(c**2 for c in box_half))
    scale_factor = 0.003 / max(quality, 0.01)
    n_steps = int(diag_len / scale_factor)
    n_steps = max(50, min(800, n_steps))
    step_size = (t_max - t_min) / n_steps
    return step_size, n_steps
```

### Edge Cases and Pitfalls
- **Division by Zero**: In Approach 2, if `quality` is 0, the denominator becomes 0. The formula uses $\max(\text{quality}, 0.01)$ to prevent this [S2, unofficial].
- **Boundary Conditions**: Ensure $t_{min} \le t_{max}$ in Approach 2. If the ray does not intersect the volume, the step size calculation is invalid [G].

## Subtopics

### [Ray Marching with Adaptive Step Count and Cone Sampling](4808-ray-marching-with-adaptive-step-count-and-cone-sampling.md)
This method renders volumetric clouds by adaptively selecting the number of ray march steps based on the viewing angle and using cone sampling to approximate light transport within the volume. It balances rendering performance and visual quality by using fewer steps for top-down views and more steps for horizon views, while cone sampling mitigates artifacts from single-sample lighting. It differs from standard constant step ray marching by varying the step count dynamically and from sibling methods by using a fixed kernel of 6 offset vectors rotated towards the light source for density estimation along the light path.

### [Adaptive Ray Marching with Temporal Reprojection](4840-adaptive-ray-marching-with-temporal-reprojection.md)
This method performs volume rendering by combining adaptive ray marching with temporal accumulation to reduce noise and flickering in animated scenes. It builds on [Adaptive Step Size Calculation](4671-adaptive-step-size-calculation.md) by using density thresholds to vary step size, and extends standard ray marching by reprojection of the previous frame's color and alpha into the current frame's screen space. It is distinct from sibling methods like [Ray Marching with Adaptive Step Count and Cone Sampling](4808-ray-marching-with-adaptive-step-count-and-cone-sampling.md) by relying on spatial reprojection rather than cone-based filtering for temporal stability [G].

### [Predictive Adaptive SDF Ray Marching](19536-predictive-adaptive-sdf-ray-marching.md)
Predictive Adaptive SDF Ray Marching is a ray marching algorithm for Signed Distance Field (SDF) rendering that determines step size using a prediction derived from the previous two distance estimates, scaled by a reduction factor to prevent overshooting. It differs from standard adaptive methods by incorporating a temporal component (previous step history) into the step size calculation, allowing for smoother convergence in empty space compared to methods relying solely on the current distance estimate.

### Adaptive Ray Marching Configuration
This variant defines specific configuration parameters for adaptive ray marching [S3, unofficial].
- **Base sample distance**: $0.75$ (units relative to world space; decrease to $0.25$ for higher quality) [S3, unofficial].
- **Maximum samples per ray**: $10000$ (prevents infinite loops or excessive computation in deep volumes) [S3, unofficial].
- **Auto-adjust flag**: `true` (enables renderer to dynamically modify sample distance based on camera distance or volume density) [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The cone-angle based approach is documented in unofficial sources related to faster occupancy grid rendering [S1, unofficial]. The box-diagonal based heuristic is found in implementations like ClearVolume-Plus [S2, unofficial].

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S3] mohammed-abo-arab/3D_WebGL_VolumeRendering, https://github.com/mohammed-abo-arab/3D_WebGL_VolumeRendering, fetched 2026-10-27 (unofficial)
