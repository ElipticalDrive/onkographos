# Depth-based Circle of Confusion (CoC) Calculation

Also called: fragCaptureForegroundCoc, fragMergeCoc

## Overview
This method calculates the unsigned magnitude of the Circle of Confusion (CoC) for a pixel based on its linear depth relative to a focal plane, producing a blur radius for depth-of-field post-processing [S1, unofficial]. It differs from sibling methods by evaluating a parametric formula on linearized depth rather than storing raw depth or executing the blur pass [S1, unofficial].

## How it works
**Inputs:**
- `depth_sample`: A non-linear depth value sampled from the camera depth texture at the current UV coordinates [S1, unofficial].
- `_CurveParams`: A four-component vector where `_CurveParams.x` is the maximum CoC value, `_CurveParams.y` is the minimum CoC threshold, `_CurveParams.z` is a scale factor, and `_CurveParams.w` is the focal depth plane [S1, unofficial].

**Outputs:**
- `coc`: A single float representing the unsigned blur radius [S1, unofficial].

**Data Structures:**
- The calculation is per-pixel and requires no persistent data structures [S1, unofficial].

**Steps:**
1. **Sample and Linearize Depth:** Read the non-linear depth value and convert it to linear 0-1 depth $d$ using an API-specific linearization function [S1, unofficial].
2. **Calculate Raw CoC:** Compute the raw CoC value using the parametric formula:
   $$ C_{raw} = \frac{\text{_CurveParams.z} \times (\text{_CurveParams.w} - d)}{d + 10^{-5}} $$
   Here, $10^{-5}$ is a small epsilon added to the denominator to prevent division by zero when $d \approx 0$ [S1, unofficial].
3. **Apply Minimum Threshold:** Subtract the minimum CoC threshold `_CurveParams.y` from $C_{raw}$ and clamp the result to $\max(0, \dots)$ [S1, unofficial].
4. **Apply Maximum Clamping:** Clamp the result to the maximum CoC value `_CurveParams.x` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_01_depth(depth_sample, near=0.1, far=100.0):
    """Standard OpenGL linearization to 0-1 range [G]."""
    return 2.0 * near / (far + near - depth_sample * (far - near))

def calculate_coc(depth_sample, curve_params):
    # 1. Linearize depth to 0-1 range
    d = linear_01_depth(depth_sample)
    
    # Extract parameters
    max_coc = curve_params[0]
    min_coc_threshold = curve_params[1]
    scale_factor = curve_params[2]
    focal_depth = curve_params[3]
    
    # 2. Calculate Raw CoC
    epsilon = 1e-5
    c_raw = (scale_factor * (focal_depth - d)) / (d + epsilon)
    
    # 3. Apply Minimum Threshold
    c_thresh = max(0.0, c_raw - min_coc_threshold)
    
    # 4. Apply Maximum Clamping
    coc = min(c_thresh, max_coc)
    
    return coc
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** The denominator $d + 10^{-5}$ prevents division by zero when $d \approx 0$ [S1, unofficial].
- **Negative CoC:** The formula produces negative values if $d > \text{_CurveParams.w}$ (pixel behind the focal plane); the $\max(0, \dots)$ clamping in step 3 discards the sign, yielding an unsigned magnitude [S1, unofficial].
- **Depth Precision:** The accuracy of $d$ depends on the depth buffer precision and the linearization function; incorrect linearization propagates directly to the CoC value [G].

## Subtopics

### Camera Focus Parameter Calibration
This variant is a calibration procedure to map a software focus parameter to physical focal distance [S2, unofficial].
- **Definition:** Establishes a one-to-one correspondence between a software focus parameter (`FParam`) and physical focal distance for a fixed focal length [S2, unofficial].
- **Steps:** 1. Manually set the zoom (focal length) [S2, unofficial]. 2. Turn the focus ring to the far end until focused on the nearest objects, setting `FParam = 0` [S2, unofficial]. 3. Launch DigicamControl, vary `FParam`, and measure the focal distance for each value by recording the distance interval within which a printed grid is seen without blur [S2, unofficial]. 4. Fit a curve between the mean values of the focused intervals and `FParam` to generate the final calibration mapping [S2, unofficial].
- **Parameters:** `FParam`: A focus parameter controlled via DigicamControl software, associated with focal distance. Initialized to 0 when the focus ring is turned to the far end [S2, unofficial].
- **Calibration Data (Table I):** [S2, unofficial]
  | FParam | Focused Interval (meters) |
  | :--- | :--- |
  | 0 | 0.24-0.25 |
  | -500 | 0.27-0.28 |
  | -1000 | 0.30-0.32 |
  | -1500 | 0.35-0.37 |
  | -2000 | 0.41-0.43 |
  | -2500 | 0.49-0.51 |
  | -3000 | 0.60-0.63 |
  | -3500 | 0.79-0.82 |
  | -4000 | 1.20-1.27 |
  | -4500 | 2.0-2.7 |
  | -5000 | 15-25 |

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel, involving a few arithmetic operations and one texture sample [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory, requiring only the depth texture and the four curve parameters [S1, unofficial].
- **Strengths:** Computationally inexpensive; provides a smooth, parametric blur transition based on depth [S1, unofficial].
- **Limitations:** Assumes a thin-lens model; does not account for lens aberrations or complex bokeh shapes; relies entirely on accurate depth information [G].
- **When to Use:** When a simple depth-of-field effect is needed in post-processing and scene depth is available [G].
- **When Not to Use:** When physically accurate lens simulation is required or depth information is unavailable [G].

## Background
The calculation method originates from shader implementations in the `metaballs` repository [S1, unofficial]. The calibration procedure for focus parameters is described in the context of partial light field tomographic reconstruction [S2, unofficial].

## Sources
[S1] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
[S2] Partial light field tomographic reconstruction from a fixed-camera focal stack, https://arxiv.org/abs/1503.01903v1, fetched 2026-10-26 (unofficial)
