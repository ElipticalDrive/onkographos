# Differentiable Detector Panel Model

Also called: TomOpt panel model

## Overview
The Differentiable Detector Panel Model is a soft-recording mechanism for particle detector panels used in the TomOpt framework [S1]. It solves the non-differentiability of binary hit detection by ensuring every muon "hits" every panel at its current z-position, with the recorded resolution and efficiency scaled by a smooth spatial weighting function $w(xy_{true})$ [S1]. It sets itself apart from standard binary detectors by allowing gradients to flow with respect to panel position and size, even for muons passing outside the physical panel boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Muon true position at the panel's z-plane: $(x_{true}, y_{true})$ [S1].
    *   Panel maximum spatial resolution: $\sigma_{max}$ [S1].
    *   Panel maximum detection efficiency: $\epsilon_{max}$ [S1].
    *   Panel learnable parameters: 5 parameters per panel consisting of $(x_{pos}, y_{pos}, z_{pos}, w_{span}, h_{span})$ [S1]. Note: $z_{pos}$ is fixed per layer during optimization as all muons in a batch share the same z-position [S1].
*   **Outputs:**
    *   Effective spatial resolution: $\sigma_{xy,eff}$ [S1].
    *   Effective detection efficiency: $\epsilon_{eff}$ [S1].

**Data Structures:**
*   Panel parameters are stored as a vector of 5 floats: $[x_{pos}, y_{pos}, z_{pos}, w_{span}, h_{span}]$ [S1].
*   The weighting function $w(xy_{true})$ is computed from the relative position of the muon to the panel center [S1].

**Steps:**
1.  **Compute Relative Position:** Calculate the muon's offset from the panel center in the local panel frame:
    $$ \Delta x = x_{true} - x_{pos} $$
    $$ \Delta y = y_{true} - y_{pos} $$
    [S1].
2.  **Evaluate Weighting Function $w(xy_{true})$:**
    The model uses a pair of double-sigmoid functions in the $x$ and $y$ dimensions [S1]. Let $S_x$ be the double-sigmoid value for the x-dimension and $S_y$ be the double-sigmoid value for the y-dimension [S1]. These functions are constructed such that they reach a maximum of 1 at the center ($\Delta x=0, \Delta y=0$) and approach 0 at the edges or outside the panel span [S1].
    $$ w(xy_{true}) = S_x(\Delta x, w_{span}) \cdot S_y(\Delta y, h_{span}) $$
    [S1].
3.  **Compute Effective Resolution:**
    Scale the maximum resolution by the inverse of the weighting function:
    $$ \sigma_{xy,eff} = \frac{\sigma_{max}}{w(xy_{true})} $$
    [S1].
4.  **Compute Effective Efficiency:**
    Scale the maximum efficiency by the weighting function:
    $$ \epsilon_{eff} = \epsilon_{max} \cdot w(xy_{true}) $$
    [S1].

**Parameters:**
*   $\sigma_{max}$: Maximum spatial resolution of the panel [S1].
*   $\epsilon_{max}$: Maximum detection efficiency of the panel [S1].
*   Learnable parameters per panel: 5 (position in $xyz$ and width in $xy$) [S1].
*   The number of panels per layer is fixed during optimization [S1].

**Edge Cases and Pitfalls:**
*   **Non-trivial Derivatives:** In a physical model, derivatives for $xy$-position and $xy$-span are non-trivial because they only affect whether a hit is recorded (binary) [S1]. The differentiable model solves this by always recording hits with varying efficiency/resolution, ensuring gradients exist for all panel parameters [S1].
*   **Outside Panel Hits:** Muons passing outside the physical panel boundaries still register hits, but with reduced efficiency and resolution [S1]. This allows the optimizer to learn panel positions based on "near-misses" [S1].
*   **Integer Variables:** The number of panels per layer cannot be learned because gradients for integer variables are difficult to compute; this count is fixed [S1].
*   **Division by Zero:** If $w(xy_{true})$ approaches zero, $\sigma_{xy,eff}$ grows large, degrading the trajectory constraint [S1]. A numerical clamp is required during implementation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_panel_metrics(muon_x, muon_y, panel_x, panel_y, panel_w, panel_h, sigma_max, epsilon_max, steepness=10.0):
    """
    Computes effective resolution and efficiency for a differentiable detector panel.
    
    Args:
        muon_x, muon_y: True muon position at the panel's z-plane.
        panel_x, panel_y: Center position of the panel.
        panel_w, panel_h: Width and height spans of the panel.
        sigma_max: Maximum spatial resolution.
        epsilon_max: Maximum detection efficiency.
        steepness: Controls the sharpness of the sigmoid transition [G].
        
    Returns:
        sigma_xy_eff: Effective spatial resolution.
        epsilon_eff: Effective detection efficiency.
    """
    # 1. Compute relative position
    delta_x = muon_x - panel_x
    delta_y = muon_y - panel_y
    
    half_w = panel_w / 2.0
    half_h = panel_h / 2.0
    
    # 2. Evaluate double-sigmoid bump function for each dimension [G]
    # Standard implementation: product of two sigmoids creating a flat-top response
    def double_sigmoid(v, half_span):
        return (1.0 / (1.0 + math.exp(-steepness * (half_span - abs(v)))) *
                1.0 / (1.0 + math.exp(-steepness * (abs(v) - half_span))))
    
    s_x = double_sigmoid(delta_x, half_w)
    s_y = double_sigmoid(delta_y, half_h)
    
    # 3. Compute weighting function w(xy_true)
    w_xy_true = s_x * s_y
    
    # 4. Compute effective resolution (clamp to avoid division by zero) [G]
    w_clamped = max(w_xy_true, 1e-9)
    sigma_xy_eff = sigma_max / w_clamped
    
    # 5. Compute effective efficiency
    epsilon_eff = epsilon_max * w_xy_true
    
    return sigma_xy_eff, epsilon_eff
```

## Subtopics

### [Sigmoid Panel Modeling](21394-sigmoid-panel-modeling.md)
A variant that replaces binary hit recording with smooth, continuous functions for spatial resolution and detection efficiency. It sets itself apart from the parent model by explicitly constructing these metrics using a pair of double-sigmoid functions in the $x$ and $y$ dimensions, allowing gradients to flow with respect to all panel parameters during optimization. Choose it when explicit control over the smooth transition shape is required [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables gradient-based optimization of detector geometry (position and size) by providing smooth, differentiable hit recording [S1]. Allows the optimizer to learn from muons passing near or outside the panel boundaries [S1].
*   **Limitations:** The number of panels per layer cannot be optimized due to the non-differentiability of integer variables [S1]. The "unphysical" nature of recording hits outside the panel may require careful interpretation of results [S1].
*   **When to use:** When optimizing detector layout using gradient-based methods in TomOpt [S1].
*   **When not to use:** When validating the detector with physical, binary hit recording is required [S1].

## Background
The Differentiable Detector Panel Model was introduced in the TomOpt framework for differential optimization of particle detectors in muon tomography [S1]. It addresses the challenge of optimizing detector geometry (position and size) where traditional binary hit detection is non-differentiable [S1]. The method was developed to allow flexible parameterization of detectors without a priori assumptions about optimal configuration [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
