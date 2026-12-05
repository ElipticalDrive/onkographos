# Differentiable Detector Panel Model

Also called: TomOpt panel model

## Overview
The Differentiable Detector Panel Model is a hit-recording method used in muon tomography optimization (specifically within the TomOpt framework) to make detector performance metrics—spatial resolution and hit efficiency—continuous functions of the muon's position relative to the panel [S1]. It solves the problem of non-differentiability in standard binary detector models by replacing step functions with smooth sigmoid transitions [S1]. This allows gradients to flow with respect to all learnable panel parameters (position in xyz and width in xy) during optimization, unlike the binary rectangle model which is only suitable for validation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Muon trajectory parameters (specifically the true intersection point $xy_{true}$ on the detector plane), panel configuration parameters (position $xyz$ and width $xy$-span), and physical limits ($\sigma_{max}$, $\epsilon_{max}$) [S1].
*   **Outputs:** Effective spatial resolution $\sigma_{xy,eff}$ and effective detection efficiency $\epsilon_{eff}$ for the hit [S1].

**Data Structures:**
Each panel is defined by 5 learnable parameters: $x_{pos}$, $y_{pos}$, $z_{pos}$, and a single width parameter for the $xy$-span (implying square panels or identical x/y scaling) [S1]. The number of panels per detector layer is fixed during optimization due to the difficulties in computing gradients for integer variables [S1].

**Parameters:**
*   $\sigma_{max}$: Maximum spatial resolution of the panel (fixed constant) [S1].
*   $\epsilon_{max}$: Maximum detection efficiency of the panel (fixed constant) [S1].
*   $xy_{true}$: The true coordinates of the muon's intersection with the detector plane [S1].

**Method Steps:**
1.  **Unphysical Hit Recording:** During optimization, every muon is assumed to "hit" the panel at its current $z$ position, regardless of whether the $xy_{true}$ coordinates fall within the physical boundaries of the panel [S1]. This ensures the hit count is differentiable with respect to panel position and size [S1].
2.  **Panel Model Evaluation ($w$):** Compute a weighting factor $w(xy_{true})$ that scales between 0 and 1, reaching a maximum when the muon hits at the center of the panel [S1]. The model uses a pair of double-sigmoid functions, one for the x-dimension and one for the y-dimension [S1].
3.  **Compute Effective Resolution:** Calculate the effective spatial resolution using the inverse of the weighting factor: $\sigma_{xy,eff} = \sigma_{max} / w(xy_{true})$ [S1]. As the muon moves away from the center, $w$ decreases, causing $\sigma_{xy,eff}$ to increase (worsen) [S1].
4.  **Compute Effective Efficiency:** Calculate the effective detection efficiency using the direct weighting factor: $\epsilon_{eff} = \epsilon_{max} \cdot w(xy_{true})$ [S1]. As the muon moves away from the center, $w$ decreases, causing $\epsilon_{eff}$ to decrease [S1].

**Formulas:**
The core weighting function $w(xy_{true})$ is constructed from double-sigmoid functions [S1]. Let $x_{rel} = x_{true} - x_{pos}$ and $y_{rel} = y_{true} - y_{pos}$ be the relative coordinates [S1]. Let $S_{span}$ be the panel span. The weighting factor is computed as $w(xy_{true}) = w_x(x_{rel}) \cdot w_y(y_{rel})$, where $w_x$ and $w_y$ are the double-sigmoid values for x and y respectively [S1]. The effective metrics are then:
$$ \sigma_{xy,eff} = \frac{\sigma_{max}}{w(xy_{true})} $$
$$ \epsilon_{eff} = \epsilon_{max} \cdot w(xy_{true}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_panel_metrics(muon_xy_true, panel_center, panel_span, sigma_max, epsilon_max):
    """
    Computes effective resolution and efficiency for a muon hit on a panel.
    Args:
        muon_xy_true: Tuple (x_true, y_true) of the muon's intersection point.
        panel_center: Tuple (x_pos, y_pos) of the panel's center.
        panel_span: Float, the width/height of the panel.
        sigma_max: Float, maximum spatial resolution.
        epsilon_max: Float, maximum detection efficiency.
    Returns:
        sigma_eff: Float, effective spatial resolution.
        epsilon_eff: Float, effective detection efficiency.
    """
    x_true, y_true = muon_xy_true
    x_pos, y_pos = panel_center
    x_rel = x_true - x_pos
    y_rel = y_true - y_pos
    
    # The exact double-sigmoid formula is not provided in the sources [G].
    # A standard implementation uses a combination of sigmoid functions to create 
    # a smooth peak at u=0 and decay to 0 at |u|=span/2 [G].
    k = 10.0  # Steepness parameter [G]
    w_x = 0.5 * (math.tanh(k * (x_rel + panel_span / 2)) - math.tanh(k * (x_rel - panel_span / 2))) + 0.5
    w_y = 0.5 * (math.tanh(k * (y_rel + panel_span / 2)) - math.tanh(k * (y_rel - panel_span / 2))) + 0.5
    
    w = w_x * w_y
    
    # Avoid division by zero if w approaches zero (muon far from panel)
    if w < 1e-9:
        sigma_eff = float('inf')
    else:
        sigma_eff = sigma_max / w
        
    epsilon_eff = epsilon_max * w
    return sigma_eff, epsilon_eff
```

**Edge Cases and Pitfalls:**
*   **Non-trivial Derivatives:** In a binary model, derivatives for $xy$-position and $xy$-span are zero or undefined because they only affect whether a hit is recorded, not the hit's properties [S1]. The differentiable model solves this by making resolution and efficiency continuous functions of position [S1].
*   **Unphysical Hits:** The model records hits for muons outside the panel [S1].
*   **Division by Zero:** If $w(xy_{true})$ approaches zero (muon far from panel), $\sigma_{xy,eff}$ approaches infinity [S1]. The implementation must handle this numerically (e.g., clamping or returning infinity) [G].
*   **Fixed Panel Count:** The number of panels per layer is fixed during optimization because gradients for integer variables are difficult to compute [S1].

## Subtopics

### [Sigmoid Panel Modeling](21394-sigmoid-panel-modeling.md)
Sigmoid Panel Modeling is a variant that uses smooth sigmoid transitions to make detector performance metrics continuous functions of the muon's position, solving the non-differentiability of binary models. It is chosen when gradient flow with respect to panel parameters is required during optimization, unlike binary models which are reserved for validation. See [Sigmoid Panel Modeling](21394-sigmoid-panel-modeling.md).

## Operating characteristics
*   **Time Complexity:** $O(1)$ per muon per panel interaction, as it involves simple arithmetic operations and sigmoid evaluations [S1].
*   **Memory Complexity:** $O(1)$ per panel, storing 5 learnable parameters plus fixed constants [S1].
*   **Strengths:** Enables gradient-based optimization of detector geometry (position and size) which is impossible with binary models [S1]. Provides smooth transitions for resolution and efficiency [S1].
*   **Limitations:** Unphysical (records hits outside panel) [S1]. The number of panels per layer is fixed during optimization because gradients for integer variables are difficult to compute [S1].
*   **When to use:** During the optimization phase of detector design in TomOpt [S1].
*   **When not to use:** For final validation or simulation where physical accuracy is required; revert to binary model [S1].

## Background
The Differentiable Detector Panel Model was introduced in the TomOpt framework for differential optimization of particle detectors in muon tomography [S1]. It addresses the challenge of optimizing detector geometry using gradient-based methods, which require differentiable objective functions [S1]. Traditional binary detector models are non-differentiable with respect to geometric parameters, preventing their use in such optimization [S1]. The method was developed to allow flexible parameterization of detectors without a priori assumptions about optimal configuration [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
