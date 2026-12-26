# Sigmoid Panel Modeling
Also called: Double-sigmoid hit recording model

## Overview
Sigmoid Panel Modeling is a differentiable detector unit that replaces binary hit recording with smooth, continuous functions for spatial resolution and detection efficiency [S1]. It sets itself apart from its parent [Differentiable Detector Panel Model](21376-differentiable-detector-panel-model.md) by explicitly constructing these metrics using a pair of double-sigmoid functions in the $x$ and $y$ dimensions, allowing gradients to flow with respect to all panel parameters during optimization [S1].

## How it works
**Inputs:** Muon trajectory parameters, detector panel geometric parameters (center, size, orientation, and $z$-position), and panel performance constants ($\sigma_{max}$, $\epsilon_{max}$, and sigmoid smoothness parameter) [S1].
**Outputs:** Reconstructed hit coordinates $(x_{rec}, y_{rec}, z_{rec})$ and hit efficiency $\epsilon_{eff}$ [S1].

**Data Structures:**
*   **Muon:** Defined by position and direction vector [G].
*   **Panel:** Defined by center $(x_c, y_c, z_c)$, width $W$, height $H$, and smoothness parameter controlling the sigmoid transition steepness [S1].
*   **Sigmoid Function $w(u)$:** A double-sigmoid function mapping a normalized distance $u$ from the panel center to $[0, 1]$ [S1]. It reaches a maximum of $1$ at the center and decays to $0$ at the edges [S1].

**Steps:**
1.  **Propagation:** For each muon and each detector panel, propagate the muon trajectory to the next detector panel at depth $z_j$ [S1].
2.  **True Hit Recording:** Record the true intersection point $(x_{true}, y_{true}, z_j)$ on the panel plane [S1].
3.  **Sigmoid Evaluation:** Evaluate the panel model function $w(x_{true})$ and $w(y_{true})$ based on the true hit's position relative to the panel's $x$ and $y$ axes [S1]. These values scale between $0$ and $1$, reaching a maximum when the muon hits the center [S1].
4.  **Effective Resolution Calculation:** Compute the effective hit resolutions $\sigma_{x,eff}$ and $\sigma_{y,eff}$ using the maximum resolution $\sigma_{max}$ and the sigmoid values:
    $$ \sigma_{x,eff} = \frac{\sigma_{max}}{w(x_{true})} $$
    $$ \sigma_{y,eff} = \frac{\sigma_{max}}{w(y_{true})} $$
    [S1]
5.  **Reconstructed Hit Generation:** Sample noise $\delta_x, \delta_y$ from a Gaussian distribution $G(0, \sigma_{x,eff})$ and $G(0, \sigma_{y,eff})$ respectively [S1]. Compute the reconstructed hit:
    $$ x_{rec} = x_{true} + \delta_x $$
    $$ y_{rec} = y_{true} + \delta_y $$
    $$ z_{rec} = z_j $$
    [S1]
6.  **Efficiency Calculation:** Compute the hit efficiency $\epsilon_{eff}$ using the maximum efficiency $\epsilon_{max}$ and the product of the sigmoid values:
    $$ \epsilon_{eff} = \epsilon_{max} \cdot w(x_{true}) \cdot w(y_{true}) $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gauss(mu, sigma):
    """Standard Gaussian sampler using Box-Muller transform [G]."""
    u1 = math.random()
    u2 = math.random()
    z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mu + sigma * z0

def sigmoid_panel_modeling(muon, panel, sigma_max, epsilon_max, smoothness):
    """
    Simulates a differentiable detector panel hit.
    
    Args:
        muon: Object with propagate_to_z(z) method returning (x, y, z).
        panel: Object with properties center_x, center_y, width, height, 
               and method evaluate_sigmoid(x_rel, y_rel, smoothness) returning (wx, wy).
        sigma_max: Maximum spatial resolution.
        epsilon_max: Maximum detection efficiency.
        smoothness: Parameter controlling sigmoid transition steepness.
        
    Returns:
        hit: Dict with keys 'x', 'y', 'z', 'efficiency', 'sigma_x', 'sigma_y'.
    """
    # Step 1 & 2: Propagate and record true hit
    z_j = panel.z_position
    x_true, y_true, z_rec = muon.propagate_to_z(z_j)
    
    # Step 3: Evaluate sigmoid functions based on true position relative to panel center
    x_rel = (x_true - panel.center_x) / (panel.width / 2)
    y_rel = (y_true - panel.center_y) / (panel.height / 2)
    wx, wy = panel.evaluate_sigmoid(x_rel, y_rel, smoothness)
    
    # Step 4: Compute effective resolutions
    sigma_x_eff = sigma_max / wx
    sigma_y_eff = sigma_max / wy
    
    # Step 5: Compute reconstructed hit with noise
    delta_x = gauss(0, sigma_x_eff)
    delta_y = gauss(0, sigma_y_eff)
    x_rec = x_true + delta_x
    y_rec = y_true + delta_y
    
    # Step 6: Compute hit efficiency
    epsilon_eff = epsilon_max * wx * wy
    
    return {
        'x': x_rec,
        'y': y_rec,
        'z': z_rec,
        'efficiency': epsilon_eff,
        'sigma_x': sigma_x_eff,
        'sigma_y': sigma_y_eff
    }
```

**Parameters:**
*   $\sigma_{max}$: Maximum spatial resolution of the panel [S1].
*   $\epsilon_{max}$: Maximum detection efficiency [S1].
*   Smoothness: Controls the transition width of the sigmoid functions [S1].

**Edge Cases and Pitfalls:**
*   **Inference Sensitivity:** The smoothness of the sigmoid model critically affects gradient flow [S1]. Smoother panels allow muons far from the panel to affect inference, making them suitable for optimizing $x,y$ position and span [S1]. Sharper transitions diminish weights for muons far from the panel, making inference sensitive primarily to the $z$-position [S1].
*   **Resolution Scaling:** As $w(x_{true}) \to 0$ (hit completely outside the panel), $\sigma_{x,eff} \to \infty$, indicating poor resolution [S1].

## Subtopics

### [Probabilistic Hit Recording with Efficiency](21523-probabilistic-hit-recording-with-efficiency.md)
Replaces binary recording with a probabilistic framework, explicitly applying sigmoid-derived resolution and efficiency factors to individual hits and aggregating them into a total trajectory efficiency. Choose this when trajectory-level efficiency aggregation is required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Fully differentiable with respect to all panel parameters (position, size, orientation) [S1]. Allows for gradient-based optimization of detector geometry [S1].
*   **Limitations:** Inference sensitivity is highly dependent on the chosen sigmoid smoothness [S1].
*   **When to use:** During the optimization phase of detector design where gradients are needed [S1]. For validation, panels can be reverted to non-differentiable rectangle functions [S1].

## Background
Sigmoid Panel Modeling was introduced in the context of **TomOpt**, a tool for differential optimization of particle detectors in muon tomography [S1]. It was developed to enable task- and constraint-aware design of detectors by making the hit recording process differentiable [S1]. The method uses a pair of double-sigmoid functions to model resolution and efficiency, providing a smooth transition to zero performance outside the panel area [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
