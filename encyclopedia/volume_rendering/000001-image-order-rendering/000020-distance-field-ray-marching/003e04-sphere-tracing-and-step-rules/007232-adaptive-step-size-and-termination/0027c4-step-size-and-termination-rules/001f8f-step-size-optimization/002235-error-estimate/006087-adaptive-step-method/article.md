# Adaptive Step Method
Also called: Adaptive RK2
## Overview
The Adaptive Step Method is a numerical integration technique for volume rendering that dynamically adjusts the ray-marching step size to maintain a specified local truncation error [S1]. It solves the speed-accuracy trade-off by increasing steps in smooth, low-error regions and decreasing them in complex, high-error areas [S1]. It distinguishes itself from fixed-step methods by using a user-friendly tolerance parameter rather than a fixed distance, and from other adaptive variants by specifically comparing Euler and Runge-Kutta 2 solutions to estimate error [S1].
## How it works
**Inputs:**
- Current ray position $x_n$ and accumulated transmittance/opacity $V_n$ [G].
- Tolerance parameter $\tau$ (user-defined) [S1].
- Maximum step size $h_{\max}$ (optional, recommended to prevent artifacts) [S1].
- Initial step size $h$ [G].
- Ray direction $v$ and maximum ray length $L_{\max}$ [G].
- Scalar fields for density $\sigma_t(x)$ and emission $L_e(x)$ [G].

**Outputs:**
- Next ray position $x_{n+1}$ and updated accumulated values [G].

**Data Structures:**
- Step size $h$ and error estimate $E$ [S1].

**Steps:**
1. **Euler Estimate:** Compute the next state using Euler’s method (first-order) with current step size $h$ [S1].
   $$ x_{E} = x_n + h \cdot v $$
   $$ V_{E} = V_n + h \cdot f(x_n) $$
   Where $f(x)$ represents the derivative of the state (e.g., radiance change rate) [G].
2. **Runge-Kutta 2 Estimate:** Compute the next state using a second-order Runge-Kutta method (RK2) with the same step size $h$ [S1].
   $$ k_1 = f(x_n) $$
   $$ k_2 = f(x_n + \tfrac{h}{2} v) $$
   $$ V_{RK2} = V_n + \tfrac{h}{2} (k_1 + k_2) $$
   (The specific RK2 variant used in [S1] compares the relative error between the Euler solution and the RK2 solution [S1].)
3. **Error Estimation:** Calculate the relative error $E$ between the Euler solution $V_E$ and the RK2 solution $V_{RK2}$ [S1].
   $$ E = \frac{|V_{RK2} - V_E|}{|V_{RK2}| + \epsilon} $$
   Where $\epsilon$ is a small constant to prevent division by zero [G].
4. **Step Size Adjustment:** Compare $E$ against the tolerance $\tau$ [S1].
   - If $E \le \tau$: The error is acceptable [S1]. Increase step size for speed.
     $$ h_{\text{new}} = h \cdot \left( \frac{\tau}{E} \right)^{1/2} $$
     (Using a safety factor $\alpha < 1$, typically 0.9, is standard practice [G].)
   - If $E > \tau$: The error is too high. Decrease step size for accuracy.
     $$ h_{\text{new}} = h \cdot \left( \frac{\tau}{E} \right)^{1/2} $$
     (Clamp $h_{\text{new}}$ to a minimum value to prevent infinite loops [G].)
5. **Clamping:** Ensure $h_{\text{new}}$ does not exceed $h_{\max}$ if defined [S1].
6. **Advance:** Set $x_{n+1} = x_n + h_{\text{new}} \cdot v$ and repeat [S1].

**Pitfalls:**
- In scenes with high-frequency illumination (e.g., sharp light beams), the step size may increase in dark, low-error regions, causing the method to skip the high-frequency light entirely [S1]. This results in perceivably wrong renders even with restrictive tolerances [S1].
- A maximum step size constraint is necessary to mitigate the skipping artifact [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_step_method(x_n, V_n, ray_direction, sigma_t, L_e, tolerance, h_max=None, h_init=0.01, min_h=1e-6, max_dist=100.0):
    h = h_init
    safety_factor = 0.9
    epsilon = 1e-8
    t = 0.0
    
    while True:
        # 1. Euler Estimate
        f_n = sigma_t(x_n) + L_e(x_n) # Derivative of radiance state [G]
        V_E = V_n + h * f_n
        x_E = x_n + h * ray_direction
        
        # 2. RK2 Estimate
        k1 = f_n
        x_mid = x_n + 0.5 * h * ray_direction
        k2 = sigma_t(x_mid) + L_e(x_mid)
        V_RK2 = V_n + 0.5 * h * (k1 + k2)
        
        # 3. Error Estimation
        error = abs(V_RK2 - V_E) / (abs(V_RK2) + epsilon)
        
        # 4. Step Size Adjustment
        h_new = h * safety_factor * (tolerance / error)**0.5
        
        # 5. Clamping
        if h_max is not None:
            h_new = min(h_new, h_max)
        h_new = max(h_new, min_h)
        
        # 6. Advance
        t += h_new
        x_n = x_n + h_new * ray_direction
        V_n = V_RK2 # Use the higher order estimate for the state
        h = h_new
        
        # Termination check (standard volume rendering guard) [G]
        if t >= max_dist or sigma_t(x_n) > 100.0:
            break
```
## Subtopics

### [Adaptive Time Integration (Steady/Particle)](21524-adaptive-time-integration-steady-particle.md)
Adaptive Time Integration is a numerical method for integrating particle trajectories in steady or unsteady flow volumes that dynamically adjusts the integration step size to maintain a constant local truncation error. It distinguishes itself from fixed-step methods by using error estimation to lengthen steps when accuracy is sufficient (increasing speed) and shorten them when error exceeds a threshold (increasing accuracy). This method builds on [Adaptive Step Method](18199-adaptive-step-method.md) by applying specific step-size update rules derived from Runge-Kutta error estimates.

## Operating characteristics
- **Time Complexity:** Variable per step, but generally faster than fixed-step high-order methods for smooth regions due to larger steps [S1].
- **Measured Performance:** Tested on an Intel Core i5 at 2.4GHz with 4GB RAM, 800x600 resolution [S1]. For lower tolerances, it achieves better accuracy than Euler [S1].
- **Strengths:** More user-friendly than fixed step size methods because a tolerance parameter is easier to control than step size [S1].
- **Limitations:** Can fail on high-frequency illumination without a maximum step size constraint, leading to artifacts where light beams are skipped [S1].
- **When to use:** When a balance of accuracy and speed is needed and the scene does not have extremely sharp, high-frequency lighting features that are critical to capture [S1].
- **When not to use:** In scenes with high-frequency illumination where skipping light beams causes visible artifacts, unless a maximum step size is enforced [S1].
## Background
The method was described in "Differential Ray Marching" (2012) [S1]. It is part of a family of numerical methods tested for volume rendering, including Euler and fixed-step Runge-Kutta methods [S1]. The approach leverages the fact that larger steps are less accurate but faster, while smaller steps are more accurate but slower [S1]. By comparing Euler and RK2 solutions, it estimates the error without knowing the exact function, which is unknown in the context of solving the radiative transfer equation [S1].
## Sources
[S1] Differential Ray Marching, https://doi.org/10.2312/localchapterevents/ceig/ceig12/091-098, fetched 2026-10-26
