# Inverse Rendering with Exponential Phase Function

Also called: Inverse Rendering with Proposed Phase Function, Physics-based Differential Renderer for Slab Estimation

## Overview
This method estimates the scattering parameters (extinction coefficient $\sigma_t$, scattering coefficient $\sigma_s$, and phase function parameters $\Phi_p$) of a homogeneous translucent slab from captured images using a physics-based differentiable renderer [S1, unofficial]. It distinguishes itself by employing a three-degree exponential phase function and a robust log-intensity optimization strategy with random bias to handle high dynamic ranges and noise, addressing the overfitting and noise amplification limitations of standard least-squares and Two-term Henyey-Greenstein (HG) fitting [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $K$ captured images $I_{l_i}$ of a slab with known geometry and known beam light source directions $l_i$ [S1, unofficial].
*   **Outputs:** Estimated parameters $\theta^* = (\sigma_t^*, \sigma_s^*, \Phi_p^*)$ [S1, unofficial].

**Data Structures**
*   **Phase Function Parameters $\Phi_p$:** For the three-degree proposed phase function, the base polynomial is $Q_i = \mu_i$, resulting in $\Phi_p = (b_1, b_2, b_3)$ [S1, unofficial].
*   **Bias $\delta$:** A positive constant added to intensity values before logarithmic transformation to handle zero/negative values and modify dynamic range [S1, unofficial].

**Numbered Steps**
1.  **Preprocessing:** Normalize the captured images so that the average intensity of the entire image set is $1$ to ignore light source intensity differences between real and synthesized scenes [S1, unofficial].
2.  **Data Reduction:** Select only a horizontal line of pixels on the symmetric line of the scattering spot from each captured image and synthesize only this single line to reduce computational cost [S1, unofficial].
3.  **Initialization:** Initialize the scattering parameters $\sigma_t, \sigma_s, \Phi_p$ [G]. Start rendering with a low sample-per-pixel count of $128$ [S1, unofficial].
4.  **Optimization Loop:**
    a. Render the synthetic image line $I(\sigma_t, \sigma_s, \Phi_p, l_i)$ using the differentiable renderer [S1, unofficial].
    b. Compute the loss using the log-intensity with bias formulation [S1, unofficial].
    c. Update parameters using gradient descent [G].
    d. Randomly alternate the bias $\delta$ during optimization to secure a global solution across different intensity sub-ranges [S1, unofficial].
    e. Gradually increase the sample-per-pixel count whenever the loss gets smaller and stable [S1, unofficial].
5.  **Termination:** Stop when convergence criteria are met or maximum iterations are reached [G].

**Formulas**
The optimization minimizes the following loss function [S1, unofficial]:
$$ \sigma_t^*, \sigma_s^*, \Phi_p^* = \arg \min_{\sigma_t, \sigma_s, \Phi_p} \sum_{i=1}^{K} \left( \log(I_{l_i} + \delta) - \log(I(\sigma_t, \sigma_s, \Phi_p, l_i) + \delta) \right)^2 $$
Where:
*   $I_{l_i}$ is the captured image intensity at light direction $l_i$ [S1, unofficial].
*   $I(\sigma_t, \sigma_s, \Phi_p, l_i)$ is the synthesized image intensity [S1, unofficial].
*   $\delta$ is the positive bias constant [S1, unofficial].
*   $K$ is the number of light source directions [S1, unofficial].

**Parameters**
*   **Sample-per-pixel:** Starts at $128$ and increases gradually [S1, unofficial].
*   **Bias $\delta$:** Positive constant, randomly alternated during optimization [S1, unofficial].
*   **Phase Function:** Three-degree exponential phase function with $\Phi_p = (b_1, b_2, b_3)$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Overfitting Peaks:** Standard least squares overfits extremely high intensities (peaks) because the peak and tail have different magnitudes but are treated equally [S1, unofficial].
*   **Noise Amplification:** Log-intensity alone amplifies noise in dark pixels with low signal-to-noise ratio [S1, unofficial]. The bias $\delta$ is added to intensity values before taking the logarithm to handle zero/negative values and modify dynamic range, making the optimization more robust across different intensity sub-ranges [S1, unofficial].
*   **Optically Thin/Thick Media:** Optimization fails for optically thin media with large particles (strong forward scattering) because the dynamic ranges between front and back-lighting images are too different [S1, unofficial]. It also fails for optically thicker media with stronger $\sigma_t$ [S1, unofficial].
*   **Two-term HG Limitations:** Using the Two-term HG phase function results in most errors coming from fitting the peak intensities of the data profiles [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def inverse_rendering_exponential_phase(captured_lines, ray_origins, ray_directions, t_near, t_far, num_directions):
    # Initialize parameters [G]
    sigma_t = 2.0
    sigma_s = 1.8
    b1, b2, b3 = 0.1, 0.1, 0.1
    
    # Sampling schedule [S1, unofficial]
    samples_per_pixel = 128
    max_iterations = 1000
    learning_rate = 0.01
    prev_loss = float('inf')
    stable_count = 0

    for iteration in range(max_iterations):
        # Randomly alternate bias delta [S1, unofficial]
        delta = random.uniform(0.01, 0.1)
        
        loss = 0.0
        for i in range(num_directions):
            # Render only the symmetric horizontal line [S1, unofficial]
            rendered_line = render_line(
                ray_origins[i], ray_directions[i], 
                t_near, t_far, samples_per_pixel,
                sigma_t, sigma_s, b1, b2, b3, beam_dir=ray_directions[i]
            )
            captured_line = captured_lines[i]
            
            # Log-intensity loss with bias [S1, unofficial]
            for j in range(len(captured_line)):
                loss += (math.log(captured_line[j] + delta) - math.log(rendered_line[j] + delta)) ** 2

        # Compute gradients via differentiable renderer [G]
        gradients = compute_gradients(sigma_t, sigma_s, b1, b2, b3, delta, captured_lines, ray_origins, ray_directions, t_near, t_far, samples_per_pixel)

        # Update parameters [G]
        sigma_t -= learning_rate * gradients['sigma_t']
        sigma_s -= learning_rate * gradients['sigma_s']
        b1 -= learning_rate * gradients['b1']
        b2 -= learning_rate * gradients['b2']
        b3 -= learning_rate * gradients['b3']

        # Check stability and increase samples [S1, unofficial]
        if abs(prev_loss - loss) < 1e-4:
            stable_count += 1
        else:
            stable_count = 0
        prev_loss = loss

        if stable_count > 5:
            samples_per_pixel = min(samples_per_pixel * 2, 1024)
            stable_count = 0

    return sigma_t, sigma_s, b1, b2, b3

def render_line(o, d, t_near, t_far, num_steps, sigma_t, sigma_s, b1, b2, b3, beam_dir):
    """
    Renders a single ray through a homogeneous slab using ray marching.
    Handles entry/exit boundaries and computes transmittance and in-scattering.
    """
    # Ensure direction is normalized
    d_len = math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
    d = (d[0]/d_len, d[1]/d_len, d[2]/d_len)
    
    # Compute step size
    dt = (t_far - t_near) / num_steps
    if dt <= 0:
        return 0.0
        
    T = 1.0
    radiance = 0.0
    t = t_near
    
    # Precompute beam dot product for phase function
    mu = d[0]*beam_dir[0] + d[1]*beam_dir[1] + d[2]*beam_dir[2]
    phase = 1.0 + b1 * mu + b2 * mu**2 + b3 * mu**3
    
    # Ray march loop
    while t < t_far - 1e-6:
        # Accumulate scattered radiance: dL = T * sigma_s * phase * I_beam * dt
        radiance += T * sigma_s * phase * dt
        # Update transmittance: T(t+dt) = T(t) * exp(-sigma_t * dt)
        T *= math.exp(-sigma_t * dt)
        t += dt
        
    return radiance

def compute_gradients(sigma_t, sigma_s, b1, b2, b3, delta, captured_lines, ray_origins, ray_directions, t_near, t_far, samples_per_pixel):
    """
    Computes gradients of the loss with respect to parameters.
    Handled automatically by the differentiable renderer's automatic differentiation engine [G].
    """
    # [G] The differentiable renderer computes these gradients via automatic differentiation.
    pass
```

## Subtopics

### Volumetric Inverse Rendering with Differentiable Path Tracing
Uses differentiable path tracing for general volumetric scenes [G]. Choose when complex geometry and multiple scattering are required [1523-volumetric-inverse-rendering-with-differentiable-path-tracin.md].

### Inverse Rendering with Adjoint Derivatives
Uses adjoint methods for gradient computation [G]. Choose when analytical gradients are preferred over path tracing derivatives [5520-inverse-rendering-with-adjoint-derivatives.md].

### Neural Radiosity
Uses neural networks to approximate radiosity [G]. Choose for real-time approximate inverse rendering [6755-neural-radiosity.md].

### NeRV (Neural Reflectance and Visibility Fields)
Uses neural fields for reflectance and visibility [G]. Choose for high-fidelity surface material estimation [10246-nerv-neural-reflectance-and-visibility-fields.md].

## Operating characteristics
*   **Time Complexity:** High, due to the iterative nature of differentiable rendering and the need for multiple light directions [S1, unofficial]. Computational cost is reduced by rendering only a single line of pixels and starting with low samples [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The method stores scattering parameters and a single line of pixel data per iteration.
*   **Measured Performance:** The proposed phase function produces better fitting performance than the Two-term HG phase function, particularly in avoiding overfitting to peak intensities [S1, unofficial].
*   **Strengths:** Robust to high dynamic ranges via log-intensity and bias; effective for homogeneous slabs with known geometry [S1, unofficial].
*   **Limitations:** Fails for optically thin media with large particles or optically thick media with strong $\sigma_t$ due to dynamic range issues; limited to homogeneous slabs with known geometry [S1, unofficial].
*   **When to Use:** When estimating scattering parameters for homogeneous translucent slabs with known geometry and beam light sources [S1, unofficial].
*   **When Not to Use:** For optically thin/thick media with extreme scattering properties, or for complex, unknown geometries [S1, unofficial].

## Background
The method was proposed by Thanh-Trung Ngo and Hajime Nagahara in 2022 [S1, unofficial]. It is based on a physics-based differentiable renderer provided by Che et al., which is built on Mitsuba 0.5 [S1, unofficial]. The work addresses the limitations of standard least-squares and Two-term HG phase functions in inverse rendering applications, particularly for capturing real-world scattering behavior in translucent materials like wax, rubber, clay, and cheese [S1, unofficial].

## Sources
[S1] A General Scattering Phase Function for Inverse Rendering, https://doi.org/10.48550/arxiv.2209.13875, fetched 2026-10-26 (unofficial)
