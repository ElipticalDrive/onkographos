# Sabella's Density Emitter

Also called: Sabella's Method

## Overview
Sabella's Density Emitter is a volume rendering technique that models particle density as a continuous function rather than discrete entities, enabling varying light intensity along a ray [S1, unofficial]. It distinguishes itself from Blinn’s fixed-intensity approach by modulating the brightness contribution of each sample with a density-dependent emission term [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A parameterized density field $\rho(x, y, z)$, ray parameter bounds $t_1$ and $t_2$, and constant parameters $R$ and $\beta$ [S1, unofficial].
*   **Output:** The calculated brightness (intensity) reaching the eye [S1, unofficial].

**Data Structures:**
The method operates on a continuous density field $\rho$ [S1, unofficial]. During ray traversal, the implementation tracks accumulated statistics:
*   $M$: The maximum (peak) density value encountered along the ray [S1, unofficial].
*   $D$: The ray parameter distance at which the peak value $M$ occurs [S1, unofficial].
*   $C$: The center of gravity of the density distribution along the ray [S1, unofficial].
*   $R$: A constant parameter used in the emission term [S1, unofficial].

**Formulas:**
The brightness $B$ is computed by integrating the emission along the ray path:

$$ B = \int_{t_1}^{t_2} \frac{R}{\rho(t)} e^{-\int_{t_1}^{t} \rho(\tau) d\tau} dt $$

Where:
*   $\rho(t)$ denotes the parameterized density field $\rho(x(t), y(t), z(t))$ [S1, unofficial].
*   $R$ is a constant scaling parameter [S1, unofficial].
*   $\beta$ is a parameter value that adjusts the rate of attenuation [S1, unofficial].
*   $t_1$ and $t_2$ represent the start and end voxel parameters on the ray path [S1, unofficial].

**Steps:**
1.  Sample the density field $\rho(t)$ at discrete intervals between $t_1$ and $t_2$ [S1, unofficial].
2.  Compute the cumulative partial attenuation integral $A(t) = \int_{t_1}^{t} \rho(\tau) d\tau$ for each sample point [S1, unofficial].
3.  Evaluate the integrand $\frac{R}{\rho(t)} e^{-A(t)}$ at each sample [S1, unofficial].
4.  Numerically integrate the result over $t \in [t_1, t_2]$ to yield Brightness [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sabella_density_emitter(ray_origin, ray_direction, t1, t2, density_field, R, num_samples):
    """
    Calculates brightness using Sabella's Density Emitter method.
    
    Args:
        ray_origin: 3D start point of the ray.
        ray_direction: Normalized 3D direction vector.
        t1: Start parameter on the ray path.
        t2: End parameter on the ray path.
        density_field: Function rho(x,y,z) returning density at a 3D point.
        R: Constant emission scaling parameter.
        num_samples: Number of discrete samples along the ray.
        
    Returns:
        brightness: The calculated intensity.
    """
    dt = (t2 - t1) / num_samples
    brightness = 0.0
    partial_attenuation = 0.0
    
    # Precompute densities and cumulative partial attenuation
    densities = []
    partial_integrals = []
    
    for i in range(num_samples + 1):
        t = t1 + i * dt
        pos_x = ray_origin.x + t * ray_direction.x
        pos_y = ray_origin.y + t * ray_direction.y
        pos_z = ray_origin.z + t * ray_direction.z
        rho = density_field(pos_x, pos_y, pos_z)
        densities.append(rho)
        
        if i > 0:
            partial_attenuation += rho * dt
        partial_integrals.append(partial_attenuation)
        
    # Numerical integration of the brightness formula
    for i in range(num_samples):
        t_mid = t1 + (i + 0.5) * dt
        rho_mid = (densities[i] + densities[i+1]) / 2.0
        att_mid = partial_integrals[i]
        
        # Guard against division by zero
        if rho_mid < 1e-6:
            term = 0.0
        else:
            term = (R / rho_mid) * math.exp(-att_mid)
            
        brightness += term * dt
        
    return brightness
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The term $\frac{R}{\rho(t)}$ requires $\rho(t) \neq 0$; a guard clause or epsilon offset is required when the density field contains zero values [G].
*   **Precision:** The nested integrals can accumulate floating-point errors; high-resolution sampling or cumulative array precomputation is recommended [G].
*   **Boundary Conditions:** $t_1$ and $t_2$ must be correctly identified as the entry and exit voxel parameters on the ray path [S1, unofficial].

## Subtopics

### [Density Emitter Model](11205-density-emitter-model.md)
Simulates light from translucent objects by treating volumetric data samples as density emitters. It sets itself apart from Sabella's Density Emitter by explicitly defining the intensity accumulation formula and mapping ray-cast statistics ($M$, $D$, $C$) to color parameters for visual effects. Choose this variant when explicit statistical mapping to color is required rather than direct brightness integration.

## Operating characteristics
*   **Complexity:** The method requires nested integration per ray, leading to $O(N^2)$ complexity with naive evaluation, or $O(N)$ with precomputed cumulative density arrays, where $N$ is the number of samples per ray [G].
*   **Performance:** The source does not provide specific measured performance metrics, hardware configurations, or resolution data [S1, unofficial].
*   **Strengths:** Allows varying light intensity based on local density, unlike Blinn's fixed-intensity method [S1, unofficial].
*   **Limitations:** Computationally more expensive than simple alpha blending due to the complex integrand and nested accumulation [G].

## Background
Sabella's method was presented by Sabella in 1988 [S1, unofficial]. It is a variation on the general ray-casting theme and is similar to Blinn's method [Bli82], but improves upon it by allowing varying densities where Blinn's method is fixed [S1, unofficial]. The method is discussed in the context of forward projection and volume rendering overviews [S1, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
