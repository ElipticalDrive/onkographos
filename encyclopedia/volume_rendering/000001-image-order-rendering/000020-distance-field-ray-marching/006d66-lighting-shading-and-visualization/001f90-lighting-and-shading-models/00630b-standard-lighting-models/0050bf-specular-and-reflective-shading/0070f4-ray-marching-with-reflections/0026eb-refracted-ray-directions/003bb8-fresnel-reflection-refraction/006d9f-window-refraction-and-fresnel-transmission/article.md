# Window Refraction and Fresnel Transmission

Also called: Fresnel Transmission, Window Refraction

## Overview
This method models light transmission through a planar window, defined as a medium with a refractive index between two parallel surfaces [S1, unofficial]. It calculates the refracted ray direction using Snell's law and applies Fresnel coefficients to determine transmission loss, updating the ray's luminosity accordingly [S1, unofficial].

## How it works
**Inputs:**
- Ray origins: `origins` (array of shape $(N, 3)$) [S1, unofficial].
- Ray directions: `directions` (array of shape $(N, 3)$) [S1, unofficial].
- Incident luminosity: `incident_rays.luminosities` (array of shape $(N,)$) [S1, unofficial].
- Window parameters: `left_interface_x_position`, `right_interface_x_position`, `n_ext`, `n_glass`, `diameter`, `eps` [S1, unofficial].
- Window normal: `window_normal` (array of shape $(3)$, typically $[1, 0, 0]$ for a window perpendicular to the x-axis) [G].

**Outputs:**
- Refracted ray directions: `direction_refracted_rays` (array of shape $(N, 3)$) [S1, unofficial].
- Updated luminosity: `output_rays.luminosities` (array of shape $(N,)$) [S1, unofficial].

**Data Structures:**
The `Window` object holds the following fields: `left_interface_x_position` (float), `right_interface_x_position` (float), `n_ext` (float), `n_glass` (float), `diameter` (float), `eps` (float), and `w2obj` (SimpleTransform object) [S1, unofficial].

**Parameters:**
- `n_ext`: Refractive index of the external medium. Typical value: 1.000293 [S1, unofficial].
- `n_glass`: Refractive index of the medium (glass). Typical value: 1.494 [S1, unofficial].
- `diameter`: Diameter of the interfaces. Typical value: 0.137 [S1, unofficial].
- `eps`: Parameter used for numerical stability in division operations. Default value: 1e-15 [S1, unofficial].

**Steps:**

1.  **Compute Intersection with Left Interface:**
    Calculate the intersection time $t$ with the left interface plane [S1, unofficial].
    $$ t = \frac{\text{left\_interface\_x\_position} - \text{origins}[:, 0]}{\text{directions}[:, 0] + \epsilon} $$
    where $\epsilon$ prevents division by zero [S1, unofficial].

2.  **Compute Intersection Coordinates:**
    Calculate the $y$ and $z$ coordinates of the intersection point on the left interface [S1, unofficial].
    $$ y = \text{origins}[:, 1] + t \times \text{directions}[:, 1] $$
    $$ z = \text{origins}[:, 2] + t \times \text{directions}[:, 2] $$

3.  **Filter Invalid Intersections:**
    Evaluate the condition $\text{condition} = (t > 10^{-3}) \ \& \ (y^2 + z^2 < (\text{diameter} / 2)^2)$ [S1, unofficial]. If the condition is false, set $t$ to infinity to discard the ray [S1, unofficial].

4.  **Calculate Refracted Direction:**
    Use Snell's law in vector form [S1, unofficial]. Compute $\mu = n_{ext} / n_{glass}$, $c = \mathbf{n} \cdot \mathbf{d}$, and $\text{tmp} = 1 - \mu^2 (1 - c^2)$ [S1, unofficial]. Compute $\text{direction\_refracted\_rays} = \sqrt{\text{tmp}} \times \mathbf{n} + \mu \times (\mathbf{d} - c \times \mathbf{n})$ [S1, unofficial]. If $\text{tmp} < 0$, total internal reflection occurs and transmission is zero [G].

5.  **Calculate Fresnel Transmission Coefficient:**
    Compute the reflectance for s-polarized ($r_s$) and p-polarized ($r_p$) light [S1, unofficial]. Let $n_1 = n_{ext}$, $n_2 = n_{glass}$, $\cos\theta = c$, and $\sin\theta = \sqrt{1 - c^2}$ [G].
    $$ r_s = \left| \frac{n_1 \cos\theta - n_2 \sqrt{1 - (\frac{n_1}{n_2} \sin\theta)^2}}{n_1 \cos\theta + n_2 \sqrt{1 - (\frac{n_1}{n_2} \sin\theta)^2}} \right|^2 $$
    $$ r_p = \left| \frac{n_1 \sqrt{1 - (\frac{n_1}{n_2} \sin\theta)^2} - n_2 \cos\theta}{n_1 \sqrt{1 - (\frac{n_1}{n_2} \sin\theta)^2} + n_2 \cos\theta} \right|^2 $$
    The transmission coefficient is $\text{trans\_coeff} = 1 - 0.5 \times (r_s + r_p)$ [S1, unofficial].

6.  **Update Luminosity:**
    $$ \text{output\_rays.luminosities} = \text{incident\_rays.luminosities} \times \text{trans\_coeff} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def window_refraction_and_fresnel_transmission(
    origins,
    directions,
    incident_luminosities,
    left_interface_x_position,
    right_interface_x_position,
    n_ext,
    n_glass,
    diameter,
    eps=1e-15,
    window_normal=None
):
    """
    Models refraction and Fresnel transmission through a planar window.
    
    Parameters:
    origins: (N, 3) array of ray origins.
    directions: (N, 3) array of ray directions.
    incident_luminosities: (N,) array of incident ray luminosities.
    left_interface_x_position: float, x-coordinate of the left interface.
    right_interface_x_position: float, x-coordinate of the right interface.
    n_ext: float, refractive index of the external medium.
    n_glass: float, refractive index of the glass medium.
    diameter: float, diameter of the circular interfaces.
    eps: float, numerical stability parameter.
    window_normal: (3,) array, surface normal. Defaults to [1, 0, 0].
    
    Returns:
    refracted_directions: (N, 3) array of refracted ray directions.
    output_luminosities: (N,) array of updated ray luminosities.
    """
    N = origins.shape[0]
    if window_normal is None:
        window_normal = np.array([1.0, 0.0, 0.0])
        
    refracted_directions = np.zeros_like(directions)
    output_luminosities = np.zeros(N)
    
    # Step 1: Compute intersection time t with the left interface
    t = (left_interface_x_position - origins[:, 0]) / (directions[:, 0] + eps)
    
    # Step 2: Compute intersection coordinates y and z
    y = origins[:, 1] + t * directions[:, 1]
    z = origins[:, 2] + t * directions[:, 2]
    
    # Step 3: Filter invalid intersections
    valid_mask = (t > 1e-3) & ((y ** 2 + z ** 2) < (diameter / 2) ** 2)
    t[~valid_mask] = np.inf
    
    # Initialize outputs for invalid rays
    refracted_directions[~valid_mask] = directions[~valid_mask]
    output_luminosities[~valid_mask] = 0.0
    
    if np.any(valid_mask):
        valid_dirs = directions[valid_mask]
        valid_lum = incident_luminosities[valid_mask]
        
        # Step 4: Calculate refracted direction using Snell's law
        mu = n_ext / n_glass
        c = np.sum(window_normal * valid_dirs, axis=1)
        tmp = 1.0 - mu ** 2 * (1.0 - c ** 2)
        
        # Clamp sqrt argument to handle total internal reflection [G]
        sqrt_tmp = np.sqrt(np.maximum(tmp, 0.0))
        
        refracted_directions[valid_mask] = (
            sqrt_tmp[:, np.newaxis] * window_normal + 
            mu * (valid_dirs - c[:, np.newaxis] * window_normal)
        )
        
        # Step 5: Calculate Fresnel transmission coefficient
        n1 = n_ext
        n2 = n_glass
        cos_theta = c
        sin_theta = np.sqrt(np.maximum(1.0 - cos_theta ** 2, 0.0))
        
        term = (n1 / n2) * sin_theta
        sqrt_term = np.sqrt(np.maximum(1.0 - term ** 2, 0.0))
        
        # Avoid division by zero [G]
        denom_s = n1 * cos_theta + n2 * sqrt_term
        denom_s = np.where(np.abs(denom_s) < eps, eps, denom_s)
        r_s = ((n1 * cos_theta - n2 * sqrt_term) / denom_s) ** 2
        
        denom_p = n1 * sqrt_term + n2 * cos_theta
        denom_p = np.where(np.abs(denom_p) < eps, eps, denom_p)
        r_p = ((n1 * sqrt_term - n2 * cos_theta) / denom_p) ** 2
        
        trans_coeff = 1.0 - 0.5 * (r_s + r_p)
        
        # Step 6: Update ray luminosity
        output_luminosities[valid_mask] = valid_lum * trans_coeff
        
    return refracted_directions, output_luminosities
```

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of rays, as all operations are vectorized element-wise arithmetic [G].
- **Memory Complexity:** $O(N)$ for storing intermediate arrays such as $t$, $y$, $z$, and $\text{tmp}$ [G].
- **Strengths:** Accurately models transmission loss at dielectric interfaces using standard Fresnel equations [S1, unofficial].
- **Limitations:** Assumes a planar window with parallel surfaces [S1, unofficial]. Does not account for multiple internal reflections within the glass medium [G].
- **When to use:** When rendering scenes with planar transparent barriers where angular-dependent transmission loss is required [G].
- **When not to use:** For curved glass surfaces, thick glass with significant internal scattering, or when multiple internal reflections are required [G].

## Background
Not given in the sources.

## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
