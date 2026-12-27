# Perfect Lens (Thin Lens Approximation)
## Overview
The Perfect Lens method models a thin lens using the paraxial approximation, mapping incident rays to a plane of focus and then to a camera plane based on magnification and focal length [S1, unofficial].
## How it works
### Inputs and Outputs
The method takes batched ray origins and directions, along with lens parameters, as inputs [S1, unofficial]. It outputs the transformed ray origins (intersection points on the lens plane), the new ray directions (mapped toward the camera plane), and a boolean validity mask indicating which rays passed the aperture validation [S1, unofficial].
### Data Structures
Rays are stored as batched tensors where each row represents a 3D vector $(x, y, z)$ [S1, unofficial]. Lens parameters are stored as scalar floats [S1, unofficial]. The plane of focus (POF) is defined as a plane perpendicular to the optical axis (x-axis) at distance $pof$ from the lens center [S1, unofficial].
### Steps
1. Transform incident rays from world space to lens space using the inverse transform [S1, unofficial]. The lens is centered at the origin with the optical axis aligned to the x-axis [S1, unofficial].
2. Compute the intersection time $t$ with the lens plane at $x=0$ [S1, unofficial]. Calculate the intersection coordinates $(y, z)$ on the lens plane [S1, unofficial].
3. Validate the aperture: keep $t$ if $t > 0$ and $(y^2 + z^2) < (f \cdot na / 2)^2$; otherwise set $t$ to NaN [S1, unofficial].
4. Calculate the object position $x_{\text{objects}}$ from the transformed origins [S1, unofficial].
5. Determine the plane of focus distance $pof$ and adjust its sign to place it on the same side as the object relative to the lens [S1, unofficial].
6. Intersect the ray with the plane of focus to find $x_\star$ [S1, unofficial].
7. Calculate the camera position on the opposite side of the lens [S1, unofficial].
8. Intersect the ray with the camera plane passing through the optical center to find $x_v$ [S1, unofficial].
9. Compute the new direction as the vector from the lens intersection $x_0$ to the camera intersection $x_v$ [S1, unofficial].
10. Return the transformed ray origins ($x_0$), new directions, and the validity mask [S1, unofficial].
### Formulas
- $t = \frac{-\text{origins}_x}{\text{directions}_x + \epsilon}$ [S1, unofficial]
- $y = \text{origins}_y + t \cdot \text{directions}_y$, $z = \text{origins}_z + t \cdot \text{directions}_z$ [S1, unofficial]
- $r_{\text{lens}} = \frac{f \cdot na}{2}$ [S1, unofficial]
- $pof = \frac{f \cdot (m + 1)}{m}$ [S1, unofficial]
- $pof = pof \cdot \text{sign}(x_{\text{objects}})$ [S1, unofficial]
- $x_0 = \text{origins} + t \cdot \text{directions}$ [S1, unofficial]
- $t_{\text{pof}} = -\frac{x_{0,x} - pof}{\text{directions}_x + \epsilon}$, $x_\star = x_0 + t_{\text{pof}} \cdot \text{directions}$ [S1, unofficial]
- $\text{camera\_pos} = -f \cdot (1 + m) \cdot \text{sign}(x_{\text{objects}})$ [S1, unofficial]
- $d = -x_\star$, $t_{\text{cam}} = \frac{\text{camera\_pos} - x_{\star,x}}{d_x + \epsilon}$, $x_v = x_\star + t_{\text{cam}} \cdot d$ [S1, unofficial]
- $\text{new\_direction} = x_v - x_0$ [S1, unofficial]
- $p(A) = \frac{1}{\pi r_{\text{lens}}^2}$ [S1, unofficial]
### Parameters
- `f`: Focal length (float) [S1, unofficial].
- `na`: Numerical aperture, defined as the inverse of the f-number (float) [S1, unofficial].
- `m`: Lens magnification (float) [S1, unofficial].
- `eps`: Numerical stability parameter, default $10^{-15}$ (float) [S1, unofficial].
### Edge Cases and Pitfalls
- **Division by Zero**: The calculation of $t$ involves division by the x-component of the direction, so a small epsilon is added to prevent division by zero [S1, unofficial].
- **Invalid Rays**: Rays that do not intersect the lens plane within the aperture are marked as invalid, and their $t$ is set to NaN, which propagates NaN through subsequent geometric calculations [S1, unofficial].
- **Sign of Object Position**: The sign of the object position determines the side of the lens for the plane of focus and camera position [S1, unofficial].
- **Paraxial Limitation**: The method assumes small angles and thin lens behavior, so accuracy degrades for wide apertures or large field-of-view rays [G].
### Sampling Points on the Lens Disk
To sample points uniformly on the lens disk for Monte Carlo integration:
1. Generate $r_{\text{squared}} = \text{rand()} \cdot r_{\text{lens}}^2$ [S1, unofficial].
2. Generate $\theta = \text{rand()} \cdot 2\pi$ [S1, unofficial].
3. Convert to Cartesian coordinates: $y = \sqrt{r_{\text{squared}}} \cdot \cos(\theta)$, $z = \sqrt{r_{\text{squared}}} \cdot \sin(\theta)$ [S1, unofficial].
4. The probability density is $p(A) = \frac{1}{\pi r_{\text{lens}}^2}$ [S1, unofficial].
### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def perfect_lens_step(origins, directions, f, na, m, eps=1e-15):
    # Step 1: Transform to lens space (inverse transform applied externally)
    # Step 2: Calculate intersection with lens plane at x=0
    t = -origins[:, 0] / (directions[:, 0] + eps)
    y = origins[:, 1] + t * directions[:, 1]
    z = origins[:, 2] + t * directions[:, 2]

    # Step 3: Validate aperture
    lens_radius = f * na / 2.0
    valid_mask = (t > 0) & ((y**2 + z**2) < lens_radius**2)
    t = torch.where(valid_mask, t, torch.tensor(float('nan'), device=t.device))

    # Step 4: Calculate intersection point on lens plane x_0
    x_objects = origins[:, 0]
    x_0 = origins + t.unsqueeze(1) * directions

    # Step 5: Calculate Plane of Focus (POF)
    pof = f * (m + 1) / m
    pof = pof * torch.sign(x_objects)

    # Step 6: Intersect with Plane of Focus
    d_0 = directions
    t_pof = -(x_0[:, 0] - pof) / (d_0[:, 0] + eps)
    x_star = x_0 + t_pof.unsqueeze(1) * d_0

    # Step 7: Calculate Camera Position
    camera_pos = -f * (1 + m) * torch.sign(x_objects)

    # Step 8: Intersect with Camera Plane
    d = -x_star
    t_cam = (camera_pos - x_star[:, 0]) / (d[:, 0] + eps)
    x_v = x_star + t_cam.unsqueeze(1) * d

    # Step 9: Compute New Direction
    new_directions = x_v - x_0

    # Step 10: Set New Origin
    new_origins = x_0

    return new_origins, new_directions, valid_mask

def sample_lens_disk(lens_radius, num_samples, device='cpu'):
    # Step 1: Generate r_squared
    r_squared = torch.rand(num_samples, device=device) * lens_radius**2
    # Step 2: Generate theta
    theta = torch.rand(num_samples, device=device) * 2 * math.pi
    # Step 3: Convert to Cartesian coordinates
    y = torch.sqrt(r_squared) * torch.cos(theta)
    z = torch.sqrt(r_squared) * torch.sin(theta)
    # Step 4: Return points and PDF
    points = torch.zeros((num_samples, 3), device=device)
    points[:, 1] = y
    points[:, 2] = z
    pdf = 1.0 / (math.pi * lens_radius**2)
    return points, pdf
```
## Operating characteristics
Not given in the sources.
## Background
The Perfect Lens method is based on the thin lens approximation, a common model in optics for simulating depth of field [S1, unofficial]. It is implemented in the `gradoptics` library, which focuses on gradient-based optics simulations [S1, unofficial].
## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
