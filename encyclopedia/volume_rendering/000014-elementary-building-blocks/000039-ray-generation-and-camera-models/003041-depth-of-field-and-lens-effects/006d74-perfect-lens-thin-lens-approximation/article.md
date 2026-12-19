# Perfect Lens (Thin Lens Approximation)
## Overview
The Perfect Lens method models a thin lens using the paraxial approximation to simulate depth of field effects in volume rendering [S1, unofficial]. It maps incident rays from world space to a lens plane, intersects them with a defined plane of focus, and then refracts them through the optical center to a camera plane [S1, unofficial]. This approach differs from sibling methods like [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md) by explicitly calculating the geometric intersection path through the lens center to determine the final ray direction, ensuring precise focus control based on magnification and numerical aperture [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
- `origins`: Tensor of shape $(N, 3)$ containing ray origins in world space [S1, unofficial].
- `directions`: Tensor of shape $(N, 3)$ containing ray directions in world space [S1, unofficial].
- `f`: Focal length (float) [S1, unofficial].
- `na`: Numerical aperture, defined as the inverse of the f-number (float) [S1, unofficial].
- `m`: Lens magnification (float) [S1, unofficial].
- `eps`: Numerical stability parameter, default $10^{-15}$ (float) [S1, unofficial].

**Outputs:**
- `new_origins`: Tensor of shape $(N, 3)$ representing the intersection points on the lens plane [S1, unofficial].
- `new_directions`: Tensor of shape $(N, 3)$ representing the refracted ray directions [S1, unofficial].
- `valid_mask`: Boolean tensor of shape $(N,)$ indicating which rays passed the aperture validation [S1, unofficial].

### Data Structures
- **Ray Tensor**: A batched tensor where each row is a 3D vector $(x, y, z)$ [S1, unofficial].
- **Lens Parameters**: Stored as scalar floats [S1, unofficial].
- **Plane of Focus (POF)**: A plane perpendicular to the optical axis (x-axis) at distance $pof$ from the lens center [S1, unofficial].

### Steps
1. **Transform to Lens Space**: Transform ray origins and directions from world space to lens space using the inverse camera transform [S1, unofficial]. In this implementation, the lens is centered at the origin with the optical axis aligned to the x-axis [S1, unofficial].
2. **Calculate Intersection with Lens Plane**: Compute the intersection time $t$ with the lens plane at $x=0$ [S1, unofficial]. Calculate the intersection coordinates $(y, z)$ on the lens plane [S1, unofficial].
3. **Validate Aperture**: Check if the intersection point lies within the lens radius $r_{lens}$ [S1, unofficial]. If invalid, set $t$ to NaN and mark the ray as invalid [S1, unofficial].
4. **Calculate Plane of Focus (POF)**: Determine the distance of the plane of focus from the lens center [S1, unofficial]. Adjust the sign of $pof$ to place it on the same side as the object relative to the lens [S1, unofficial].
5. **Intersect with Plane of Focus**: Calculate the intersection point $x_\star$ on the plane of focus [S1, unofficial].
6. **Calculate Camera Position**: Determine the camera position on the opposite side of the lens [S1, unofficial].
7. **Intersect with Camera Plane**: Calculate the final intersection point $x_v$ on the camera plane passing through the optical center [S1, unofficial].
8. **Compute New Direction**: The new direction is the vector from the lens intersection point $x_0$ to the camera intersection point $x_v$ [S1, unofficial].
9. **Set New Origin**: The new origin is the intersection point on the lens plane $x_0$ [S1, unofficial].
10. **Return Results**: Return the new origins, new directions, and the validity mask [S1, unofficial].

### Formulas
- $t = \frac{-\text{origins}_x}{\text{directions}_x + \epsilon}$ [S1, unofficial]
- $y = \text{origins}_y + t \cdot \text{directions}_y$, $z = \text{origins}_z + t \cdot \text{directions}_z$ [S1, unofficial]
- $r_{lens} = \frac{f \cdot na}{2}$ [S1, unofficial]
- $pof = \frac{f \cdot (m + 1)}{m}$ [S1, unofficial]
- $pof = pof \cdot \text{sign}(x_{objects})$ [S1, unofficial]
- $x_0 = x_{objects} + t \cdot \text{directions}$ [S1, unofficial]
- $t_{pof} = \frac{x_{0,x} - pof}{\text{directions}_x + \epsilon}$, $t_{pof} = -t_{pof}$, $x_\star = x_0 + t_{pof} \cdot \text{directions}$ [S1, unofficial]
- $\text{camera\_pos} = -f \cdot (1 + m) \cdot \text{sign}(x_{objects})$ [S1, unofficial]
- $d = -x_\star$, $t_{cam} = \frac{\text{camera\_pos} - x_{\star,x}}{d_x + \epsilon}$, $x_v = x_\star + t_{cam} \cdot d$ [S1, unofficial]
- $\text{new\_direction} = x_v - x_0$ [S1, unofficial]
- $p(A) = \frac{1}{\pi r_{lens}^2}$ [S1, unofficial]

### Parameters
- `f`: Focal length (float) [S1, unofficial].
- `na`: Numerical aperture, defined as the inverse of the f-number (float) [S1, unofficial].
- `m`: Lens magnification (float) [S1, unofficial].
- `eps`: Numerical stability parameter, default $10^{-15}$ (float) [S1, unofficial].

### Edge Cases and Pitfalls
- **Division by Zero**: The calculation of $t$ involves division by the x-component of the direction. A small epsilon is added to prevent division by zero [S1, unofficial].
- **Invalid Rays**: Rays that do not intersect the lens plane within the aperture are marked as invalid. Their $t$ is set to NaN, propagating NaN through subsequent geometric calculations [S1, unofficial].
- **Sign of Object Position**: The sign of the object position determines the side of the lens for the plane of focus and camera position. Incorrect sign handling inverts the optical geometry [S1, unofficial].
- **Paraxial Limitation**: The method assumes small angles and thin lens behavior; accuracy degrades for wide apertures or large field-of-view rays [G].

### Sampling Points on the Lens Disk
To sample points uniformly on the lens disk for Monte Carlo integration:
1. Generate $r_{squared} = \text{rand()} \cdot r_{lens}^2$ [S1, unofficial].
2. Generate $\theta = \text{rand()} \cdot 2\pi$ [S1, unofficial].
3. Convert to Cartesian coordinates: $y = \sqrt{r_{squared}} \cdot \cos(\theta)$, $z = \sqrt{r_{squared}} \cdot \sin(\theta)$ [S1, unofficial].
4. The probability density is $p(A) = \frac{1}{\pi r_{lens}^2}$ [S1, unofficial].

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
    t_pof = (x_0[:, 0] - pof) / (d_0[:, 0] + eps)
    t_pof = -t_pof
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
The Perfect Lens method is based on the thin lens approximation, a common model in optics for simulating depth of field [S1, unofficial]. It is implemented in the `gradoptics` library, which focuses on gradient-based optics simulations [S1, unofficial]. The method is particularly useful in scientific visualization and volume rendering where precise control over focus is required [S1, unofficial].
## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
