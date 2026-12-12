# Polygon-based CGH generation
Also called: Polygon Plane Method

## Overview
The Polygon-based CGH generation method synthesizes computer-generated holograms by decomposing a 3D scene into a set of 2D polygonal surfaces, treating each surface as a continuous light-emitting element whose contribution is propagated to the hologram plane [S1, S2]. It solves the computational bottleneck of point-cloud synthesis by reducing the number of scene elements required to approximate a geometry, thereby lowering the complexity of the wavefield superposition [S1]. The method is typically less computationally expensive than point-cloud synthesis when scene complexity is not high, because the number of polygons needed to approximate the scene is lower than the number of points in a point-cloud representation [S1].

## How it works
The method relies on plane-wave spectrum theory and spherical-wave diffraction theory to propagate the wavefield from the object plane to the hologram plane [S2]. The core challenge is that standard propagation algorithms assume the source plane is parallel to the hologram plane; therefore, the algorithm must transform arbitrarily oriented polygon planes into a local coordinate system aligned with the propagation direction [S2].

### Inputs and Outputs
- **Inputs**:
  - A 3D scene defined by a mesh of $N$ polygons [G].
  - Each polygon is defined by its vertices in global coordinates $(x, y, z)$ [G].
  - Wavelength of reconstruction light $\lambda$ [S2].
  - Propagation distance $d$ from the object plane to the hologram plane [S2].
  - Hologram plane dimensions and pixel pitch [G].
- **Outputs**:
  - Complex amplitude distribution $H(x, y)$ on the hologram plane [S2].

### Data Structures
1. **Polygon Vertex List**: A list of $N$ polygons [G]. Each polygon $i$ contains a list of vertices $V_{i,j} = (x_{i,j}, y_{i,j}, z_{i,j})$ [G].
2. **Transformation Matrix $T$**: A $3 \times 3$ matrix used to map global coordinates to local coordinates for each polygon [S2].
   $$ T = \begin{bmatrix} a_1 & a_2 & a_3 \\ a_4 & a_5 & a_6 \\ a_7 & a_8 & a_9 \end{bmatrix} $$
   The inverse transformation is given by $k = T^{-1} \hat{k}$, where $k$ is the wave vector in global coordinates and $\hat{k}$ is in local coordinates [S2].

### Numbered Steps

1. **Scene Decomposition**: Divide the 3D object into micro-polygon planes [S2]. Each plane is generally not parallel to the hologram plane [S2].
2. **Coordinate Transformation Setup**: For each polygon, determine the transformation matrix $T$ that aligns the polygon's normal with the propagation direction (z-axis) [S2].
3. **Local Spectrum Calculation**: Calculate the local spectrum of the polygon in its local coordinate system $(\hat{u}, \hat{v})$ [S2]. The complex amplitude in the local domain is denoted as $\hat{e}[\hat{u}(u,v), \hat{v}(u,v)]$ [S2].
4. **Jacobian Computation**: Compute the Jacobian determinant $J(u, v)$ to account for the coordinate transformation between global spatial frequencies $(u, v)$ and local spatial frequencies $(\hat{u}, \hat{v})$ [S2].
   $$ J(u, v) = \frac{\partial \hat{u}}{\partial u} \frac{\partial \hat{v}}{\partial v} - \frac{\partial \hat{u}}{\partial v} \frac{\partial \hat{v}}{\partial u} $$
   Using the matrix elements $a_i$, this expands to:
   $$ J(u, v) = (a_2 a_6 - a_3 a_5) \frac{\partial w}{\partial u} + (a_3 a_4 - a_1 a_6) \frac{\partial w}{\partial v} + (a_1 a_5 - a_2 a_4) $$
   where $w$ represents the coordinate transformation function [S2]. For linear rotations, the partial derivatives are constant, reducing $J$ to the determinant of the frequency transformation submatrix [G].
5. **Wavefield Propagation Integration**: Integrate the contribution of the polygon to the hologram plane using the plane-wave spectrum propagation formula [S2]:
   $$ H(x, y) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} \hat{e}[\hat{u}(u,v), \hat{v}(u,v)] \exp \left[ i 2\pi ( \hat{u}(u,v) x + \hat{v}(u,v) y ) \right] J(u,v) \exp \left[ i k d \sqrt{1 - \lambda^2 u^2 - \lambda^2 v^2} \right] du dv $$
   Where:
   - $k = 2\pi/\lambda$ is the wavenumber [S2].
   - $d$ is the propagation distance [S2].
   - $\lambda$ is the wavelength [S2].
   - $u, v$ are spatial frequencies in the global system [S2].
6. **Superposition**: Sum the contributions $H_i(x, y)$ from all $N$ polygons to obtain the total hologram [S1].
   $$ H_{total}(x, y) = \sum_{i=1}^{N} H_i(x, y) $$
   [S1]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import cmath

def polygon_based_cgh(polygons, wavelength, propagation_distance, hologram_shape, pixel_pitch):
    """
    Generates a CGH using the Polygon Plane Method.
    
    Args:
        polygons: List of polygons. Each polygon is a list of 3D vertex tuples.
        wavelength: Float, wavelength of light lambda.
        propagation_distance: Float, distance d from object to hologram.
        hologram_shape: Tuple (H, W), height and width of hologram in pixels.
        pixel_pitch: Float, physical size of one hologram pixel in meters.
        
    Returns:
        hologram: 2D list of complex amplitudes.
    """
    k = 2.0 * math.pi / wavelength
    H, W = hologram_shape
    # Initialize hologram array with zeros
    hologram = [[0.0 + 0.0j for _ in range(W)] for _ in range(H)]

    # Create hologram coordinate grids in meters
    x_coords = [j * pixel_pitch for j in range(W)]
    y_coords = [i * pixel_pitch for i in range(H)]

    for polygon in polygons:
        # Step 1 & 2: Compute transformation matrix T aligning polygon normal to z-axis
        v1 = (polygon[1][0] - polygon[0][0], polygon[1][1] - polygon[0][1], polygon[1][2] - polygon[0][2])
        v2 = (polygon[2][0] - polygon[0][0], polygon[2][1] - polygon[0][1], polygon[2][2] - polygon[0][2])
        normal = _cross(v1, v2)
        normal = _normalize(normal)

        # Construct rotation matrix T such that T @ normal = (0, 0, 1)
        T = _construct_rotation_to_z(normal)
        a1, a2, a3 = T[0]
        a4, a5, a6 = T[1]
        a7, a8, a9 = T[2]

        # Step 3 & 4: Compute Jacobian determinant J
        # For a linear coordinate transform, the partial derivatives are constant [G]
        dw_du = 1.0
        dw_dv = 1.0
        J = (a2 * a6 - a3 * a5) * dw_du + (a3 * a4 - a1 * a6) * dw_dv + (a1 * a5 - a2 * a4)

        # Step 5: Define integration grid for spatial frequencies u, v
        # Bounds determined by polygon extent and wavelength [G]
        max_freq = 1.0 / wavelength
        num_steps = 100
        u_vals = [ -max_freq + 2.0 * max_freq * i / (num_steps - 1) for i in range(num_steps) ]
        v_vals = [ -max_freq + 2.0 * max_freq * j / (num_steps - 1) for j in range(num_steps) ]
        du = u_vals[1] - u_vals[0]
        dv = v_vals[1] - v_vals[0]

        polygon_contribution = [[0.0 + 0.0j for _ in range(W)] for _ in range(H)]

        for i in range(num_steps):
            u = u_vals[i]
            for j in range(num_steps):
                v = v_vals[j]

                # Compute longitudinal spatial frequency w
                arg = 1.0 - wavelength**2 * (u**2 + v**2)
                w = math.sqrt(max(0.0, arg))

                # Transform global frequencies to local frequencies using T
                # [u_hat, v_hat, w_hat]^T = T @ [u, v, w]^T
                u_hat = a1 * u + a2 * v + a3 * w
                v_hat = a4 * u + a5 * v + a6 * w

                # Local spectrum: constant amplitude over polygon area [G]
                e_hat = 1.0

                # Propagation phase term
                if arg < 0:
                    continue  # Evanescent wave, decays exponentially [G]
                prop_phase = cmath.exp(1j * k * propagation_distance * w)

                # Accumulate contribution for each hologram pixel
                for p in range(H):
                    y = y_coords[p]
                    for q in range(W):
                        x = x_coords[q]
                        # Spatial phase term: exp(i 2pi (u_hat * x + v_hat * y))
                        phase_angle = 2.0 * math.pi * (u_hat * x + v_hat * y)
                        spatial_phase = cmath.exp(1j * phase_angle)
                        
                        integrand = e_hat * spatial_phase * J * prop_phase
                        polygon_contribution[p][q] += integrand * du * dv

        # Add to total hologram
        for p in range(H):
            for q in range(W):
                hologram[p][q] += polygon_contribution[p][q]

    return hologram

def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def _normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0: return (0, 0, 0)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def _construct_rotation_to_z(normal):
    """Constructs a 3x3 rotation matrix T that rotates a given normal vector to align with the z-axis (0,0,1)."""
    n = normal
    # Axis of rotation is cross product of n and z
    axis = _cross(n, (0, 0, 1))
    angle = math.acos(max(-1.0, min(1.0, n[2]))) # n[2] is dot product with (0,0,1)
    if _normalize(axis) == (0, 0, 0):
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    axis = _normalize(axis)
    # Rodrigues' rotation formula
    K = [[0, -axis[2], axis[1]],
         [axis[2], 0, -axis[0]],
         [-axis[1], axis[0], 0]]
    # R = I + sin(theta)K + (1-cos(theta))K^2
    sin_a = math.sin(angle)
    cos_a = math.cos(angle)
    K2 = [[K[0][0]*K[0][0]+K[0][1]*K[1][0]+K[0][2]*K[2][0], K[0][0]*K[0][1]+K[0][1]*K[1][1]+K[0][2]*K[2][1], K[0][0]*K[0][2]+K[0][1]*K[1][2]+K[0][2]*K[2][2]],
          [K[1][0]*K[0][0]+K[1][1]*K[1][0]+K[1][2]*K[2][0], K[1][0]*K[0][1]+K[1][1]*K[1][1]+K[1][2]*K[2][1], K[1][0]*K[0][2]+K[1][1]*K[1][2]+K[1][2]*K[2][2]],
          [K[2][0]*K[0][0]+K[2][1]*K[1][0]+K[2][2]*K[2][0], K[2][0]*K[0][1]+K[2][1]*K[1][1]+K[2][2]*K[2][1], K[2][0]*K[0][2]+K[2][1]*K[1][2]+K[2][2]*K[2][2]]]
    R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for r in range(3):
        for c in range(3):
            R[r][c] = (1 if r == c else 0) + sin_a * K[r][c] + (1 - cos_a) * K2[r][c]
    return R
```

### Parameters and Typical Values
- **Wavelength ($\lambda$)**: Typically 532 nm (green) or 633 nm (red) for visible holography [S2].
- **Propagation Distance ($d$)**: Depends on the scene depth and hologram setup [S2]. In the cited experiments, distances were sufficient to resolve the 3D cubic modules [S2].
- **Polygon Count**: Varies by scene complexity [S1]. The method is efficient when the polygon count is significantly lower than the point cloud count [S1].

### Edge Cases and Pitfalls
1. **Discrete Fourier Transformation Error**: The use of discrete integration (DFT) introduces deviation errors in the calculated hologram [S2].
2. **Discrete Data Error**: Discretization of the polygon surface and frequency domain causes calculation inaccuracies [S2].
3. **High Complexity Scenes**: If the scene has a very high number of polygons, the computational cost increases significantly [S1]. Advanced acceleration techniques (e.g., LUTs) are required [S1].
4. **Hidden-Surface Removal**: Determining which polygons are visible from the hologram plane can be computationally intensive, especially for complex scenes [S1].
5. **Evanescent Waves**: The term $\sqrt{1 - \lambda^2 u^2 - \lambda^2 v^2}$ becomes imaginary if spatial frequencies $u, v$ exceed $1/\lambda$ [G]. These evanescent waves decay exponentially and are typically truncated in far-field calculations [G].

## Operating characteristics
- **Time Complexity**: The complexity is proportional to $N \times P \times I$, where $N$ is the number of polygons, $P$ is the number of hologram pixels, and $I$ is the number of integration steps in the frequency domain [S1, S2]. This is generally faster than point-cloud synthesis ($M \times P$) where $M$ (points) > $N$ (polygons) [S1].
- **Memory Complexity**: Requires storing the complex amplitude for each polygon's contribution during integration [G]. Memory usage scales with the number of polygons and hologram resolution [G].
- **Measured Performance**: In the cited study, a 3D cubic module took approximately 91-93 ms to calculate, while a triangle module took 53.8 ms [S2]. The total time for one plane in a more complex setup was around 15.8 ms, with the majority of time spent on 3D scene generation and light wave propagation [S2].
- **Strengths**:
  - Lower computational cost than point-cloud methods for simple geometries [S1].
  - Accurate representation of continuous surfaces [S2].
- **Limitations**:
  - Computationally expensive for high-complexity scenes with many polygons [S1].
  - Hidden-surface removal is difficult and costly [S1].
  - Discretization errors affect accuracy [S2].
- **When to Use**: Suitable for scenes with well-defined, smooth surfaces and moderate complexity [S1, S2]. Not ideal for highly detailed, noisy, or point-heavy data without simplification [S1, S2].

## Background
The Polygon Plane Method was introduced in the context of optimizing 3D real-time computer-generated holograms [S2]. It is based on plane-wave spectrum theory and spherical-wave diffraction theory [S2]. It is part of the broader family of geometric-based CGH calculation methods, alongside ray-based and layer-based approaches [S1].

## Sources
[S1] Recent Advances in the Processing and Rendering Algorithms for Computer-Generated Holography, https://doi.org/10.3390/electronics8050556, fetched 2026-10-26
[S2] Computing optimzation methods for 3D real-time computer generated hologram, https://www.atlantis-press.com/proceedings/iccsee-13/4707, fetched 2026-10-28
