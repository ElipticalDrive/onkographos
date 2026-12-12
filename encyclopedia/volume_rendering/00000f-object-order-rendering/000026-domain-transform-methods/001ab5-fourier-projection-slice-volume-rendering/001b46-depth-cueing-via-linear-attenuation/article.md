# Depth Cueing via Linear Attenuation

Also called: Approximate exponential attenuation, Linear attenuation shading model, X-rays with depth cueing

## Overview
Depth Cueing via Linear Attenuation is a shading model that approximates exponential attenuation with locally varying coefficients by linear attenuation with a constant coefficient, allowing the integrand to be expressed as a Fourier projection [S1, unofficial][S2, unofficial]. It solves the problem of efficient per-voxel shading by replacing the physically accurate but computationally expensive exponential term with a linear term that depends on the viewing direction, enabling the use of the Fourier Projection-Slice Theorem for O(N^2 log N) rendering [S1, unofficial][S2, unofficial]. Unlike standard exponential attenuation which requires per-ray integration, this model allows the viewing direction to be factored out of the integral, making it suitable for frequency-domain volume rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume density function $\rho(x,y,z)$, volume color function $C(x,y,z)$, constant opacity/absorption coefficient $\tau$, viewing direction vector $\mathbf{V}$, ray segment bounds $a$ and $b$, and ray geometry (origin and direction) [S1, unofficial][S3, unofficial].
- Output: Approximate linear attenuation energy $I_P$ arriving at point $P(b)$ from $P(a)$ [S2, unofficial].

**Data Structures:**
- $\rho$: Scalar field representing density at each voxel [S1, unofficial].
- $C$: Vector field (RGB) representing color/emission at each voxel [S3, unofficial].
- $\mathbf{D}$: A vector field defined as a linear function of position, $\mathbf{D}(\mathbf{P}) = m \mathbf{P} + \mathbf{b}$, where $m$ and $\mathbf{b}$ are constants [S1, unofficial].

**Formulas:**
The exact exponential attenuation energy $I_F$ arriving at $P(b)$ from $P(a)$ is defined as [S2, unofficial]:
$$I_F = \int_a^b \rho(\mathbf{P}(t)) C(\mathbf{P}(t)) \exp\left[-\int_a^t \tau \rho(\mathbf{P}(u)) du\right] dt$$
where $\mathbf{P}(t)$ is the viewing ray parameterized by length $t$, and $\tau$ is the constant opacity [S1, unofficial][S2, unofficial].

The approximate linear attenuation energy $I_P$ replaces the exponential term with a linear term [S1, unofficial][S2, unofficial]:
$$I_P = \int_a^b \rho(\mathbf{P}(t)) C(\mathbf{P}(t)) \left[\frac{\tau}{2} + \frac{\tau}{2} (\mathbf{D}(\mathbf{P}(t)) \cdot \mathbf{V})\right] dt$$
where:
- $\mathbf{D}(\mathbf{P}(t))$ is a linear function of position along the ray, $\mathbf{D} = m \mathbf{P} + \mathbf{b}$, with constants $m$ and $\mathbf{b}$ [S1, unofficial].
- $\mathbf{V}$ is the normalized viewing direction vector [S1, unofficial][S2, unofficial].
- $\mathbf{V}$ points away from the eye [S1, unofficial].

**Parameters:**
- $\tau$: Constant opacity/absorption coefficient [S1, unofficial][S3, unofficial].
- $m, \mathbf{b}$: Constants defining the linear depth function $\mathbf{D}$ [S1, unofficial].
- $\mathbf{V}$: Normalized viewing direction [S1, unofficial].

**Steps:**
1. Define the volume density $\rho(x,y,z)$ and color $C(x,y,z)$ [S1, unofficial][S3, unofficial].
2. Define the viewing ray $\mathbf{P}(t)$ parameterized by length $t$, with start point $P(a)$ and end point $P(b)$ [S1, unofficial].
3. Define the normalized viewing direction vector $\mathbf{V}$ pointing away from the eye [S1, unofficial].
4. Define the linear depth function $\mathbf{D}(\mathbf{P}) = m \mathbf{P} + \mathbf{b}$ using constants $m$ and $\mathbf{b}$ [S1, unofficial].
5. Compute the integrand for the Fourier projection as the product of density $\rho$, color $C$, and the linear attenuation term $[\tau/2 + \tau/2 (\mathbf{D} \cdot \mathbf{V})]$ [S1, unofficial].
6. Evaluate the integral $I_P$ over the ray segment $[a, b]$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_attenuation_energy(rho, color, tau, m, b_vec, v_vec, origin, ray_dir, a, b, num_samples):
    """
    Computes the approximate linear attenuation energy I_P.
    
    Args:
        rho: Function returning density at position P.
        color: Function returning color at position P.
        tau: Constant opacity/absorption coefficient.
        m: Scalar constant for linear depth function.
        b_vec: Vector constant for linear depth function.
        v_vec: Normalized viewing direction vector (points away from eye).
        origin: Ray origin point.
        ray_dir: Ray direction vector.
        a: Start parameter of ray segment.
        b: End parameter of ray segment.
        num_samples: Number of integration steps.
        
    Returns:
        Approximate energy I_P.
    """
    dt = (b - a) / num_samples
    total_energy = 0.0
    
    for i in range(num_samples):
        t = a + (i + 0.5) * dt
        P_t = origin + t * ray_dir
        
        rho_val = rho(P_t)
        color_val = color(P_t)
        
        D_vec = m * P_t + b_vec
        attenuation_term = tau / 2.0 + (tau / 2.0) * dot(D_vec, v_vec)
        
        total_energy += rho_val * color_val * attenuation_term * dt
        
    return total_energy
```

**Edge Cases and Pitfalls:**
- The approximation assumes that the exponential attenuation can be locally linearized, which may introduce errors in regions of high density variation or large depth ranges [S1, unofficial].
- The vector $\mathbf{V}$ must point away from the eye, contrary to some textbook conventions [S1, unofficial].

## Subtopics

### [Linear Depth Cueing via Fourier Projection-Slice Theorem](1129-linear-depth-cueing-via-fourier-projection-slice-theorem.md)
Provides the specific Fourier-domain algorithm to evaluate the linear attenuation integral efficiently using four 3D spectra, unlike the shading model definition in this article.

## Operating characteristics
- **Time Complexity:** The method enables rendering via Fourier projections, which has a complexity of O(N^2 log N) per view, avoiding the O(N^3) cost of digital compositing [Parent].
- **Memory Complexity:** Requires storage for the 3D volume density and color fields, and potentially intermediate Fourier spectra [Parent].
- **Strengths:** Efficient rendering of X-ray-like images with depth cues; allows viewing direction to be factored out of the integral [S1, unofficial].
- **Limitations:** Approximates exponential attenuation, which may reduce physical accuracy; requires careful selection of linearization constants [S1, unofficial].
- **When to use:** When efficient rendering of depth-cued X-ray-like projections is needed and approximate attenuation is acceptable [S1, unofficial].

## Background
Originated in the work on Volume Rendering using the Fourier Projection-Slice Theorem, this shading model was developed to enable efficient rendering of volume data with depth cues by leveraging the Fourier Projection-Slice Theorem [S1, unofficial][S2, unofficial]. It replaces the computationally expensive exponential attenuation term with a linear approximation that can be evaluated efficiently in the frequency domain [S1, unofficial].

## Sources
[S1] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
[S3] Fourier Projection-Slice Theorem in Volume Rendering, https://www.scribd.com/document/796298963/Marc-Levoy-Volume-rendering-using-the-Fourier-projection-slice-theorem, fetched 2026-10-27 (unofficial)
