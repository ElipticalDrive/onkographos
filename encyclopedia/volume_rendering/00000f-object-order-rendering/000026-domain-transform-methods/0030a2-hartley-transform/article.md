# Hartley Transform
Also called: Real Fourier Transform

## Overview
The Hartley Transform is a real-valued integral transform for real functions, producing a real result, used as an alternative to the complex Fourier transform for real input data [S1, unofficial]. In volume rendering, it serves as the domain-transform basis for generating 2D projections from 3D scalar volumes, distinguished by its use of the real-valued $cas$ kernel and the Hartley Projection Slice Theorem, which allows direct extraction of projection slices without converting to or from complex spectra [S1, unofficial]. It builds on the three-stage pipeline of [Domain-transform methods](28-domain-transform-methods.md): Global Transformation, Slice Extraction, and Inverse Transformation.

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $f(x, y, z)$ (real-valued).
*   **Output:** A 1D projection array $p_\theta(\hat{u}_1)$ for a given viewing direction defined by angle $\theta$.

**Data Structures:**
*   **Volume:** 3D array of real numbers.
*   **Transformed Volume:** 3D array of real numbers (Hartley spectrum).
*   **Slice:** 1D array of real numbers extracted from the transformed volume.

**Numbered Steps:**
1.  **Global Transformation:** Compute the 3D Discrete Hartley Transform (DHT) of the input volume to obtain the real-valued spectrum $H(u, v, w)$ [S1, unofficial].
2.  **Slice Extraction:** Extract the central slice from the 3D Hartley spectrum corresponding to the plane perpendicular to the viewing direction. According to the Hartley Projection Slice Theorem, the 1-D DHT of the projection equals a slice through the DHT of the object [S1, unofficial].
3.  **Inverse Transformation:** Compute the 1-D Inverse Discrete Hartley Transform (IDHT) of the extracted slice to reconstruct the projection in the spatial domain [S1, unofficial].

**Formulas:**
The continuous Hartley transform of a real function $h(t)$ is defined as [S1, unofficial]:
$$H(f) = \int_{-\infty}^{\infty} h(t)(\cos ft + \sin ft)dt$$
The inverse transform is [S1, unofficial]:
$$h(t) = \int_{-\infty}^{\infty} H(f)(\cos ft + \sin ft)df$$
The kernel is abbreviated as $cas(x) = \sin(x) + \cos(x)$ [S1, unofficial].

The discrete Hartley transform for a sequence of $N$ real values is [S1, unofficial]:
$$H_n = \sum_{k=0}^{N-1} h_k \, cas\left(\frac{2\pi nk}{N}\right)$$
The inverse discrete Hartley transform is [S1, unofficial]:
$$h_k = \frac{1}{N} \sum_{n=0}^{N-1} H_n \, cas\left(\frac{2\pi nk}{N}\right)$$

The **Hartley Projection Slice Theorem** states that the 1-D Hartley transform of a projection $p_\theta(\hat{u}_1)$ at angle $\theta$ equals a slice through the 2-D Hartley transform $H$ of the object $x(u_1, u_2)$ [S1, unofficial]:
$$P_\theta(\hat{U}_1) = H(\hat{U}_1 \cos \theta, \hat{U}_1 \sin \theta)$$
where the projection is defined as [S1, unofficial]:
$$p_\theta(\hat{u}_1) = \int_{-\infty}^{\infty} x(\hat{u}_1 \cos \theta - \hat{u}_2 \sin \theta, \hat{u}_1 \sin \theta + \hat{u}_2 \cos \theta) d\hat{u}_2$$

**Conversion to/from Fourier:**
If the Fourier transform $S(f)$ is known, the Hartley transform is [S1, unofficial]:
$$H(f) = Re[S(f)] + Im[S(f)]$$
If the Hartley transform $H(f)$ is known, the Fourier transform is [S1, unofficial]:
$$S(f) = E(f) + iO(f)$$
where $E(f) = \frac{H(f) + H(-f)}{2}$ and $O(f) = \frac{H(f) - H(-f)}{2}$ [S1, unofficial].

**Parameters:**
*   **Angle $\theta$:** The viewing direction for the projection [S1, unofficial].
*   **Resolution:** Determined by the size of the input volume and the desired output image resolution.

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cas(x):
    """Kernel function: sin(x) + cos(x)"""
    return math.sin(x) + math.cos(x)

def dht_1d(data):
    """Computes the 1D Discrete Hartley Transform.
    H_n = sum_{k=0}^{N-1} h_k * cas(2*pi*n*k/N)
    """
    N = len(data)
    H = [0.0] * N
    for n in range(N):
        for k in range(N):
            H[n] += data[k] * cas(2 * math.pi * n * k / N)
    return H

def idht_1d(data):
    """Computes the 1D Inverse Discrete Hartley Transform.
    h_k = (1/N) * sum_{n=0}^{N-1} H_n * cas(2*pi*n*k/N)
    """
    N = len(data)
    h = [0.0] * N
    for k in range(N):
        for n in range(N):
            h[k] += data[n] * cas(2 * math.pi * n * k / N)
    return [val / N for val in h]

def dht_3d(volume):
    """Computes the 3D DHT by applying 1D DHT along each axis sequentially."""
    # Apply along axis 0
    vol = [[[dht_1d([volume[i][j][k] for i in range(len(volume))]) for k in range(len(volume[0][0]))] for j in range(len(volume[0]))] for _ in range(len(volume))]
    # Apply along axis 1
    vol = [[[dht_1d([vol[i][j][k] for j in range(len(vol[0]))]) for k in range(len(vol[0][0]))] for j in range(len(vol[0]))] for i in range(len(vol))]
    # Apply along axis 2
    vol = [[[dht_1d([vol[i][j][k] for k in range(len(vol[0][0]))]) for k in range(len(vol[0][0]))] for j in range(len(vol[0]))] for i in range(len(vol))]
    return vol

def extract_slice(spectrum_3d, theta):
    """Extracts the central slice from the 3D Hartley spectrum.
    Sources do not specify the resampling algorithm [S1, unofficial].
    Standard interpolation [G] is used to resample the 3D spectrum onto the 2D projection plane.
    """
    # Not given in the sources. Implementation depends on specific 3D projection geometry.
    # Generally involves rotating the coordinate system and interpolating.
    pass

def hartley_volume_render(volume_3d, angle_theta):
    """Renders a 2D projection of a 3D volume using the Hartley Transform method."""
    # Step 1: Global Transformation
    hartley_spectrum_3d = dht_3d(volume_3d)
    
    # Step 2: Slice Extraction
    projection_hartley_slice = extract_slice(hartley_spectrum_3d, angle_theta)
    
    # Step 3: Inverse Transformation
    projection_1d = idht_1d(projection_hartley_slice)
    
    return projection_1d
```

## Subtopics

### [Discrete Hartley Transform](6335-discrete-hartley-transform.md)
The Discrete Hartley Transform (DHT) is the discrete version of the Hartley transform, defined for a sequence of $N$ real values and producing $N$ real values. In volume rendering, it is used in the Fourier Volume Rendering (FVR) software implementation. It is chosen when real-valued arithmetic is preferred over complex numbers for the global transformation step.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Operates entirely in the real domain, avoiding complex number arithmetic [S1, unofficial].
*   **Limitations:** Does not allow interactive modification of any display parameter other than the viewing direction [S1, unofficial].

**When to use it:**
Use when real-valued transforms are preferred or when integrating with systems that avoid complex arithmetic [S1, unofficial].

**When not to use it:**
Use Fourier Projection-Slice Volume Rendering if complex frequency domain methods are already established or if specific Fourier properties are required.

## Background
The Hartley transform was presented by R.V.L. Hartley in 1942 [S1, unofficial]. It is a real-valued integral transform for a real function, producing a real result, used as an alternative to the complex Fourier transform for real input data [S1, unofficial]. It is used in Computer Aided Tomographic (CAT) scanners and tomographic reconstruction techniques [S1, unofficial].

## Sources
[S1] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
