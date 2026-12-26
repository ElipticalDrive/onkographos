# POCS Resampling Filter Design
Also called: POCS filter, Projection on Convex Sets

## Overview
POCS Resampling Filter Design is a method for constructing an optimal resampling filter for frequency domain volume rendering (FVR) that approximates the ideal sinc filter while respecting computational constraints [S1, unofficial]. It solves the problem of designing a filter that is simultaneously limited in spatial extent (to prevent aliasing from periodic dataset copies) and limited in frequency extent (to reduce computation time), which is theoretically impossible due to the Uncertainty Theorem [S1, unofficial]. It sets itself apart from simple windowed sinc filters by iteratively enforcing hard spatial and frequency domain constraints, and from tri-linear interpolation by providing significantly higher quality with comparable support size [S1, unofficial].

## How it works
The method computes a discrete 3D resampling filter through an iterative projection process that alternates between spatial and frequency domain constraints [S1, unofficial].

**Inputs:**
- Desired spatial support size (e.g., $3 \times 3 \times 3$ or $5 \times 5 \times 5$ samples) [S1, unofficial].
- Desired frequency support size [S1, unofficial].
- Initial window function (Hamming) [S1, unofficial].

**Outputs:**
- A discrete 3D filter kernel [S1, unofficial].

**Data Structures:**
- Not given in the sources.

**Numbered Steps:**
1. Start with a Hamming windowed sinc function in the frequency domain [S1, unofficial].
2. Transform the frequency domain function to the spatial domain, yielding a function of infinite extent [S1, unofficial].
3. Apply the spatial domain constraint by chopping off the tails outside the first periodic copy, resulting in a space-limited filter [S1, unofficial].
4. Transform the truncated spatial filter back to the frequency domain [S1, unofficial].
5. Apply the frequency domain constraint by chopping off the tails again [S1, unofficial].
6. Repeat the iteration until satisfied with the resultant filter [S1, unofficial].

**Formulas:**
- The sources do not provide explicit mathematical formulas for the constraints or the initial representation [S1, unofficial].

**Parameters:**
- Filter extent: Malzbender designed filters of extent $3 \times 3 \times 3$ and $5 \times 5 \times 5$ frequency samples [S1, unofficial].
- Window: Hamming window is used for initialization [S1, unofficial].

**Edge Cases and Pitfalls:**
- Tri-linear interpolation introduces noticeable artifacts because it is not a perfect filter; parts of the skull are aliased back into the image (e.g., back of skull into front of nose) [S1, unofficial].
- The $3 \times 3 \times 3$ POCS filter has the same extent as tri-linear interpolation but performs much better [S1, unofficial].
- The $5 \times 5 \times 5$ POCS filter performs even better but takes more time to evaluate and is more complex to implement in hardware [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pocs_filter_design(spatial_extent, freq_extent, max_iter=100, tol=1e-6):
    # 1. Initialize frequency domain filter with Hamming-windowed sinc
    H = hamming_windowed_sinc(freq_extent)
    
    for k in range(max_iter):
        # 2. Transform to spatial domain (yields infinite extent)
        h = dft_inverse(H)
        
        # 3. Spatial constraint: chop tails outside the first periodic copy
        h_trunc = zero_outside_spatial_box(h, spatial_extent)
        
        # 4. Transform back to frequency domain
        H_prime = dft_forward(h_trunc)
        
        # 5. Frequency constraint: chop tails outside desired frequency support
        H_new = zero_outside_freq_box(H_prime, freq_extent)
        
        # 6. Check convergence
        if relative_norm_diff(H, H_new) < tol:
            break
        H = H_new
        
    # Final spatial filter
    return dft_inverse(H)

def hamming_windowed_sinc(N):
    # Standard 3D initialization: sinc multiplied by Hamming window in frequency domain [G]
    # Returns a 3D array of size N x N x N
    return None # Standard signal processing routine [G]

def dft_forward(signal):
    # Standard 3D discrete Fourier transform [G]
    return None # Standard mathematical operation [G]

def dft_inverse(signal):
    # Standard 3D inverse discrete Fourier transform [G]
    return None # Standard mathematical operation [G]

def zero_outside_spatial_box(signal, extent):
    # Keeps central extent x extent x extent region, zeros others
    return None # Standard array slicing routine [G]

def zero_outside_freq_box(signal, extent):
    # Keeps central extent x extent x extent region, zeros others
    return None # Standard array slicing routine [G]

def relative_norm_diff(H_old, H_new):
    # Computes L2 norm difference relative to H_old
    return None # Standard numerical routine [G]
```

## Subtopics

### Spatial Premultiplication
A compensation technique for the attenuation of outer regions in the dataset caused by practical interpolation filters, which are approximations of a box function and do not have constant amplitude in the passband [S1, unofficial]. It sets itself apart from standard resampling by applying a pre-transform correction rather than post-filtering, and should be chosen when passband uniformity is critical for quantitative volume rendering [S1, unofficial]. A pitfall is that premultiplication increases stop band energy because all periodic copies of the spatial dataset are premultiplied with the inverse filter function [S1, unofficial]. See [Frequency Domain Volume Rendering with Sinc Resampling](826-frequency-domain-volume-rendering-with-sinc-resampling.md).

## Operating characteristics
- **Time Complexity:** Depends on the filter extent and the number of iterations [S1, unofficial]. A $3 \times 3 \times 3$ filter is comparable in extent to tri-linear interpolation but requires more complex evaluation [S1, unofficial]. A $5 \times 5 \times 5$ filter takes more time to evaluate [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The $3 \times 3 \times 3$ POCS filter performs much better than tri-linear interpolation [S1, unofficial]. The $5 \times 5 \times 5$ POCS filter performs even better [S1, unofficial].
- **Strengths:** High quality, reduces aliasing artifacts significantly compared to simple interpolation methods [S1, unofficial].
- **Limitations:** More complex to implement in hardware than tri-linear interpolation [S1, unofficial].
- **When to use:** When high-quality volume rendering is required and computational resources allow for larger filter support [S1, unofficial].
- **When not to use:** When hardware implementation simplicity is critical and tri-linear interpolation is sufficient [S1, unofficial].

## Background
The method was designed by Malzbender and described in the context of Fourier Volume Rendering (FVR) [S1, unofficial]. It addresses the limitations of the Uncertainty Theorem in signal processing, which states that a function cannot be simultaneously limited in both space and frequency domains [S1, unofficial]. The technique is part of the broader effort to improve the accuracy of frequency domain resampling in volume rendering, moving beyond simple windowed sinc functions to optimized filters that balance spatial and frequency constraints [S1, unofficial].

## Sources
[S1] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
