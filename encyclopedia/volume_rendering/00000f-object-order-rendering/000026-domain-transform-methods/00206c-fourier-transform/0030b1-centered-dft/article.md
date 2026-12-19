# Centered DFT
Also called: Discrete Fourier Transform (DFT) with zero-padding and frequency shifting, FFT preprocessing

## Overview
Centered DFT shifts the zero-frequency component of a Discrete Fourier Transform to the center of the frequency domain array [S1, unofficial]. It solves the problem of the standard DFT output having the zero frequency at the top-left corner, which creates a visual and analytical discontinuity at the boundaries [S1, unofficial]. This method builds on [Fourier Transform](2288-fourier-transform.md) by applying spatial modulation to align the spectrum with standard Cartesian conventions where low frequencies are central [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: A spatial domain signal $h$ (1D, 2D, or 3D) [S1, unofficial].
- Output: The DFT of the modulated signal, where the zero-frequency component is at the geometric center [S1, unofficial].

**Data structures:**
- The input signal is stored in a contiguous array or multi-dimensional array [G].
- For 1D: array of size $N$ [G].
- For 2D: array of size $M \times N$ [G].
- For 3D: array of size $L \times M \times N$ [G].

**Steps:**
1. **Modulation:** Multiply each element of the spatial signal by a checkerboard pattern of signs to implement the frequency shift property [S1, unofficial].
   - For 1D signal $h_k$ of length $N$: $h'_k = h_k \cdot (-1)^k$ [S1, unofficial].
   - For 2D signal $h_{x,y}$ of size $M \times N$: $h'_{x,y} = h_{x,y} \cdot (-1)^{x+y}$ [S1, unofficial].
   - For 3D signal $h_{x,y,z}$ of size $L \times M \times N$: $h'_{x,y,z} = h_{x,y,z} \cdot (-1)^{x+y+z}$ [G].
2. **Transform:** Compute the standard DFT (or FFT) of the modulated signal $h'$ [S1, unofficial].
3. **Result:** The resulting frequency spectrum $H$ has the zero-frequency component at the center indices ($N/2, M/2$ for 2D, etc.) [S1, unofficial].

**Formulas:**
The standard DFT is defined as:
$$ H_u = \sum_{k=0}^{N-1} h_k e^{-2\pi i k u / N} $$
Multiplying by $(-1)^k$ shifts the frequency origin by $N/2$, moving the zero-frequency component to the center of the spectrum [S1, unofficial].

**Parameters:**
- $N, M, L$: Dimensions of the signal. Must be integers [G].
- $k, x, y, z$: Indices of the signal elements [G].

**Edge cases and pitfalls:**
- **Periodicity:** The DFT assumes the signal is periodic, meaning $H_{u,v} = H_{u+N,v} = H_{u,v+N} = H_{u+N,v+N}$ [S1, unofficial].
- **Hermitian symmetry:** For real-valued input signals, the DFT output is Hermitian, meaning the real part is even and the imaginary part is odd, resulting in a factor-of-two redundancy [S1, unofficial].
- **Implementation note:** The sources do not provide a specific DFT algorithm implementation, only the modulation step [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def centered_dft(signal):
    """
    Computes the centered DFT of a 1D or 2D spatial signal.
    signal: list or list of lists of real/complex numbers
    returns: complex array of the same shape
    """
    import cmath
    if isinstance(signal[0], list):
        M, N = len(signal), len(signal[0])
        modulated = [[signal[x][y] * ((-1) ** (x + y)) for y in range(N)] for x in range(M)]
        H = [[0+0j for _ in range(N)] for _ in range(M)]
        for u in range(M):
            for v in range(N):
                val = 0+0j
                for k in range(M):
                    for l in range(N):
                        val += modulated[k][l] * cmath.exp(-2j * cmath.pi * (u*k/M + v*l/N))
                H[u][v] = val
        return H
    else:
        N = len(signal)
        modulated = [signal[k] * ((-1) ** k) for k in range(N)]
        H = [0+0j for _ in range(N)]
        for u in range(N):
            val = 0+0j
            for k in range(N):
                val += modulated[k] * cmath.exp(-2j * cmath.pi * u * k / N)
            H[u] = val
        return H
```

## Subtopics

### [2D FFT Shift](20584-2d-fft-shift.md)
The 2D FFT Shift rearranges the quadrants of a 2D frequency-domain array to center the zero-frequency component, swapping the first and fourth quadrants (Q1↔Q4) and the second and third quadrants (Q2↔Q3). It solves the problem of the standard Discrete Fourier Transform (DFT) output having the zero frequency at the top-left corner, which creates a visual and analytical discontinuity at the boundaries. This method builds on [Centered DFT](6328-centered-dft.md) by providing the specific permutation logic required to achieve that centered layout in 2D.

### [3D FFT Shift](20810-3d-fft-shift.md)
The 3D FFT Shift method repositions the zero-frequency component of a 3D Fourier volume or spatial spectrum to the geometric center of the data array by swapping spatial octants. This operation aligns the spectrum with standard Cartesian conventions where low frequencies are central and high frequencies are at the periphery. It is implemented as a permutation of existing data elements, requiring no arithmetic operations, and serves as a post-processing step for 3D Fast Fourier Transforms (FFTs).

## Operating characteristics
- **Time complexity:** Not given in the sources. [G]
- **Memory complexity:** Not given in the sources. [G]
- **Strengths:** Provides a visually intuitive frequency spectrum where low frequencies are centered [S1, unofficial].
- **Limitations:** Requires an additional multiplication step per element [G].
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The Centered DFT is derived from the frequency shift property of the Fourier Transform [S1, unofficial].

## Sources
[S1] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
