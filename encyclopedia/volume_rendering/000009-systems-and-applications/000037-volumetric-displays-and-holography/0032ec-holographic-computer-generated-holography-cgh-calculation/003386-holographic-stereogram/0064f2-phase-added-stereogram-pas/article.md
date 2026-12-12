# Phase-Added Stereogram (PAS)

Also called: Accurate PAS (APAS), Compensated PAS (CPAS), Fast PAS (FPAS)

## Overview
Phase-Added Stereogram (PAS) is a holographic stereogram calculation method that addresses the phase discontinuity between independent hogels found in standard Holographic Stereograms (HS) [S1]. By incorporating a depth field to compute missing phase information, PAS ensures that individual hogels interfere constructively, significantly improving hologram quality, brightness, and depth of field compared to its sibling [Holographic Stereogram](7067-holographic-stereogram.md) [S1]. Unlike [Overlap-Add Stereogram (OLAS)](19192-overlap-add-stereogram-olas.md), which avoids the spatial-angular resolution trade-off by overlapping hogels, PAS imposes a hard trade-off where hogel size determines either angular resolution or spatial resolution [S1].

## How it works
**Inputs and Outputs:**
1. Light field $L$: A 2D array representing the amplitude of the light field [S1].
2. Depth field $D$: A 2D array containing depth information for each ray in the light field, which is not present in standard light fields [S1].
3. Wavelength $\lambda$: The reconstruction wavelength [S1].
4. Hogel size parameters: Input hogel size (for angular resolution) and output hogel size (for spatial resolution), particularly for variants like APAS [S1].
*Output:* A hologram composed of phase-aligned hogels calculated in a hogel-by-hogel manner [S1].

**Data Structures:**
The method operates on complex-valued Short-Time Fourier Transforms (STFT) [S1]. The light field $L$ is treated as the spectrogram (amplitude only) [S1]. The depth field $D$ is used to reconstruct the phase component [S1].

**Steps:**
1. **Phase Reconstruction:** For each pixel in the light field, compute the complex STFT value by multiplying the amplitude $L$ by the phase factor derived from the depth field $D$ and wavelength $\lambda$, as defined in the formula below [S1].
2. **Hogel Calculation:** Process the complex STFT data in a hogel-by-hogel manner by computing the local Fourier transform for each hogel region [S1].

**Formulas:**
The core operation is the reconstruction of the complex STFT from the amplitude-only light field using the depth field [S1]. The formula for the STFT is [S1]:
$$
\text{STFT} = L \cdot \exp\left(i \sqrt{\frac{2\pi}{\lambda}} \cdot D\right)
$$
Where:
* $L$ is the light field (amplitude) [S1].
* $D$ is the depth field [S1].
* $\lambda$ is the wavelength [S1].
* $i$ is the imaginary unit.

**Parameters:**
* **Hogel Size:** A critical parameter imposing a trade-off. Larger hogels increase angular resolution (and depth of field), while smaller hogels increase spatial resolution [S1].
* **Input vs. Output Hogel Size (APAS variant):** APAS computes a larger "input" hogel for increased angular resolution, then crops it to a smaller "output" hogel size for tiling to achieve better spatial resolution [S1].

**Edge Cases and Pitfalls:**
* **Depth Field Requirement:** PAS requires a depth field $D$. Standard light fields do not contain phase or depth information, so this data must be explicitly provided or estimated [S1].
* **Aliasing:** As hogel sizes increase beyond an optimum, the focused point develops aliasing artifacts [S1].
* **Resolution Trade-off:** PAS variants (including APAS) require a choice of hogel size that imposes a hard trade-off between angular and spatial resolution. Unlike OLAS, APAS loses valuable information during the cropping step from input to output hogel size [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import cmath

def calculate_pas(light_field, depth_field, wavelength):
    """
    Calculates a Phase-Added Stereogram.
    
    Args:
        light_field (2D array): Amplitude of the light field.
        depth_field (2D array): Depth information for each ray.
        wavelength (float): Reconstruction wavelength.
        
    Returns:
        2D array: The complex STFT data ready for hogel-by-hogel processing.
    """
    # Step 1: Compute the phase factor for each pixel
    # Formula: exp(i * sqrt(2*pi/lambda) * D)
    k = math.sqrt(2 * math.pi / wavelength)
    
    height = len(light_field)
    width = len(light_field[0])
    complex_stft = [[0.0 + 0.0j for _ in range(width)] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            amplitude = light_field[y][x]
            depth = depth_field[y][x]
            # Construct purely imaginary exponent: i * k * D
            exponent = cmath.rect(1.0, k * depth)
            phase_term = cmath.exp(exponent)
            complex_stft[y][x] = amplitude * phase_term
            
    return complex_stft

def calculate_pas_hogels(complex_stft, hogel_size):
    """
    Calculates hogels from the complex STFT.
    Note: The specific Fourier transform implementation details for the hogel
    are not fully specified in the source beyond 'hogel-by-hogel manner' [G].
    """
    height = len(complex_stft)
    width = len(complex_stft[0])
    
    num_hogels_y = height // hogel_size
    num_hogels_x = width // hogel_size
    
    hogels = []
    
    for y in range(num_hogels_y):
        row_hogels = []
        for x in range(num_hogels_x):
            y_start = y * hogel_size
            y_end = y_start + hogel_size
            x_start = x * hogel_size
            x_end = x_start + hogel_size
            
            hogel_data = [row[x_start:x_end] for row in complex_stft[y_start:y_end]]
            
            # Compute local Fourier transform for this hogel
            # The source states: "calculate a phase-added stereogram from the STFT 
            # in a hogel-by-hogel manner"
            # Implementation detail: Typically involves a standard 2D DFT [G]
            hogel_fft = compute_2d_dft(hogel_data)
            
            row_hogels.append(hogel_fft)
        hogels.append(row_hogels)
        
    return hogels

def compute_2d_dft(data):
    """Standard 2D Discrete Fourier Transform [G]."""
    rows = len(data)
    cols = len(data[0])
    result = [[0.0 + 0.0j for _ in range(cols)] for _ in range(rows)]
    for u in range(rows):
        for v in range(cols):
            s = 0.0 + 0.0j
            for x in range(rows):
                for y in range(cols):
                    angle = -2.0 * math.pi * (u * x / rows + v * y / cols)
                    s += data[x][y] * cmath.exp(complex(0, angle))
            result[u][v] = s
    return result
```

## Subtopics

### [Accurate Phase-Added Stereogram (APAS)](19256-accurate-phase-added-stereogram-apas.md)
APAS is a holographic stereogram calculation method that improves upon the Phase-Added Stereogram (PAS) by computing local Fourier transforms on a light field with higher angular resolution and cropping the result to the target output hogel size. It addresses the trade-off between spatial and angular resolution inherent in basic stereograms by allowing finer angular sampling during the transform stage while maintaining a compact output tile. Unlike its variant OLAS, APAS requires a distance-dependent optimal input hogel size to avoid blurriness or haloing artifacts.

## Operating characteristics
* **Complexity:** The algorithmic complexity is roughly $O(m^2 n^2 \log n)$, similar to other local Fourier transform-based methods [S1].
* **Performance:** PAS allows individual hogels to interfere constructively, resulting in a significantly brighter focused spot compared to standard HS where hogels are out of phase [S1].
* **Strengths:** Improves hologram quality, brightness, and depth of field over standard HS by keeping hogels in phase [S1].
* **Limitations:** Imposes a hard trade-off between spatial and angular resolution based on hogel size choice [S1]. Increasing hogel size beyond an optimum leads to aliasing artifacts [S1]. The APAS variant loses information during the cropping process [S1].
* **When to use:** When phase alignment across hogels is critical for brightness and depth of field, and a depth field is available [G].
* **When not to use:** When avoiding the spatial-angular resolution trade-off is required (use OLAS instead) or when depth information is unavailable [G].

## Background
Holographic stereograms (HS) approximate the phase profile of a hologram with a discrete set of hogels [S1]. This approach suffers from poor focusing capabilities because the hogels are treated as independent and are thus out of phase with one another, leading to low resolution and limited depth of field compared to Fresnel holograms [S1]. To remedy this, Phase-Added Stereograms (PAS) were introduced by Yamaguchi et al. in 1993 [S1]. Additional improvements of PAS algorithms, such as the accurate PAS (APAS), compensated PAS (CPAS), and the fast PAS (FPAS), have been proposed over the last few years, focusing on improving computational complexity or quality of the wavefront approximation within the hogels [S1].

## Sources
[S1] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
