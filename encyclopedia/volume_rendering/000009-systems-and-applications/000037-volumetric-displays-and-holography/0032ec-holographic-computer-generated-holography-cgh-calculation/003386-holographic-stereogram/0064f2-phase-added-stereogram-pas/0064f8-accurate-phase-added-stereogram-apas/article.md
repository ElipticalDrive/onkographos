# Accurate Phase-Added Stereogram (APAS)
## Overview
APAS is a holographic stereogram calculation method that improves upon the Phase-Added Stereogram (PAS) by computing local Fourier transforms on a light field with higher angular resolution and cropping the result to the target output hogel size [S1]. It addresses the trade-off between spatial and angular resolution inherent in basic stereograms by allowing finer angular sampling during the transform stage while maintaining a compact output tile [S1]. Unlike its variant OLAS, APAS requires a distance-dependent optimal input hogel size to avoid blurriness or haloing artifacts [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A light field representation of the scene, defined by spatial coordinates and angular views, along with depth information [S1].
*   **Output:** A hologram composed of tiled hogels, where each hogel contains the phase information for a specific spatial region [S1].

**Data Structures:**
*   **Input Hogel:** A 2D array representing the angular resolution of the light field for a specific spatial patch, sized $N_{in} \times N_{in}$ where $N_{in} > N_{out}$ [S1].
*   **Output Hogel Size ($N_{out}$):** The spatial resolution of the hologram tiles [S1].
*   **Input Hogel Size ($N_{in}$):** Must be larger than $N_{out}$, typically $3 \times$ larger [S1].
*   **Hologram:** A 2D array of complex values formed by tiling the output hogels [S1].

**Steps:**
1.  **Determine Input Hogel Size:** Select an input hogel size $N_{in}$ larger than the target output size $N_{out}$ (e.g., $3 \times$ larger) [S1]. The optimal $N_{in}$ is distance-dependent; too small causes blurriness, too large causes haloing [S1].
2.  **Compute Fourier Transform:** For each spatial location in the light field, extract the corresponding input hogel (angular data) and compute its 2D Fourier transform [S1].
    $$ H_{in}(u, v) = \sum_{x=0}^{N_{in}-1} \sum_{y=0}^{N_{in}-1} L(x, y) e^{-i 2\pi (ux + vy) / N_{in}} $$
    Where $L$ is the angular light field data for the spatial patch, and the transform is computed over the $N_{in} \times N_{in}$ angular dimensions [S1].
3.  **Crop:** Crop the transformed hogel $H_{in}$ from size $N_{in} \times N_{in}$ down to the target size $N_{out} \times N_{out}$ [S1]. This is done by taking the central $N_{out} \times N_{out}$ region of the transformed data [S1].
4.  **Tile:** Place the cropped output hogel into the corresponding spatial position in the final hologram array [S1].
5.  **Repeat:** Iterate over all spatial positions to fill the hologram [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import cmath
import math

def dft2(data):
    N = len(data)
    result = [[0+0j for _ in range(N)] for _ in range(N)]
    for u in range(N):
        for v in range(N):
            s = 0+0j
            for x in range(N):
                for y in range(N):
                    exponent = -2j * math.pi * (u * x + v * y) / N
                    s += data[x][y] * cmath.exp(exponent)
            result[u][v] = s
    return result

def calculate_apas(light_field, depth_map, output_hogel_size):
    # [G] The exact formula for optimal N_in is distance-dependent and not explicitly provided in the sources.
    # A common heuristic scales with depth, but here we assume a fixed multiplier or pre-computed lookup.
    input_hogel_size = max(output_hogel_size, int(output_hogel_size * 3))
    
    hologram_width = len(light_field)
    hologram_height = len(light_field[0])
    hologram = [[0+0j for _ in range(hologram_height * output_hogel_size)] for _ in range(hologram_width * output_hogel_size)]
    
    for x in range(hologram_width):
        for y in range(hologram_height):
            # Extract angular data for this spatial location
            angular_data = light_field[x][y]
            
            # [G] Assuming angular data is already sampled at sufficient resolution.
            # If not, interpolation or zero-padding to N_in x N_in is required.
            input_hogel = angular_data
            
            # Compute Fourier Transform
            transformed_hogel = dft2(input_hogel)
            
            # Crop to output hogel size
            start_x = (input_hogel_size - output_hogel_size) // 2
            start_y = (input_hogel_size - output_hogel_size) // 2
            cropped_hogel = [row[start_y:start_y+output_hogel_size] for row in transformed_hogel[start_x:start_x+output_hogel_size]]
            
            # Place into hologram
            hogram_x_start = x * output_hogel_size
            hogram_y_start = y * output_hogel_size
            for i in range(output_hogel_size):
                for j in range(output_hogel_size):
                    hologram[hogram_x_start + i][hogram_y_start + j] = cropped_hogel[i][j]
    
    # Extract phase for phase-only display
    hologram_phase = [[cmath.phase(val) for val in row] for row in hologram]
    return hologram_phase
```

**Parameters:**
*   **Output Hogel Size ($N_{out}$):** The spatial resolution of the hologram tiles. Smaller sizes increase spatial resolution but may reduce angular quality if not handled by APAS [S1].
*   **Input Hogel Size ($N_{in}$):** Must be larger than $N_{out}$. The optimal size depends on the depth of the point being rendered [S1]. Too small leads to blurriness; too large leads to haloing [S1].

**Edge Cases and Pitfalls:**
*   **Blurry Reconstruction:** Occurs if the input hogel size is too small for the given depth [S1].
*   **Haloing/Edge Artifacts:** Occurs if the input hogel size is too large for the given depth [S1].
*   **Point Cloud Input:** Some variants of APAS require knowledge of a point's location prior to quantization on a pixel grid (e.g., point clouds) [S1]. However, the base APAS relies exclusively on light field and depth information [S1].
## Subtopics

### Accurate Compensated Phase-Added Stereogram (ACPAS)
ACPAS is a fast, approximation-based algorithm used to compute phase-only holograms for real-time display on Spatial Light Modulators (SLMs) [S2]. It is implemented on Graphics Processing Units (GPUs) to render holograms at video rates [S2]. It was used in a real-time color holographic display system at Bilkent University to generate holograms for LED-based reconstructions observable by the naked eye [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** APAS provides slightly better quality than HS and PAS [S1]. It maintains the spatial resolution of a smaller PAS while benefiting from finer angular resolution from the larger input hogel size [S1].
*   **Strengths:** Improves upon PAS by using higher angular resolution during the transform stage, leading to brighter focused spots and better interference [S1].
*   **Limitations:** Requires careful selection of the input hogel size, which is distance-dependent. Incorrect sizing leads to blurriness or haloing [S1]. Unlike OLAS, it is not invariant to hogel size [S1].
*   **When to use:** When higher quality than basic PAS is needed and the scene can be represented as a light field with depth [S1].
*   **When not to use:** When real-time performance is critical and the hardware does not support the required Fourier transforms efficiently, or when OLAS is preferred for its invariance to hogel size [S1].
## Background
APAS was introduced by Kang et al. in 2008 [S1]. It is an improvement over the Phase-Added Stereogram (PAS) method [S1]. The method is part of the family of holographic stereogram algorithms used in computer-generated holography (CGH) for volumetric displays and holographic near-eye displays [S1].
## Sources
[S1] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
[S2] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26
