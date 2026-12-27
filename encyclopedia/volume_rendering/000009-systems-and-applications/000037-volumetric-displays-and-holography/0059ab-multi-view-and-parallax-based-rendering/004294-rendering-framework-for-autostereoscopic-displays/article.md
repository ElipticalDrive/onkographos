# Rendering Framework for Autostereoscopic Displays


## Overview
This framework preprocesses a computer-generated hologram (CGH) to generate a set of reconstruction images corresponding to views from a camera rotating around the scene, enabling the display of holograms on autostereoscopic light field displays [S1]. It solves the problem of rendering volumetric holographic data on displays that lack continuous depth but offer discrete multi-view parallax [S1]. It differs from standard multi-view rendering by operating directly on the holographic aperture data to suppress diffraction artifacts, rather than rendering geometric primitives [S1]. The method builds on [Multi-View and Parallax-Based Rendering](16463-multi-view-and-parallax-based-rendering.md).

## How it works
The framework consists of four sequential pre-processing steps applied to the hologram to acquire a set of reconstruction images [S1]. The resolution of these images equals the 2D resolution of the screen [S1].

**Inputs and Outputs:**
*   **Input:** A computer-generated hologram (CGH) of resolution $M \times N$ [S1].
*   **Output:** A set of reconstruction images (views) corresponding to the display's angular coverage [S1].

**Data Structures:**
*   **Hologram:** A 2D array of resolution $M \times N$ [S1].
*   **Views:** A sequence of 2D images, each with resolution matching the screen's 2D resolution (e.g., $1280 \times 768$) [S1].

**Steps:**

1.  **View Extraction:**
    A window with the resolution of the vertical axis of the hologram moves along the horizontal axis to acquire sub-holograms that simulate a pinhole camera view [S1]. The number of views is determined by the targeted field of view (FOV) and angular resolution [S1]. Overlapping apertures can be chosen to improve rendering quality [S1].

2.  **Suppression of Aperture Diffraction (Apodization):**
    This step suppresses diffraction artifacts caused by the finite aperture of the extracted views [S1].

3.  **Back Propagation:**
    Numerical back propagation is performed on the apodized sub-holograms to reconstruct the light field at the display plane [S1]. This step requires only 1D Fast Fourier Transforms (FFTs) with a pre-computed kernel due to the constant distance [S1].

4.  **Colour Balancing:**
    Color balancing is applied to the reconstructed views to ensure correct color reproduction on the display [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_hologram_to_views(hologram, num_views, screen_height, screen_width, fov_degrees, angular_res_degrees):
    """
    Pre-processes a hologram to generate views for an autostereoscopic display.
    hologram: 2D array of shape (M, N) [S1].
    num_views: Integer, number of views to extract [S1].
    screen_height: Integer, vertical resolution of the screen [S1].
    screen_width: Integer, horizontal resolution of the screen [S1].
    fov_degrees: Float, total field of view in degrees [S1].
    angular_res_degrees: Float, angular resolution per view in degrees [S1].
    Returns: List of 2D arrays, each representing a view.
    """
    views = []
    M, N = hologram.shape
    # Calculate horizontal step size based on FOV and angular resolution [S1]
    step = max(1, int(N * angular_res_degrees / fov_degrees))
    
    for i in range(num_views):
        x_start = i * step
        # Step 1: View Extraction
        # Window moves along horizontal axis, height matches screen vertical resolution [S1]
        sub_holo = hologram[:, x_start:x_start + screen_width]
        
        # Step 2: Suppression of aperture diffraction (Apodization)
        # Apodization window type not specified in sources [S1].
        # Apply standard 2D window function (e.g., Hann) to suppress edge diffraction [G]
        window = np.outer(np.hanning(screen_height), np.hanning(screen_width))
        apodized_holo = sub_holo * window
        
        # Step 3: Back propagation
        # 1D FFT along horizontal axis with pre-computed quadratic phase kernel [S1]
        # Standard Fresnel back-propagation approximation [G]
        freq = np.fft.fftfreq(screen_width)
        kernel = np.exp(-1j * np.pi * freq**2) # Simplified pre-computed kernel [G]
        reconstructed_view = np.fft.ifft(kernel * np.fft.fft(apodized_holo, axis=1), axis=1).real
        
        # Step 4: Colour balancing
        # Color balancing algorithm not specified in sources [S1].
        # Normalize intensity to [0, 1] for display [G]
        max_val = np.max(reconstructed_view)
        balanced_view = reconstructed_view / max_val if max_val > 0 else reconstructed_view
        
        views.append(balanced_view)
    return views
```

**Parameters:**
*   **Number of Views:** Determined by the display's viewing angle and angular resolution. For a 70° viewing angle with 1° angular resolution, 70 views are extracted [S1].
*   **View Resolution:** Equals the 2D resolution of the screen (e.g., $1280 \times 768$ pixels) [S1].
*   **Camera Focus:** The camera is typically focused at the front part of the object [S1].

**Edge Cases and Pitfalls:**
*   **FOV and Complexity:** Larger FOVs require more views, increasing computational complexity [S1].
*   **Occlusion Handling:** The framework handles occlusion in the numerical reconstruction, but specific algorithmic details are not provided [S1].
*   **Precision:** The back propagation step assumes a constant distance to enable 1D FFT optimization, which may introduce errors if the scene depth varies significantly [S1].

## Subtopics

### Beam Splitter (Half Mirror) Display
A reflection-based autostereoscopic display that uses a beam combiner to superimpose left/right LCD images, with field lenses directing illumination to appropriate eyes to avoid pixel registration tolerances [S2, unofficial]. A field lens is placed at the focus of a real (aerial) image to collimate rays passing through without affecting geometry [S2, unofficial]. Two LCD panels display left and right views, superimposed by a beam combiner. Field lenses direct illumination beams into the appropriate eye, making the right-view image appear dark to the left eye and vice versa [S2, unofficial]. Head-tracking illumination requires movable light sources, e.g., monochrome CRTs displaying high-contrast camera images of the left and right halves of the observer’s face [S2, unofficial]. Multiple-user access is possible using multiple independent illuminators [S2, unofficial]. Proposed by Woodgate et al. [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The computational complexity of the framework is $O(NM)$ per view, where $N$ and $M$ are the hologram dimensions [S1].
*   **Performance:** On a 3.3 GHz Intel Core i7-5820 CPU with Windows 8 (x64), for the 'Dice' dataset (142,903 points), processing times per view were: View extraction 0.04s, Apodization 0.38s, Back propagation 16.33s, Colour balancing 1.19s [S1].
*   **Hardware:** Tested on an Holografika HoloVizio 722RC light field display (72 projectors, 70° viewing angle) [S1].
*   **Scaling:** The back propagation step is the most computationally expensive, requiring 1D FFTs with a pre-computed kernel due to the same distance [S1].
*   **Strengths:** Preserves holographic data integrity while suppressing diffraction artifacts; suitable for high-end 3D visualization on light field displays [S1].
*   **Limitations:** High computational cost, especially for back propagation; requires pre-processing for each hologram [S1].

## Background
The framework was proposed for the three-dimensional rendering of computer-generated holograms acquired from point-clouds on light field displays [S1]. It addresses the challenge of displaying holographic data on autostereoscopic displays that use an array of projectors to create a light field [S1]. The Holografika HoloVizio 722RC display, used in the experiments, is a scalable light field system design based on a specially arranged array of 72 projectors [S1].

## Sources
[S1] Three-dimensional rendering of computer-generated holograms acquired from point-clouds on light field displays, https://doi.org/10.1117/12.2237581, fetched 2026-11-04
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
