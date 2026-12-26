# Screen-space Halos (Internal)

Also called: Depth-based Halo Generation, Internal Halos, VOM Halo Rendering, Vicinity Occlusion Map Halo Rendering

## Overview
Screen-space Halos (Internal) renders halos over non-background pixels by analyzing depth discontinuities and modulating halo intensity with average depth, preventing halo rendering where depth variation is minimal [S1, unofficial]. It builds on [Screen-space voxel techniques](21354-screen-space-voxel-techniques.md) by focusing on enhancing the shape perception of internal structures rather than outlining silhouettes [S1, unofficial]. Unlike basic halos rendered over background pixels, internal halos are applied to non-background pixels [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Depth map $D$, Phong shading color map $P_{hong}$, vicinity window size parameters $size_x, size_y$, halo scaling factor $factorhalo$, halo color $Colorhalo$, and a depth threshold $T$ [S1, unofficial].
*   **Outputs:** Final pixel color $Color[x, y]$ [S1, unofficial].

**Data Structures:**
*   **Depth Map:** A 2D array where $D[x, y]$ stores the depth value of the pixel at screen coordinates $(x, y)$ [S1, unofficial].
*   **Average Depth Map:** A 2D array $avgdepth[x, y]$ storing the mean depth of the vicinity window for each pixel [S1, unofficial].

**Steps:**

1.  **Calculate Average Depth:**
    For every pixel $(x, y)$ in the screen space, compute the average depth of its neighbors within the vicinity window defined by $size_x$ and $size_y$ [S1, unofficial]. The number of elements in the window is $NElems = (2size_x + 1) \times (2size_y + 1)$ [S1, unofficial].
    $$
    avgdepth[x, y] = \frac{1}{NElems} \sum_{i=x-size_x}^{x+size_x} \sum_{j=y-size_y}^{y+size_y} D[i, j]
    $$
    [S1, unofficial]

2.  **Calculate Halo Intensity:**
    For internal halos (non-background pixels where $D[x, y] > 0$), calculate the halo intensity $inthalo$ based on the difference between the average depth of the vicinity and the current pixel's depth [S1, unofficial].
    $$
    inthalo = (avgdepth[x, y] - D[x, y]) \times factorhalo
    $$
    [S1, unofficial]
    For background pixels ($D[x, y] = 0$), the intensity is calculated as $inthalo = avgdepth[x, y] \times factorhalo$ [S1, unofficial].

3.  **Apply Thresholding:**
    To avoid rendering halos at every pixel where there is minor depth variation, a threshold $T$ based on pixel depth is defined [S1, unofficial]. Only elements above the threshold that contribute to the average depth must be taken into account in the average depth calculation to decrease the intensity of the halo conveniently [S1, unofficial]. The exact threshold formula is not given in the sources.

4.  **Blend Color:**
    Modify the final color of the pixel by blending the original Phong color with the halo color based on the calculated intensity [S1, unofficial].
    $$
    Color[x, y] = (1 - inthalo) \times P_{hong}[x, y] + inthalo \times Colorhalo
    $$
    [S1, unofficial]

**Parameters:**
*   $size_x, size_y$: Define the resolution of the vicinity. The resolution of the vicinity region can be interactively changed to fine tune the results [S1, unofficial].
*   $factorhalo$: A user-defined weight to increase the intensity of the halo effect. Higher values make the shading modification more perceptible [S1, unofficial]. Typical values range from 0.39 to 0.78 based on testing [S1, unofficial].
*   $Colorhalo$: The user-defined color applied to the halo. It should be chosen to provide shape cues [S1, unofficial]. Avoid black halos, as they are difficult to distinguish from lighting darkening [S1, unofficial].
*   $T$: Threshold for depth variation. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Semi-transparent pixels:** Pixels representing semi-transparent structures often have a depth of zero in the depth map, so they are not emphasized with halos [S1, unofficial].
*   **Black Halo Color:** Using a black halo color does not provide enough shape cues because it is difficult to judge if pixels are darkened due to lighting or the rendered halo [S1, unofficial].
*   **Occlusion:** When rendering internal halos, care must be taken to ensure that foreground structures do not incorrectly display halos behind them [S1, unofficial].

## Subtopics

### Structure Enhancement via Segmented Halos
A technique to generate local halos around specific segmented structures, using their depth to compute the Vicinity Occlusion Map (VOM) while using other elements' depth only for occlusion checks [S1, unofficial].
*   **What it is:** It isolates specific anatomical or geometric structures (e.g., a vascular tree) for halo enhancement [S1, unofficial].
*   **How it works:** The depth of the segmented structures is used to compute the VOM [S1, unofficial]. The depth of non-segmented (other) elements is used to determine if halo pixels are occluded by closer structures [S1, unofficial]. If a halo pixel is occluded by a closer structure, its color remains untouched (the halo is not applied) [S1, unofficial].
*   **When to choose:** Use this when you need to highlight specific internal components without adding visual clutter from surrounding structures [S1, unofficial].
*   **Pitfall:** Correct occlusion handling is required so that foreground structures (e.g., ribs) do not incorrectly display halos behind them [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The calculation of the average depth map is $O(N \cdot W^2)$ where $N$ is the number of pixels and $W$ is the window size ($2size_x+1$) [S1, unofficial]. The subsequent intensity and color blending steps are $O(N)$ [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Real-time frame rates are obtained for relatively big models (e.g., 512x512x512 voxels) on hardware such as an Intel Core 2 Duo CPU and NVIDIA GeForce GTX 280 GPU [S1, unofficial]. The penalty suffered by the approach when generating both ambient occlusion and halos is low compared to the cost of the ray casting process [S1, unofficial].
*   **Strengths:** Real-time computation; parameters can be changed interactively without cost; enhances shape perception of internal structures; low performance overhead [S1, unofficial].
*   **Limitations:** Relies on accurate depth maps; semi-transparent pixels may be ignored; requires careful tuning of halo color to avoid ambiguity with lighting [S1, unofficial].

## Background
The technique was introduced in the context of depth-enhanced Direct Volume Rendering (DVR) to improve the perception of shape and structure in volumetric data [S1, unofficial]. It is part of a broader family of screen-space techniques that use depth information to approximate local illumination effects [S1, unofficial]. The method was implemented and tested as part of a system providing real-time ambient occlusion and halos [S1, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
