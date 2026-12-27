# Haloed Line Integral Convolution

Also called: Depth Discontinuity Halos, Haloed LIC, Haloed Line Effect for 3D Flow, LIC with visibility-impeding halos, Visibility-Impeding Halos

## Overview
Haloed Line Integral Convolution is a volume rendering technique that uses an asymmetric filter kernel and halo detection to emphasize depth discontinuities between overlapping streamlines, preventing visibility-impeding artifacts [S1, unofficial]. It builds on [Line Integral Convolution (LIC)](7940-line-integral-convolution-lic.md) by generating two simultaneous textures (streamlines and halos) and modifying the raycasting accumulation to boost opacity when exiting a halo region, thereby highlighting the depth extent of 3D flow structures [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two 3D textures (streamlines and halos) generated from identically located concentric input spots, and a black background assumption [S1, unofficial].
*   **Outputs:** A rendered image where overlapping streamlines are separated by gaps indicating depth discontinuities [S1, unofficial].

**Data Structures:**
1.  **Streamline Texture ($T_{stream}$):** A 3D volume storing the integrated LIC values for the primary streamlines [S1, unofficial].
2.  **Halo Texture ($T_{halo}$):** A 3D volume storing the integrated LIC values for the halo regions, generated simultaneously with $T_{stream}$ using concentric input spots [S1, unofficial].
3.  **Filter Array ($v$):** An array of fixed bounds used for incremental LIC calculation [S1, unofficial]. Exact array sizes and bit packing are not given in the sources.

**Numbered Steps:**
1.  **Texture Generation:** Perform Line Integral Convolution simultaneously over two input textures containing identically located spots of concentric sizes to generate the streamline texture and the halo texture [S1, unofficial]. Streamline tracing is performed only once for the pair to minimize overhead [S1, unofficial].
2.  **Raycasting Initialization:** For each pixel, initialize accumulated color and opacity [S1, unofficial]. Trace rays through both the streamline and halo volumes simultaneously [S1, unofficial].
3.  **Accumulation Loop:** Accumulate color and opacity values along the streamline ray until the first exit from a halo region is noted [S1, unofficial]. Voxels lying between the entrance and exit points of the first-encountered halo are rendered in the normal fashion without the halo-induced opacity boost [S1, unofficial].
4.  **Halo Exit Handling:** Upon exiting a halo, increase the accumulated opacity by an amount proportional to the maximum density encountered in the previously traversed halo region [S1, unofficial].
5.  **LIC Update:** Update the integrated output texture value using the asymmetric filter kernel equations at each step along the streamline [S1, unofficial].

**Formulas:**
The incremental calculation for the LIC texture uses an asymmetric filter kernel [S1, unofficial]. Let $I'_0$ be the current integrated output texture value, $v_0$ be the current sample value (origin), and $v_{flength}$ be the value at the end of the filter window [S1, unofficial]. Let $flength$ be the length of the filter window [S1, unofficial].
For forward integration ($+1$):
$$ I'_{+1} = \frac{I'_0 - v_0}{c} + \frac{v_{flength+1}}{c^{flength}} $$
For backward integration ($-1$):
$$ I'_{-1} = \left( I'_0 - \frac{v_{flength}}{c^{flength}} \right) c + v_{-1} $$
Where:
*   $I'_0$: Current integrated value [S1, unofficial].
*   $v_0$: Current input sample value [S1, unofficial].
*   $v_{flength}$: Input sample value at the end of the filter window [S1, unofficial].
*   $v_{flength+1}$: Next input sample value (for forward) [S1, unofficial].
*   $v_{-1}$: Previous input sample value (for backward) [S1, unofficial].
*   $c$: Constant controlling the decay rate [S1, unofficial].

**Parameters:**
*   $c$: A constant controlling the rate of decrease in contribution for samples farther along the streamline, where $c < 1$ [S1, unofficial].
*   Background Color: Black [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If halos of different lines overlap in 3-space but the lines themselves do not intersect, the method will not indicate the existence of depth discontinuities between those lines [S1, unofficial].
*   The method assumes a black background [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The texture generation is efficient because streamline tracing is performed only once for the pair of volumes (streamline and halo) [S1, unofficial]. The raycasting step involves simultaneous traversal of two volumes, adding minimal overhead compared to single-volume LIC [S1, unofficial].
*   **Memory Complexity:** Requires storage for two 3D textures ($T_{stream}$ and $T_{halo}$) plus the filter array for incremental calculation [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficiently computes 3D flow textures that reveal directional information using an asymmetric, triangular-shaped filter kernel in combination with fast-LIC [S1, unofficial]. Effectively conveys depth extent and discontinuities in overlapping flow structures [S1, unofficial].
*   **Limitations:** Cannot distinguish depth discontinuities between non-intersecting lines if their halos overlap [S1, unofficial]. Limited to steady flow data in the described implementation (unsteady flow is mentioned as future work) [S1, unofficial].
*   **When to use:** Visualizing 3D flow data, specifically to handle overlapping lines and convey directional information in steady flow data [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
This method was developed by Wegenkittl et al. and published in IEEE Computer Graphics and Applications in July/August 1998 [S1, unofficial]. It was supported by ICASE under NASA contract NAS1-19480 [S1, unofficial]. The work builds upon previous LIC techniques and aims to improve the visualization of 3D flow data by addressing the ambiguity of overlapping streamlines [S1, unofficial]. The authors acknowledge Marc Levoy for providing the original volume rendering platform [S1, unofficial]. It is used to visualize 3D flow data, specifically to handle overlapping lines and convey directional information in steady flow data [S1, unofficial].

## Sources
[S1] Visualizing 3D Flow, https://www-users.cse.umn.edu/~interran/papers/cga98.pdf, fetched 2026-10-29 (unofficial)
