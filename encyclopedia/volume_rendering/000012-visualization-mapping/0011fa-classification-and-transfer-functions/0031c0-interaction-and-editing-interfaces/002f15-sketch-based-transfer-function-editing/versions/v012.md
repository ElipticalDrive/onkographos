# Sketch-based Transfer Function Editing

Also called: Sketch-based TF Design, Sketch-based TF Design using Strokes, Sketch-based 1D Transfer Function Design (Strokes), Sketch-based Transfer Function Design (Slices)

## Overview
Sketch-based Transfer Function Editing allows users to define or refine classification functions by drawing strokes directly on the volume rendering view or on dedicated 1D/2D parameter spaces, mapping spatial or parametric gestures to opacity and color values [S1, unofficial][S2, unofficial]. It distinguishes itself from widget-based methods like [2D Transfer Function Widget](5735-2d-transfer-function-widget.md) by replacing explicit handle manipulation with free-form drawing, and from [Automated Classification Widget Placement](5645-automated-classification-widget-placement.md) by relying on direct user intent rather than algorithmic optimization of widget positions [G].

## How it works
**Inputs and Outputs:**
*   **Input:** User-drawn strokes (sequences of points) on a 2D canvas representing either the spatial volume view or a 1D/2D parameter space (intensity, gradient magnitude) [S1, unofficial][S2, unofficial].
*   **Output:** A Transfer Function (TF) defined by opacity $\alpha(v)$ and color $C(v)$ as a function of input data values $v$ [S2, unofficial].

**Data Structures:**
The TF is typically represented as a piecewise linear function or a set of control points (handles) defining segments. In systems like Voxel TIPs, the domain is divided into segments (e.g., 10 equal parts for sliders) or handled as a continuous curve updated by stroke geometry [S2, unofficial].

**Steps:**
1.  **Sketching:** The user draws a stroke on the interface.
    *   *Spatial Sketching:* Drawing on the rendered volume view. The system maps the spatial location or intensity of the drawn pixels to TF parameters [S1, unofficial].
    *   *Parametric Sketching:* Drawing on a 1D graph (intensity/gradient axis). Each stroke updates the function at the selected domain values [S2, unofficial].
2.  **Interpretation & Mapping:**
    *   *Direct Mapping:* Strokes directly modify the TF curve. For example, a horizontal stroke at height $h$ sets opacity to $h$ for the corresponding intensity range [S2, unofficial].
    *   *Layer Extraction:* Strokes define foreground/background layers. The system extracts these layers and assigns initial color and opacity, which are then refined by adjusting the color and opacity of each layer [S1, unofficial].
3.  **Refinement & Tool Switching:**
    *   *Tool Switching:* Users switch between modes (Sliding Window, Mixing Table, Ramp-like, Sketching). Switching adapts the current TF to the new tool's representation; for instance, switching from sketching to multiple sliders converts the function into a rectangular pulse train based on the average values in each slider's range [S2, unofficial].
    *   *Fine-tuning:* Free-form sketching allows local adjustments to the TF shape, overriding previous coarse definitions [S2, unofficial].

**Formulas:**
*   *Sliding Window:* A rectangular pulse $P(v)$ with amplitude $A$ and width $W$ centered at $v_c$:
    $$
    P(v) = \begin{cases} 
    A & \text{if } |v - v_c| \le W/2 \\
    0 & \text{otherwise}
    \end{cases}
    $$
    Adjusted by dragging cursors at top edges [S2, unofficial].
*   *Ramp-like Function:* Piecewise linear interpolation between nodes $(v_i, \alpha_i)$:
    $$
    \alpha(v) = \alpha_i + \frac{\alpha_{i+1} - \alpha_i}{v_{i+1} - v_i} (v - v_i) \quad \text{for } v_i \le v \le v_{i+1}
    $$
    [S2, unofficial].

**Parameters:**
*   *Thumbnail Interval Length:* 10% of the full parameter domain [S2, unofficial].
*   *Number of Sliders:* 10 equally sized sliders in the Mixing Table mode [S2, unofficial].

**Edge Cases and Pitfalls:**
*   *Tool Switching Artifacts:* Switching from sketching to multiple sliders converts the function into a rectangular pulse train based on the average values in each slider's range, which may lose fine details [S2, unofficial].
*   *Precision:* Touch-based input on large surfaces may suffer from lower precision compared to mouse input, though users report better intention reproduction [S2, unofficial].

# Note: The sources do not provide explicit pseudocode for the stroke-to-TF mapping algorithm.

## Subtopics

### [Interactive Volume Rendering with Multi-Dimensional TFs](6183-interactive-volume-rendering-with-multi-dimensional-tfs.md)
This method enables users to specify and edit multi-dimensional transfer functions (TFs) through direct manipulation, addressing the limitation of 1D TFs in capturing complex material boundaries. It distinguishes itself by allowing users to "paint" opacity into the TF domain by pointing at geometric features in the volume, using a 3D TF defined by scalar value, gradient magnitude, and second derivative.

### Sliding Window Scanning
A technique to scan the intensity and gradient magnitude domains to sketch initial concepts for intensity-based and gradient-based transfer function terms [S2, unofficial]. It involves applying a sliding window to scan the domain, followed by configuring multiple sliders to assign nonzero opacity values to the region of interest [S2, unofficial].

### Sketch-based Feature Fusion
A method where, based on user sketches on the rendered images, multiple features in distinct rendering results are fused into a comprehensive visualization [S1, unofficial]. It involves fusing features from distinct rendering results based on user sketches [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Real-time interaction is supported, with stroke interpretation and TF updates occurring rapidly to enable immediate visual feedback [S2, unofficial].
*   **Memory Complexity:** Low. The TF is stored as a small set of control points or a 1D/2D texture [G].
*   **Performance:** Users found touch gestures more accurate for sketching intentions than mouse-based drawing [S2, unofficial].
*   **Strengths:** Intuitive, direct manipulation; supports rapid exploration and refinement; integrates well with volume rendering views [S1, unofficial][S2, unofficial].
*   **Limitations:** May lack precision for very fine TF details compared to explicit handle manipulation; requires user skill in sketching [S2, unofficial].
*   **When to Use:** When users have a clear visual idea of the desired segmentation and prefer direct manipulation over abstract parameter tuning [S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Originating from the need for more intuitive TF design tools, sketch-based methods were proposed by researchers such as Ropinski et al. [80] for 1D TF design using strokes to define foreground/background layers [S1, unofficial]. Tzeng et al. [90, 91] extended this to high-dimensional TFs generated via artificial neural networks from sketches on volume slices [S1, unofficial]. Guo et al. [30] developed a system for direct manipulation of optical properties via strokes on the volume view [S1, unofficial]. Lopes et al. [S2, unofficial] introduced Voxel TIPs, a multi-touch tabletop interface combining sliding windows, mixing tables, and free-form sketching for intensity and gradient-based TFs.

## Sources
[S1] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S2] Explicit design of transfer functions for volume-rendered images, https://web.tecnico.ulisboa.pt/daniel.s.lopes/papers/Explicit%20design%20of%20transfer%20functions%20for%20volume-rendered%20images%20-%20Vis%20Comp%202017.pdf, fetched 2026-10-29 (unofficial)
