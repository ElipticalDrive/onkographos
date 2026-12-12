# Sketch-based Transfer Function Editing

Also called: Sketch-based TF Design, Sketch-based TF Design using Strokes, Sketch-based 1D Transfer Function Design (Strokes), Sketch-based Transfer Function Design (Slices)

## Overview
Sketch-based Transfer Function Editing allows users to define or modify transfer functions (TFs) by drawing strokes directly on volume rendering views or dedicated 1D/2D canvases, rather than manipulating abstract widgets [S1, S2, unofficial]. Unlike [Parallel Coordinates based Transfer Function Design](8511-parallel-coordinates-based-transfer-function-design.md) which maps data dimensions to axes, or [2D Transfer Function Widget](5735-2d-transfer-function-widget.md) which uses geometric primitives, this method leverages direct manipulation and spatial intuition [S1, S2, unofficial]. It distinguishes itself by enabling the definition of foreground/background layers or complex opacity profiles through free-form sketching, which is then interpreted by the system to generate the final TF [S1, S2, unofficial].

## How it works
The method varies significantly by implementation, ranging from stroke-based 1D TF generation to neural network-based high-dimensional TF synthesis [S1, S2, unofficial]. The following details cover the primary implementations found in the sources: the Voxel TIPs interface (multi-touch tabletop) and the stroke-based systems by Ropinski et al. and Tzeng et al. [S1, S2, unofficial].

### Inputs and Outputs
*   **Input:** User-drawn strokes (2D coordinates on screen or canvas), touch gestures (tap, drag, pinch), or selected regions (thumbnails) [S1, S2, unofficial].
*   **Output:** A Transfer Function mapping data values (intensity, gradient magnitude) to optical properties (color, opacity) [S1, S2, unofficial].

### Data Structures
*   **Voxel TIPs GUI Layout [S2, unofficial]:**
    *   **Upper Area:** Volume rendering display [S2, unofficial].
    *   **Lower White Screens:** Divided into ten equally sized segments for sketching/editing TF shapes [S2, unofficial].
    *   **Background:** Histograms of intensity or gradient magnitude [S2, unofficial].
    *   **Bottom Bar:** Array of intensity-based thumbnails [S2, unofficial].
    *   **Top Bar:** Color bar depicting current color map [S2, unofficial].
    *   **Bottom Gray Bar:** Reference to original intensity grayscale values [S2, unofficial].
    *   **Editing Mode Buttons:** Located left (intensity) and right (gradient magnitude) of white screens. Modes: ramp-like, sliding window, multiple sliders, sketching tool [S2, unofficial].
*   **Voxel TIPs Hardware [S2, unofficial]:** Samsung UE55F8000 55” TV at ~95 cm height; ZaagTech X Series 16 Touch Overlay (infrared sensors); Unity (C#) / GLSL on Windows 7.

### Steps and Interaction

#### 1. Initial Concept Generation (Voxel TIPs) [S2, unofficial]
Users can create an initial TF draft using specific tools before refining:
1.  **Sliding Window Scanning:**
    *   A rectangular pulse with controlled amplitude is applied to scan the intensity or gradient magnitude domain [S2, unofficial].
    *   The window highlights a selected domain interval by setting constant opacity within the interval and zero outside [S2, unofficial].
    *   Pulse height and width are adjusted by dragging two cursors at the top edges [S2, unofficial].
    *   The window is dragged through the domain for a full scan, with interval resolution defined by the user-adjusted window length [S2, unofficial].
2.  **Mixing Table (Multiple Sliders):**
    *   Ten equally sized vertical sliders are placed side-by-side along the TF domain [S2, unofficial].
    *   Each slider is associated with an independent rectangular pulse of adjustable height, fixed to the domain represented by a thumbnail [S2, unofficial].
    *   Sliders are dragged or tapped to set height (opacity) [S2, unofficial].
    *   Thumbnails act as toggle buttons for opacity (zero or one), enabling selection of multiple areas of interest [S2, unofficial].
3.  **Thumbnails:**
    *   Visual representations of data subsets [S2, unofficial].
    *   Each thumbnail represents voxels with intensity values in a bounded interval of length 10% of the full parameter domain [S2, unofficial].
    *   Tapping a thumbnail applies full opacity to that interval [S2, unofficial].
    *   Illustrated using particle-based volume rendering (lower resolution emissive/opaque particles) [S2, unofficial].

#### 2. Refinement via Sketching (Voxel TIPs) [S2, unofficial]
1.  **Sketching Tool:**
    *   Users freely draw strokes on the white screens to define the TF shape [S2, unofficial].
    *   Each stroke updates the function at the selected domain values [S2, unofficial].
    *   Allows global definition of TF shapes (not just trapezoids) and intricate detail addition [S2, unofficial].
2.  **Color Assignment:**
    *   Double tapping the color bar evokes a handle and HSV color picker [S2, unofficial].
    *   Selected color is applied to the handle [S2, unofficial].
    *   Tapping the handle opens/closes the picker [S2, unofficial].
    *   Dragging/dropping a handle outside the color bar area deletes it [S2, unofficial].
    *   Dropping a handle elsewhere on the bar changes its position, setting color interpolation between neighboring handles [S2, unofficial].

#### 3. Geometric Transformations (Voxel TIPs) [S2, unofficial]
Interactions on the upper screen area allow volume navigation:
*   (a) One tap and drag: Angle-center rotation [S2, unofficial].
*   (b) Two taps and press and revolve: Rotation along axis orthogonal to screen plane [S2, unofficial].
*   (c) Pinching or press and drag with two fingers: Uniform scale [S2, unofficial].
*   (d) Multi-touch drag: Translation [S2, unofficial].
*   (e) Three or more consecutive taps: Reset position and orientation state [S2, unofficial].

#### 4. Stroke-Based 1D TF Design (Ropinski et al.) [S1, unofficial]
1.  User draws strokes on the volume rendering view or a dedicated canvas [S1, unofficial].
2.  Strokes define foreground and background layers to extract structures [S1, unofficial].
3.  The system interprets the strokes to define the 1D TF [S1, unofficial].
4.  Users refine the TF by adjusting the color and opacity of each extracted layer [S1, unofficial].

#### 5. Direct Manipulation on Volume View (Guo et al.) [S1, unofficial]
1.  User draws strokes directly on the volume rendering view [S1, unofficial].
2.  Strokes manipulate color, transparency, contrast, and other optical properties directly [S1, unofficial].
3.  The system intelligently defines 1D TFs based on the user sketches [S1, unofficial].

#### 6. Neural Network-Based High-Dimensional TF (Tzeng et al.) [S1, unofficial]
1.  User sketches volume slices to assign color and transparency [S1, unofficial].
2.  The system uses an artificial neural network to generate high-dimensional TFs from the sketches [S1, unofficial].

#### 7. Feature Fusion (Wu and Qu) [S1, unofficial]
1.  User sketches on rendered images to select features [S1, unofficial].
2.  Multiple features in distinct rendering results are fused into a comprehensive visualization based on the sketches [S1, unofficial].

### Tool Switching Adaptation (Voxel TIPs) [S2, unofficial]
When exchanging functionalities, the prior TF is adapted to fit the current tool type:
*   Switching from ramp-like to sketching: TF remains unchanged [S2, unofficial].
*   Switching from sketching to multiple sliders: TF is converted into a rectangular pulse train according to the average of the values in the range of each slider [S2, unofficial].

### Pseudocode (Voxel TIPs Sketching Logic)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Simplified representation of Voxel TIPs sketching and tool switching logic
# Note: This is a logical representation of the interaction flow described in [S2, unofficial].

class SketchBasedTF:
    def __init__(self, domain_size=1000):
        self.domain_size = domain_size
        self.opacity_curve = [0.0] * domain_size
        self.color_handles = [] # List of (position, color)
        self.current_tool = "sketching" # 'sliding_window', 'mixing_table', 'ramp', 'sketching'

    def apply_sliding_window(self, start_idx, width, height):
        """
        Applies a rectangular pulse to the opacity curve.
        start_idx: Start index of the window.
        width: Width of the window.
        height: Opacity value (0.0 to 1.0).
        """
        for i in range(start_idx, min(start_idx + width, self.domain_size)):
            self.opacity_curve[i] = height

    def apply_mixing_table(self, slider_indices, heights):
        """
        Converts the current TF into a rectangular pulse train based on slider averages.
        slider_indices: List of indices representing slider positions.
        heights: List of opacity values for each slider.
        """
        # Reset curve to zero initially for the pulse train conversion
        self.opacity_curve = [0.0] * self.domain_size
        
        # Define fixed intervals for the 10 sliders (example: 10% each)
        interval_size = self.domain_size // 10
        for idx, height in zip(slider_indices, heights):
            start = idx * interval_size
            end = start + interval_size
            for i in range(start, min(end, self.domain_size)):
                self.opacity_curve[i] = height

    def sketch_stroke(self, points):
        """
        Updates the opacity curve based on free-form sketching points.
        points: List of (x, y) coordinates where x is domain index, y is opacity.
        """
        for x, y in points:
            if 0 <= x < self.domain_size:
                self.opacity_curve[int(x)] = y

    def switch_tool(self, new_tool):
        """
        Adapts the current TF to the new tool type.
        """
        if self.current_tool == "sketching" and new_tool == "mixing_table":
            # Convert sketch to rectangular pulse train based on slider averages
            # This requires binning the current opacity curve into 10 segments
            interval_size = self.domain_size // 10
            new_heights = []
            for i in range(10):
                start = i * interval_size
                end = start + interval_size
                segment = self.opacity_curve[start:end]
                avg_height = sum(segment) / len(segment) if segment else 0.0
                new_heights.append(avg_height)
            
            # Reconstruct the curve as a pulse train
            self.opacity_curve = [0.0] * self.domain_size
            for idx, height in enumerate(new_heights):
                start = idx * interval_size
                end = start + interval_size
                for j in range(start, min(end, self.domain_size)):
                    self.opacity_curve[j] = height
            
        elif self.current_tool == "ramp" and new_tool == "sketching":
            # TF remains unchanged
            pass
        
        self.current_tool = new_tool

    def assign_color(self, handle_pos, color):
        """
        Assigns a color to a handle at a specific position.
        """
        # Remove existing handle at pos if any
        self.color_handles = [(h, c) for h, c in self.color_handles if h != handle_pos]
        self.color_handles.append((handle_pos, color))
        # Sort handles by position
        self.color_handles.sort(key=lambda x: x[0])

    def get_color_at(self, domain_value):
        """
        Interpolates color based on handles.
        """
        if not self.color_handles:
            return (0, 0, 0) # Default black
        
        # Find surrounding handles
        for i in range(len(self.color_handles) - 1):
            h1, c1 = self.color_handles[i]
            h2, c2 = self.color_handles[i+1]
            if h1 <= domain_value <= h2:
                # Linear interpolation
                t = (domain_value - h1) / (h2 - h1) if h2 != h1 else 0
                r = c1[0] + t * (c2[0] - c1[0])
                g = c1[1] + t * (c2[1] - c1[1])
                b = c1[2] + t * (c2[2] - c1[2])
                return (r, g, b)
        
        # If outside range, use nearest handle
        if domain_value < self.color_handles[0][0]:
            return self.color_handles[0][1]
        else:
            return self.color_handles[-1][1]
```

### Edge Cases and Pitfalls
*   **Tool Switching Ambiguity:** Switching from sketching to mixing table requires binning the continuous sketch into discrete slider averages, which may lose fine details [S2, unofficial].
*   **Precision:** Touch gestures on large screens (e.g., 55” TV) may have lower precision than mouse input, though users reported better intention reproduction [S2, unofficial].
*   **Histogram Interpretation:** Thumbnails represent 10% intervals; users must understand this mapping to select correct regions [S2, unofficial].

## Subtopics

### [Interactive Volume Rendering with Multi-Dimensional TFs](6183-interactive-volume-rendering-with-multi-dimensional-tfs.md)
This method enables users to specify and edit multi-dimensional transfer functions (TFs) through direct manipulation, addressing the limitation of 1D TFs in capturing complex material boundaries. It distinguishes itself by allowing users to "paint" opacity into the TF domain by pointing at geometric features in the volume, using a 3D TF defined by scalar value, gradient magnitude, and second derivative.

### Sliding Window Scanning
A technique to scan the intensity and gradient magnitude domains to sketch initial concepts for intensity-based and gradient-based transfer function terms [S2, unofficial]. It involves applying a sliding window to scan the domain and configuring multiple sliders to assign nonzero opacity values to the region of interest [S2, unofficial].

### Sketch-based Feature Fusion
A method where, based on user sketches on the rendered images, multiple features in distinct rendering results are fused into a comprehensive visualization [S1, unofficial]. Wu and Qu [99] propose fusing these features based on user sketches [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In user tests, Voxel TIPs (sketch-based) was compared to VoTracer (WIMP/mouse). Users found it more difficult to sketch a function with a mouse, preferring touch gestures that more accurately reproduce user intentions [S2, unofficial]. Users preferred Voxel TIPs for both intensity-based (87%) and gradient-based (93%) function design over the conventional mouse approach [S2, unofficial].
*   **Strengths:** Intuitive direct manipulation; allows rapid initial concept generation (sliding window, thumbnails); supports both global and local refinement; suitable for multi-touch surfaces [S2, unofficial].
*   **Limitations:** Relies on user's ability to interpret histograms and thumbnails; precision may vary with input device (touch vs. mouse) [S2, unofficial].
*   **When to use:** When users need to intuitively define complex TFs without learning abstract widget parameters; suitable for collaborative or standing interaction scenarios [S2, unofficial].
*   **When not to use:** When high precision is required and touch input is insufficient; when the user is not familiar with the visual metaphors (thumbnails, histograms) [S2, unofficial].

## Background
*   **Origin:** Several methods have been proposed to enable users to design TFs by sketching on the spatial domain [S1, unofficial].
    *   Tzeng et al. [90, 91] proposed systems allowing users to sketch volume slices to assign color and transparency, generating high-dimensional TFs using artificial neural networks [S1, unofficial].
    *   Ropinski et al. [80] proposed a sketch-based UI for 1D TF design where users draw strokes to define foreground/background layers [S1, unofficial].
    *   Guo et al. [30] proposed a system enabling direct manipulation of optical properties via user-drawn strokes on the volume view [S1, unofficial].
    *   Wu and Qu [99] proposed fusing multiple features based on user sketches on rendered images [S1, unofficial].
    *   Lopes et al. [S2, unofficial] developed Voxel TIPs, a sketch-based interface for volume rendering using a multi-touch tabletop, allowing explicit drawing, tweaking, and local/global definition of intensity- and gradient-based TFs.
*   **History:** The field evolved from WIMP-based TF editing to more intuitive, sketch-based interactions to reduce the cognitive load of defining TFs [S2, unofficial].
*   **Usage:** Used in medical imaging (CT datasets like PELVIX, BRAINIX, CARCINOMIX) and general volume visualization [S1, S2, unofficial].

## Sources
[S1] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S2] Explicit design of transfer functions for volume-rendered images, https://web.tecnico.ulisboa.pt/daniel.s.lopes/papers/Explicit%20design%20of%20transfer%20functions%20for%20volume-rendered%20images%20-%20Vis%20Comp%202017.pdf, fetched 2026-10-29 (unofficial)
