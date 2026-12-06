# Style Function Animation

Also called: Animation Module, Exponential Style Function, Time-varying coefficient, Time-varying coefficient function for style transitions

## Overview
The Style Function Animation is a time-varying coefficient function $S(t)$ used to modify the rendering style of a volume dataset based on user interaction [S1, S2, S3, unofficial]. It solves the problem of dynamically transitioning between different visual representations (e.g., from Direct Volume Rendering to Maximum Intensity Projection) to highlight regions of interest or indicate user engagement [S1, S2, S3, unofficial]. Unlike static transfer functions, this method provides smooth, exponential interpolation of style parameters over time, allowing the visualization to adapt to the duration and nature of the user's interaction [S1, S2, S3, unofficial]. It is distinct from sibling methods like Cosine Palette Color Mapping or Gaussian Transfer Functions, which map scalar values to color/opacity statically or based on data distribution, whereas this method maps interaction state to rendering style [S1, S2, S3, unofficial].

## How it works
The method evaluates an exponential interpolation function to determine a style factor $S(t)$ that modulates the rendering pipeline [S1, S2, S3, unofficial].

**Inputs and Outputs:**
*   **Input:**
    *   $t_{current}$: The current time point of the interaction [S1, S2, S3, unofficial].
    *   $t_{start}$: The time point when the interaction started or stopped [S1, S2, S3, unofficial].
    *   $S(t_{start})$: The style function value immediately before the beginning or ending of the interaction [S1, S2, S3, unofficial].
    *   $S(t_{dest})$: The destination style value, determined by the interaction event [S1, S2, S3, unofficial].
    *   Interaction type: Rotation or Zooming [S2, S3, unofficial].
    *   (For Zooming only) Voxel spatial coordinates and the user-interaction point coordinates [S2, S3, unofficial].
*   **Output:**
    *   A structure containing:
        1.  **Flags:** Define extra features such as cut-aways [S1, unofficial].
        2.  **Factors:** Define contributions of different rendering styles to the final result, primarily the style function value $S(t_{current})$ [S1, unofficial].
    *   The style function value is a floating-point number in the interval $[0, 1]$ [S2, S3, unofficial]. A value of 0 corresponds to no user interaction, and 1 corresponds to very long interaction [S2, S3, unofficial].

**Data Structures:**
The output is a structure (e.g., a struct or object) with fields for flags (boolean or integer bitmask) and factors (floating-point values). The specific layout of flags is not detailed beyond mentioning "cut-aways" [S1, unofficial]. The factor $S(t_{current})$ is a single float [S2, S3, unofficial].

**Parameters:**
*   $S(t_{dest})$:
    *   $1$ if the user **started** interacting [S1, S2, S3, unofficial].
    *   $0$ if the user **stopped** interacting [S1, S2, S3, unofficial].
*   Time difference $\Delta t = t_{current} - t_{start}$ [S1, S2, S3, unofficial].

**Formula:**
The core calculation is an exponential interpolation:

$$S(t_{current}) = S(t_{start}) \cdot e^{-(t_{current} - t_{start})} + S(t_{dest}) \cdot (1 - e^{-(t_{current} - t_{start})})$$

Where:
*   $S(t_{current})$ is the current style function value [S1, S2, S3, unofficial].
*   $S(t_{start})$ is the style function value before the beginning or ending of the interaction [S1, S2, S3, unofficial].
*   $S(t_{dest})$ is the target value ($0$ or $1$) [S1, S2, S3, unofficial].
*   $t_{current}$ and $t_{start}$ are time points [S1, S2, S3, unofficial].

**Steps:**
1.  Detect user interaction event (start or stop) [S1, S2, S3, unofficial].
2.  Set $t_{start}$ to the current time when the event occurs [S1, S2, S3, unofficial].
3.  Set $S(t_{start})$ to the previous value of the style function [S1, S2, S3, unofficial].
4.  Set $S(t_{dest})$ to $1$ if interaction started, or $0$ if interaction stopped [S1, S2, S3, unofficial].
5.  For each frame during interaction:
    a. Get current time $t_{current}$ [S1, S2, S3, unofficial].
    b. Calculate $\Delta t = t_{current} - t_{start}$ [S1, S2, S3, unofficial].
    c. Calculate $S(t_{current})$ using the formula above [S1, S2, S3, unofficial].
6.  If the interaction type is **Zooming**:
    a. Determine the user-interaction point (position of initial interaction on the object) [S2, S3, unofficial].
    b. For each voxel, calculate its projection relative to the interaction point [S2, S3, unofficial].
    c. Adjust the style parameters such that the closer a voxel's projection is to the interaction point, the higher the style-function value is [S2, S3, unofficial]. This creates a spatially-dependent factor [S2, S3, unofficial].
7.  If the interaction type is **Rotation**:
    a. The style function value $S(t_{current})$ is applied uniformly to the whole object [S2, S3, unofficial].
8.  Pass the resulting structure (flags and factors) to the rendering module [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class StyleFunctionAnimation:
    def __init__(self):
        self.t_start = 0.0
        self.s_start = 0.0
        self.s_dest = 0.0
        self.interaction_active = False
        self.interaction_type = None # 'rotation' or 'zooming'
        self.interaction_point = None # 3D coordinates for zooming

    def on_interaction_start(self, interaction_type, current_time, current_s_value, interaction_point=None):
        """Called when user begins interaction."""
        self.interaction_active = True
        self.interaction_type = interaction_type
        self.t_start = current_time
        self.s_start = current_s_value
        self.s_dest = 1.0 # Destination is 1 when starting interaction
        if interaction_type == 'zooming':
            self.interaction_point = interaction_point
        else:
            self.interaction_point = None

    def on_interaction_stop(self, current_time, current_s_value):
        """Called when user ends interaction."""
        self.interaction_active = False
        self.t_start = current_time
        self.s_start = current_s_value
        self.s_dest = 0.0 # Destination is 0 when stopping interaction
        self.interaction_point = None

    def evaluate(self, current_time):
        """
        Returns the style function value and structure for the current frame.
        """
        if not self.interaction_active:
            # If not active, style is likely 0 or static, but formula handles decay to 0
            # Ensure we use the last known start state if needed, but typically
            # interaction stops trigger the decay.
            pass

        delta_t = current_time - self.t_start
        
        # Exponential interpolation formula
        # S(t_current) = S(t_start) * e^(-delta_t) + S(t_dest) * (1 - e^(-delta_t))
        exp_term = math.exp(-delta_t)
        s_current = self.s_start * exp_term + self.s_dest * (1.0 - exp_term)

        # Clamp to [0, 1] to handle precision issues
        s_current = max(0.0, min(1.0, s_current))

        # Prepare output structure
        result_flags = 0 # Placeholder for cut-aways etc.
        result_factors = {'style_value': s_current}

        # Spatial adjustment for zooming
        if self.interaction_type == 'zooming' and self.interaction_point is not None:
            # Note: The source states "closer ... higher the style-function value".
            # The base s_current is the global factor. The spatial dependency
            # modifies the contribution per voxel. The exact spatial function
            # is not given in the sources, only the qualitative description.
            # We return the global s_current and the interaction point for the renderer
            # to apply the spatial weighting.
            result_factors['interaction_point'] = self.interaction_point
            result_factors['spatial_dependency'] = True

        return {
            'flags': result_flags,
            'factors': result_factors
        }
```

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential decay $e^{-\Delta t}$ can underflow for large $\Delta t$, resulting in $0$. This is expected behavior as the style converges to $S(t_{dest})$ [S1, S2, S3, unofficial].
*   **Boundary Conditions:** When the user stops interaction, the function smoothly changes back to the original value ($S(t_{dest})=0$) [S1, S2, S3, unofficial]. Implementers must ensure $t_{start}$ is updated correctly at the moment of stopping to prevent discontinuities [S1, unofficial].
*   **Spatial Dependency:** For zooming, the source mentions a spatially-dependent factor but does not provide the exact mathematical function for weighting voxels based on distance to the interaction point [S2, S3, unofficial]. This must be implemented by the rendering module using the provided interaction point [S2, S3, unofficial].

## Subtopics

### Zooming Interaction
*   **What it is:** An interaction mode where the user zooms into a specific region of the volume.
*   **Distinction:** Unlike rotation, it transfers a spatially-dependent factor. The style function value is higher for voxels closer to the interaction point [S2, S3, unofficial].
*   **When to choose:** When the goal is to highlight a specific sub-region of the volume based on user focus [S2, S3, unofficial].
*   **Link:** [Zooming Interaction](5349-parametric-function-generation.md#zooming-interaction) (Note: Link to parent or specific sibling if available; otherwise link to parent).

### Rotation Interaction
*   **What it is:** An interaction mode where the user rotates the view of the volume.
*   **Distinction:** The style function value is uniform for the whole object; no spatial dependency is applied [S2, S3, unofficial].
*   **When to choose:** When the goal is to indicate general user engagement or to transition the entire volume's style (e.g., from DVR to MIP) during navigation [S2, S3, unofficial].
*   **Link:** [Rotation Interaction](5349-parametric-function-generation.md#rotation-interaction) (Note: Link to parent or specific sibling if available; otherwise link to parent).

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frame for the global style calculation [S1, S2, S3, unofficial]. For zooming, $O(N)$ where $N$ is the number of voxels if spatial weighting is applied per-voxel in the shader or CPU [S2, S3, unofficial].
*   **Memory Complexity:** $O(1)$ for storing the state variables ($t_{start}, s_{start}, s_{dest}$) [S1, S2, S3, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The exponential function is computationally inexpensive [S1, S2, S3, unofficial].
*   **Strengths:** Provides smooth, natural-looking transitions based on user behavior; simple to implement [S1, S2, S3, unofficial].
*   **Limitations:** The spatial weighting for zooming is not explicitly defined in the sources, requiring implementation guesswork [S2, S3, unofficial]. The decay rate is fixed (implicit in the formula $e^{-\Delta t}$), which may not suit all interaction speeds [S1, S2, S3, unofficial].
*   **When to use:** When dynamic focus+context visualization is required, specifically to link rendering style changes to user interaction duration [S1, S2, S3, unofficial].
*   **When not to use:** For static visualizations or when precise control over the transition curve shape (beyond exponential) is required [S1, S2, S3, unofficial].

## Background
The Style Function Animation was introduced by P. Sikachev, P. Rautek, S. Bruckner, and M. E. Gröller in the paper "Dynamic Focus+Context for Volume Rendering" published in 2010 [S1, S2, S3, unofficial]. It is part of a system that combines engagement estimation with dynamic visual representations to improve the exploration of volume data [S1, S2, S3, unofficial]. The method is used in conjunction with other visual representations such as DVR-MIP interpolation, radial opacity change, and focus translation [S2, S3, unofficial].

## Sources
[S1] Dynamic Focus + Context for Volume Rendering, https://doi.org/10.2312/pe/vmv/vmv10/331-338, fetched 2026-10-26 (unofficial)
[S2] (PDF) Dynamic Focus+Context for Volume Rendering - ResearchGate, https://www.researchgate.net/publication/220839241_Dynamic_FocusContext_for_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S3] PDF Dynamic Focus+Contextfor Volume Rendering - GitHub Pages, https://sbruckner.github.io/assets/pdf/Sikachev-2010-DFC.pdf, fetched 2026-10-27 (unofficial)
