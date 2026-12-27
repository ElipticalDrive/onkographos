# Dynamic Focus+Context Framework

Also called: Dynamic Focus+Context Visualization Framework

## Overview
The Dynamic Focus+Context Framework is a visualization system that dynamically alters the rendering style of voxels based on user interaction semantics (rotation, panning, zooming) to highlight salient features and guide exploration [S1, unofficial][S3, unofficial]. Unlike static focus+context methods or those requiring pre-defined regions, this framework anticipates regions of interest through engagement estimation and applies short, non-obtrusive animations tied to user input timing [S1, unofficial][S3, unofficial]. It distinguishes itself from continuous animation approaches (e.g., Woodring and Shen [WS07]) by restricting visual enhancements to interaction periods [S3, unofficial]. Sources differ on exact animation timing: [S1, unofficial] states animations run "during and shortly after interaction," while [S3, unofficial] states they run "only at the beginning and the end of user interactions" [S1, unofficial][S3, unofficial].

## How it works
The framework operates as a feedback loop where user input modifies parameters that influence the rendering pipeline, consistent with the parent [Interaction](41-interaction.md) [G]. It consists of four sequential modules: Interaction, Engagement Estimation, Animation, and Rendering [S1, unofficial][S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs:** User interaction events (mouse position, button states, interaction type: rotation, panning, zooming) [S1, unofficial][S3, unofficial].
*   **Outputs:** Final rendered image with dynamic visual enhancements (e.g., opacity modulation, DVR-MIP interpolation) [S1, unofficial][S2, unofficial].

### Data Structures
The framework does not define a single monolithic data structure but passes information between modules [S3, unofficial]. The critical intermediate structure is the **Animation State**, returned by the Animation module and consumed by the Rendering module [S3, unofficial].

**Animation State Structure:**
*   `flags`: Boolean or integer flags defining extra features (e.g., `cut_away`, `halo`) [S3, unofficial].
*   `factors`: Floating-point values defining the contribution of different rendering styles to the final result (e.g., `style_function_value`, opacity weights) [S3, unofficial].
*   `time`: Current animation time parameter, used to interpolate style changes [S3, unofficial].

### Numbered Steps

1.  **Interaction Module:**
    *   Captures raw user input: mouse position, button events, and interaction type (rotation, panning, zooming) [S3, unofficial].
    *   For rotation and panning, uses a trackball metaphor [S3, unofficial].
    *   For zooming, calculates a modified model-view matrix $MV'$ based on the original $MV$, magnification factor $R$, and interaction center $P_{interaction}$ [S3, unofficial].
    *   Passes interaction metadata (type, parameters, speed, duration) to the Engagement Estimation module [S3, unofficial].

2.  **Engagement Estimation Module:**
    *   Evaluates the interaction type, speed, and duration [S3, unofficial].
    *   Incorporates statistics such as the duration of interaction with a particular region from a viewpoint or rotation around an axis [S3, unofficial].
    *   Predicts consecutive viewpoints based on interaction speed [S3, unofficial].
    *   Determines the "region of interest" (focus) without pre-defined regions, assuming the user is interested in parts of the object near the initial button click during zooming [S3, unofficial].

3.  **Animation Module:**
    *   Defines style parameters and flags for each voxel over time based on the engagement estimation output [S3, unofficial].
    *   Computes a **style function** $S(x, t)$ for arbitrary points $x$ in the scene visible to the user, where $t$ is time [S3, unofficial].
    *   Returns the `Animation State` structure containing flags (e.g., cut-aways) and factors (e.g., style function values) [S3, unofficial].
    *   **Timing Constraint:** Sources specify different animation windows: [S1, unofficial] restricts animations to "during and shortly after interaction," while [S3, unofficial] restricts them to "only at the beginning and the end of user interactions" [S1, unofficial][S3, unofficial].

4.  **Rendering Module:**
    *   Receives the `Animation State` [S3, unofficial].
    *   Applies dynamic visual representations to the volume data. Specific techniques mentioned include:
        *   **DVR-MIP Interpolation:** Blending between Direct Volume Rendering (DVR) and Maximum Intensity Projection (MIP) based on style factors [S1, unofficial].
        *   **Radial Opacity Change:** Modulating opacity based on distance from the focus region [S1, unofficial].
    *   Determines the final appearance of the rendered data [S3, unofficial].

### Formulas

**Zooming Transformation:**
The model-view matrix is modified to shift the center of the object during zooming [S3, unofficial]. Let $MV$ be the original model-view matrix, $MV'$ be the modified matrix, $R$ be the magnification factor, $P_{interaction}$ be the position of the initial button click (in view space), and $P_{center}$ be the center of the object (in view space) [S3, unofficial].

The transformation shifts the view focus towards $P_{interaction}$:
$$ MV' = T(P_{interaction}) \cdot MV $$
*(Note: The exact matrix multiplication order and translation vector definition are not fully specified in the sources, but the intent is to move the region of interest closer to the center of the viewpoint [S3, unofficial].)*

**Style Function:**
The style function $S(x, t)$ defines the rendering style for a voxel at position $x$ at time $t$. The sources do not provide a closed-form equation for $S(x, t)$, but describe it as a function that varies based on engagement parameters and time, returning factors for the rendering module [S3, unofficial].

### Parameters
*   **Interaction Types:** Rotation, Panning, Zooming [S3, unofficial].
*   **Animation Duration:** Short, limited to interaction boundaries [S1, unofficial][S3, unofficial].
*   **Rendering Styles:** DVR, MIP, Radial Opacity [S1, unofficial].

### Edge Cases and Pitfalls
*   **Distraction:** Excessively animated scenes distract user attention and lower effectiveness [S1, unofficial]. Mitigated by restricting animation to interaction boundaries [S1, unofficial][S3, unofficial].
*   **Pre-defined Regions:** Unlike other methods, this framework does not require pre-selected regions, avoiding the pitfall of missing unanticipated features [S3, unofficial].
*   **Continuous Animation:** Unlike Woodring and Shen [WS07], this method avoids the pitfall of continuous, potentially irrelevant animation by tying it to user input [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class DynamicFocusContextFramework:
    def __init__(self, volume_data, transfer_function):
        self.volume_data = volume_data
        self.transfer_function = transfer_function
        self.animation_state = None
        self.last_interaction_time = 0.0
        self.animation_active = False
        self.animation_duration = 1.0  # seconds, typical value [G]
        self.animation_start_time = 0.0
        self.rays = []  # Precomputed rays for rendering [G]

    def process_input(self, interaction_type, mouse_pos, button_state, current_time):
        """
        Step 1: Interaction Module
        Processes user input and prepares data for engagement estimation.
        """
        if interaction_type in ['rotation', 'panning']:
            interaction_params = self._trackball_transform(interaction_type, mouse_pos, button_state)
        elif interaction_type == 'zooming':
            interaction_params = self._zoom_transform(mouse_pos, button_state)
        else:
            interaction_params = None

        engagement_info = self.engage(interaction_type, interaction_params, current_time)

        if interaction_type is not None:
            self._start_animation(current_time)
        elif self.animation_active and (current_time - self.last_interaction_time) > 0.1:
            pass

        return engagement_info

    def _trackball_transform(self, interaction_type, mouse_pos, button_state):
        """
        Simulates trackball interaction [S3, unofficial].
        Returns rotation/panning parameters.
        """
        # Map mouse position to sphere surface and compute rotation matrix [G]
        return {'type': interaction_type, 'params': {}}

    def _zoom_transform(self, mouse_pos, button_state):
        """
        Zooming transformation [S3, unofficial].
        Modifies model-view matrix to move region of interest closer to center.
        """
        return {'type': 'zooming', 'params': {'mouse_pos': mouse_pos}}

    def engage(self, interaction_type, interaction_params, current_time):
        """
        Step 2: Engagement Estimation Module
        Evaluates interaction to predict region of interest [S3, unofficial].
        """
        focus_region = self._determine_focus(interaction_type, interaction_params)
        return {
            'engagement_type': interaction_type,
            'focus_region': focus_region,
            'speed': self._calculate_speed(interaction_params),
            'duration': current_time - self.last_interaction_time
        }

    def _determine_focus(self, interaction_type, params):
        """
        Anticipates focus region without pre-defined regions [S3, unofficial].
        """
        if interaction_type == 'zooming':
            return {'center': params['mouse_pos'], 'radius': 0.1}
        return {'center': (0, 0, 0), 'radius': 0.5}

    def _start_animation(self, current_time):
        """
        Step 3: Animation Module
        Starts animation only at beginning/end of interaction [S1, unofficial][S3, unofficial].
        """
        self.animation_active = True
        self.animation_start_time = current_time
        self.last_interaction_time = current_time

    def get_animation_state(self, current_time):
        """
        Computes style parameters for each voxel over time [S3, unofficial].
        """
        if not self.animation_active:
            return None
        elapsed = current_time - self.animation_start_time
        if elapsed > self.animation_duration:
            self.animation_active = False
            return None
        t_norm = elapsed / self.animation_duration
        return {
            'flags': {'cut_away': False, 'halo': True},
            'factors': {
                'mip_weight': self._compute_mip_weight(t_norm),
                'opacity_factor': self._compute_opacity_factor(t_norm)
            },
            'time': t_norm
        }

    def _compute_mip_weight(self, t_norm):
        """
        Interpolation between DVR and MIP [S1, unofficial].
        """
        return t_norm

    def _compute_opacity_factor(self, t_norm):
        """
        Radial opacity change [S1, unofficial].
        """
        return 1.0 - 0.5 * t_norm

    def render(self, camera_matrix, current_time):
        """
        Step 4: Rendering Module
        Uses style parameters to determine final appearance [S3, unofficial].
        """
        anim_state = self.get_animation_state(current_time)
        results = []
        for ray in self.rays:
            color = (0.0, 0.0, 0.0, 0.0)
            for voxel in ray.voxels:
                style = self._apply_style(voxel, anim_state) if anim_state else self._static_style(voxel)
                color = self._composite(color, style)
            results.append(color)
        return results

    def _apply_style(self, voxel, anim_state):
        """
        Applies flags and factors from animation state [S3, unofficial].
        """
        factors = anim_state['factors']
        return {
            'color': voxel.color,
            'opacity': voxel.opacity * factors['opacity_factor'],
            'mip_weight': factors['mip_weight']
        }

    def _static_style(self, voxel):
        """
        Default rendering style when no animation is active [G].
        """
        return {'color': voxel.color, 'opacity': voxel.opacity, 'mip_weight': 0.0}

    def _composite(self, color, style):
        """
        Standard volume rendering compositing [G].
        """
        return color + style['color'] * style['opacity'] * (1.0 - color['alpha'])
```

## Operating characteristics
*   **Time Complexity:** The engagement estimation is $O(1)$ per interaction event, as it evaluates simple statistics (speed, duration) [S3, unofficial]. The animation module computes style parameters per voxel or per frame, which is $O(N)$ where $N$ is the number of voxels or samples, consistent with standard volume rendering [S3, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the volume data and the animation state structure, which is minimal compared to the volume data itself [S3, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:**
    *   Guides user exploration without pre-defined regions [S3, unofficial].
    *   Non-obtrusive: animations only during interaction, avoiding distraction [S1, unofficial][S3, unofficial].
    *   Adapts to user intent via engagement estimation [S3, unofficial].
*   **Limitations:**
    *   Relies on heuristics for engagement estimation, which may not always align with user intent [S3, unofficial].
    *   Requires careful tuning of animation parameters (duration, speed) to avoid distraction [S1, unofficial].
*   **When to use:** When exploring complex volume data where the user's region of interest is unknown and dynamic, and when continuous animation is too distracting [S1, unofficial][S3, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The Dynamic Focus+Context Framework was proposed by Sikachev, Rautek, Bruckner, and Gröller in 2010 [S1, unofficial][S3, unofficial]. It builds on earlier work in focus+context visualization, such as Woodring and Shen [WS07] (continuous animation) and Carpendale et al. [CSC*96] (distortion), but adapts these concepts to 3D volume rendering with a focus on interaction semantics [S1, unofficial][S2, unofficial][S3, unofficial]. The framework was implemented and evaluated in the context of volume visualization, demonstrating its utility in enhancing user interaction without pre-defined regions [S2, unofficial][S3, unofficial].

## Sources
[S1] Dynamic Focus + Context for Volume Rendering, https://doi.org/10.2312/pe/vmv/vmv10/331-338, fetched 2026-10-26 (unofficial)
[S2] (PDF) Dynamic Focus+Context for Volume Rendering - ResearchGate, https://www.researchgate.net/publication/220839241_Dynamic_FocusContext_for_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S3] PDF Dynamic Focus+Contextfor Volume Rendering - GitHub Pages, https://sbruckner.github.io/assets/pdf/Sikachev-2010-DFC.pdf, fetched 2026-10-27 (unofficial)
