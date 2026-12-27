# Auditory Volume Rendering

Also called: Auditory transfer function rendering, HyperVolume model, Visual-Auditory Volume Rendering, Visual-audio rendering, Visual-auditory analysis

## Overview
Auditory Volume Rendering extends conventional direct volume ray casting by computing acoustic properties alongside optical properties using a unified ray-based propagation procedure [S1]. It addresses the limitations of visual perception in detecting small, dynamic changes in scalar fields by providing auditory feedback, leveraging the human ear's superior sensitivity to small frequency variations compared to color perception [S1]. Unlike pure visual rendering, it treats the scalar field as a "HyperVolume" object with both optical and auditory attributes, mapping scalar values to musical parameters (pitch, duration) via a time-dependent acoustic emission-absorption model [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $f(\mathbf{X})$ defined over a 3D domain, camera position, and viewing direction [S1].
*   **Output:** A visual image (RGB) and an auditory stream (time-varying sound wave) synchronized with the ray-casting process [S1].

**Data Structures:**
The method relies on the **HyperVolume (HV)** model, which defines an object $O$ as a tuple:
$$ O = (G, A_o, A_s) = (f(\mathbf{X}), S_o(\mathbf{X}), S_s(\mathbf{X})) $$
where:
*   $G$ is the geometry derived from the scalar field $f(\mathbf{X})$ [S1].
*   $A_o$ represents optical attributes (color, opacity) [S1].
*   $A_s$ represents auditory attributes (pitch, amplitude, duration) [S1].

The auditory attributes are managed via a **MIDI field** $MIDIn$, which stores the mapped musical key for each point in the scalar field [S1].

**Parameters:**
*   $N_{\text{scale}}$: The maximum degree number in the selected musical scale range. Typical value: C major scale up to two octaves [S1].
*   Frequency range: 1000–4000 Hz is cited as the most perceptionally efficient range for tracking small variations [S1].
*   Loudness range: 0–160 dB [S1].

**Algorithm Steps:**

1.  **Ray Casting:** Cast rays from the camera into the volume [S1].
2.  **Scalar to Scale Degree Mapping:** For each sample point $\mathbf{X}$ with scalar value $f(\mathbf{X})$, calculate the scale degree $n_i$ within the range $[0, N_{\text{scale}}]$:
    $$ n_i = \frac{f(\mathbf{X}) - f_{min}}{f_{max} - f_{min}} \times N_{\text{scale}} $$
    Values outside the domain $[f_{min}, f_{max}]$ are mapped to the tonic (first degree) to help listeners distinguish musical degrees [S1].
3.  **Scale Degree to MIDI Key Mapping:** Map the scale degree $n_i$ to a specific MIDI key $MIDIn$ based on the structure of the major scale (intervals: Tone-Tone-Semitone-Tone-Tone-Tone-Semitone) [S1].
4.  **MIDI Key to Frequency Conversion:** Convert the MIDI key to a frequency $w$ using the standard equation:
    $$ w = 440 \times 2^{\frac{MIDIn - 69}{12}} $$
    [S1].
5.  **Acoustic Propagation (Ray Marching):** Perform ray-marching through the scalar field [S1]. For each step, determine the distance $d$ passed by the ray [S1]. The sound wave is modeled as a sum of modes activated by the ray [S1]. The intensity $I(d)$ of the sound wave at distance $d$ is calculated as:
    $$ I(d) = \sum_{i=0}^{M} A_i \times M_i \times \begin{cases} e^{-dur_i \times (D_i - d)} & \text{if } D_i - d > 0 \\ 0 & \text{otherwise} \end{cases} $$
    where:
    *   $M$ is the total number of modes intersected by the ray [S1].
    *   $A_i$ is the amplitude of mode $i$ [G].
    *   $M_i$ is the magnitude or weight of mode $i$ [G].
    *   $D_i$ is the distance along the ray where mode $i$ is activated (intersects the ray) [G].
    *   $dur_i$ is the duration of mode $i$, computed as the difference between the activation distance of the current mode and the next activated mode along the ray [G].
    *   $d$ is the current distance passed by the ray, proportional to the time parameter of the spreading wave impulse [S1].
6.  **Visual Compositing:** Simultaneously, compute the optical contribution using the standard front-to-back compositing scheme for the visual rendering equation:
    $$ I(D) = I_0 e^{-\int_{s_0}^D \tau(t) dt} + \int_{s_0}^D q(s) e^{-\int_{s}^D \tau(t) dt} ds $$
    where $I(D)$ is light intensity at exit point $D$, $I_0$ is entry intensity, $q(s)$ is emission, and $\tau(t)$ is attenuation [S1].
7.  **Spatialization (Optional):** Apply a pre-computed Head-related Transfer Function (HRTF) to convolve the generated sounds for left and right ears, using the Head-related Impulse Response (HRIR) coefficients in the frequency domain [S1].

**Interactive Musical Queries:**
Users can define "musical queries" as sequences of notes (MIDI keys) to search for specific patterns in the scalar field [S1]. By neglecting all MIDI message components except the key number, the system searches for areas in the scalar field that demonstrate the same pitch pattern, allowing for quick identification of regions of interest [S1].

**Pitfalls and Edge Cases:**
*   **Resolution Limitations:** Small sampling resolution may miss important features [S1].
*   **User Skill:** The method requires auditory skills from the user; it can be difficult for untrained researchers [S1].
*   **Domain Boundaries:** Scalar values outside the defined range must be handled (mapped to tonic) to prevent undefined musical intervals [S1].
*   **Computational Cost:** The method is computationally expensive due to the light transfer based optical model and the sound production resulting from initial impulse propagation [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def major_scale_midi_mapping(scale_degree, start_midi_key):
    """
    Map a scale degree (0 to N) to a MIDI key using the Major Scale structure.
    Major Scale Intervals: Tone, Tone, Semitone, Tone, Tone, Tone, Semitone
    Interval steps in semitones: [2, 2, 1, 2, 2, 2, 1]
    """
    intervals = [2, 2, 1, 2, 2, 2, 1]
    octave = int(scale_degree) // 7
    position_in_scale = int(scale_degree) % 7
    offset = sum(intervals[:position_in_scale])
    return start_midi_key + (octave * 12) + offset

def render_auditory_volume(scalar_field, camera_origin, camera_direction, 
                           f_min, f_max, N_scale, start_midi_key=60, 
                           step_size=0.1, max_distance=10.0):
    """
    Perform Auditory Volume Rendering for a single ray.
    
    Args:
        scalar_field: Function f(X) returning scalar value at point X.
        camera_origin: 3D vector (x, y, z)
        camera_direction: 3D vector (x, y, z), normalized
        f_min: Minimum scalar value in the domain
        f_max: Maximum scalar value in the domain
        N_scale: Maximum degree number in the musical scale
        start_midi_key: MIDI key for the tonic (first degree)
        step_size: Distance between ray marching steps
        max_distance: Maximum ray length
        
    Returns:
        visual_color: RGB tuple
        audio_signal: List of intensity values over distance
    """
    # Normalize direction to ensure distance_traveled matches physical distance
    length = math.sqrt(sum(c*c for c in camera_direction))
    if length == 0:
        raise ValueError("Direction vector cannot be zero.")
    dir_norm = [c / length for c in camera_direction]
    
    num_steps = int(max_distance / step_size)
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    active_modes = []
    
    for step in range(num_steps):
        d = step * step_size
        current_pos = [camera_origin[i] + d * dir_norm[i] for i in range(3)]
        
        # 1. Sample scalar field
        scalar_val = scalar_field(current_pos)
        
        # 2. Map scalar to scale degree
        if scalar_val < f_min or scalar_val > f_max:
            scale_degree = 0.0  # Map outside domain to tonic
        else:
            scale_degree = ((scalar_val - f_min) / (f_max - f_min)) * N_scale
            
        # 3. Map scale degree to MIDI key
        midi_key = major_scale_midi_mapping(scale_degree, start_midi_key)
        
        # 4. Convert MIDI to Frequency
        frequency = 440.0 * (2.0 ** ((midi_key - 69) / 12.0))
        
        # 5. Store active mode
        active_modes.append({
            'dist': d,
            'midi': midi_key,
            'freq': frequency,
            'amp': 1.0,
            'mag': 1.0
        })
        
        # 6. Visual Compositing (Discrete Front-to-Back)
        alpha = 0.1
        color_sample = [0.5, 0.5, 0.5]
        
        # C_out = C_in + (1 - alpha_in) * C_sample * alpha_sample
        for c in range(3):
            accumulated_color[c] += (1.0 - accumulated_opacity) * color_sample[c] * alpha
        accumulated_opacity += alpha * (1.0 - accumulated_opacity)
        
    # 7. Generate Audio Signal from Active Modes
    audio_signal = [0.0] * num_steps
    
    for step in range(num_steps):
        d = step * step_size
        total_intensity = 0.0
        
        for mode in active_modes:
            D_i = mode['dist']
            # Acoustic formula: sound decays as distance from activation point increases
            if D_i > d:
                # Compute duration: difference between current mode's activation 
                # distance and the next activated mode's distance [G]
                next_dist = float('inf')
                for other_mode in active_modes:
                    if other_mode['dist'] > D_i and other_mode['dist'] < next_dist:
                        next_dist = other_mode['dist']
                
                dur_i = next_dist - D_i if next_dist != float('inf') else step_size
                if dur_i <= 0:
                    dur_i = step_size
                    
                # Apply acoustic intensity formula [S1]
                intensity = mode['amp'] * mode['mag'] * math.exp(-dur_i * (D_i - d))
                total_intensity += intensity
                
        audio_signal[step] = total_intensity
        
    return accumulated_color, audio_signal
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Performance:** Computationally expensive due to the light transfer based optical model and the sound produced as a result of initial impulse propagation [S1].
*   **Strengths:** Complementary to visual analysis for gaining insight into continuous scalar fields [S1].
*   **Limitations:** Requires auditory skills from the user; difficult for untrained researchers [S1]. Limited by sampling resolution; small resolution may miss important features [S1].
*   **When to Use:** Not given in the sources. [S1]
*   **When Not to Use:** Not given in the sources. [S1]

## Background
Auditory Volume Rendering was presented at The 25th International Conference on Auditory Display (ICAD 2019) in June 2019 [S1]. It builds on the concept of data sonification and the similarities between light and sound propagation models [S1]. The method utilizes libraries such as VTK, OpenAL, and OpenCV for implementation [S1].

## Sources
[S1] Visual-auditory Volume Rendering of Scalar Fields, https://doi.org/10.21785/icad2019.004, fetched 2026-10-26
