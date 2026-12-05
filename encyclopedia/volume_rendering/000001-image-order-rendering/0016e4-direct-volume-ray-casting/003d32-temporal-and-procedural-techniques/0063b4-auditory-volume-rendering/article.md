# Auditory Volume Rendering

Also called: Auditory transfer function rendering, HyperVolume model, Visual-Auditory Volume Rendering, Visual-audio rendering, Visual-auditory analysis

## Overview
Auditory Volume Rendering (AVR) extends conventional direct volume ray casting by computing acoustic properties alongside optical properties using the same ray-based propagation procedure [S1]. It addresses visual perception limitations—specifically the difficulty in detecting small, dynamic changes in scalar fields or subtle symmetry breaks—by providing auditory feedback, leveraging the human ear's high sensitivity to small variations in frequency and timing [S1]. Unlike standard volume rendering which outputs only color, AVR outputs a synchronized visual image and a time-dependent sound stream, treating the scalar field as an object with both optical and auditory attributes [S1].

## How it works
The method operates on the **HyperVolume (HV)** model, which defines an object $O$ as a tuple $(G, A_o, A_s)$, where $G$ is the geometry derived from a scalar field $f(X)$, $A_o$ represents optical attributes, and $A_s$ represents auditory attributes $S_s(X)$ [S1]. The rendering process follows the standard Direct Volume Ray Casting pipeline but diverges in the compositing step by integrating a time-dependent acoustic emission-absorption model [S1].

### Inputs and Outputs
*   **Input:** A scalar field $f(X)$ defined over a spatial domain [S1].
*   **Output:** A visual image (pixel colors) and an auditory stream (sampled sound wave) generated per ray or per frame [S1].

### Data Structures
1.  **Scalar Field:** A 3D grid of values $f(X)$ [S1].
2.  **MIDI Field ($MIDI_n$):** A derived field storing the mapped MIDI key number for each voxel, calculated from $f(X)$ [S1].
3.  **Ray Buffer:** A sampled buffer storing the distance $d$ and amplitude contributions of modes intersected by the ray [S1].

### Parameters
*   **$N$:** The maximum degree number in the selected musical scale range. Typical value: C major scale up to two octaves [S1].
*   **Frequency Range:** Auditory perception is most efficient at 1000–4000 Hz [S1].
*   **Scale Structure:** Major scale intervals (Tone-Tone-Semitone-Tone-Tone-Tone-Semitone) [S1].

### Numbered Steps

1.  **Ray Casting:** Cast rays from the camera into the volume. For each ray, sample volume elements along the path [S1].
2.  **Scalar to Scale Degree Mapping:** For each sampled point $X$ with scalar value $f(X)$, calculate the scale degree $n_i$ within the range $[0, N]$ [S1]:
    $$ n_i = \frac{f(X) - f_{min}}{f_{max} - f_{min}} \times N $$
    Values outside the domain $[f_{min}, f_{max}]$ are mapped to the tonic (first degree) to help listeners distinguish musical degrees [S1].
3.  **Scale Degree to MIDI Key Mapping:** Map the calculated scale degree $n_i$ to a specific MIDI key number ($MIDI_n$) using the structure of the major scale (intervals: T, T, S, T, T, T, S) [S1].
4.  **MIDI Key to Frequency Conversion:** Convert the MIDI key to a frequency $\omega$ using the standard equation:
    $$ \omega = 440 \times 2^{\frac{MIDI_n - 69}{12}} $$
    [S1].
5.  **Acoustic Ray Marching (Distance-Dependent Equation):** As the ray travels, it intersects modes. The final sound wave is a sum of waves generated along the path. For a ray passing distance $d$, the intensity $I(d)$ is calculated as [S1]:
    $$ I(d) = \sum_{i=0}^{N} A_i \times M_i \times \begin{cases} 0 & \text{if } D_i - d \le 0 \\ e^{dur_i \times (D_i - d)} & \text{otherwise} \end{cases} $$
    Where:
    *   $D_i$ is the distance at which mode $i$ is activated/intersected [S1].
    *   $A_i$ is the amplitude of mode $i$.
    *   $M_i$ is the mode strength.
    *   $dur_i$ is the mode duration, computed as the difference in $D_i$ of the current mode and $D_k$ of the subsequent mode [S1].
    *   $d$ is proportional to the time parameter of the spreading wave impulse [S1].
6.  **Optical Compositing:** Compute the optical intensity $I(D)$ using the standard front-to-back compositing equation [S1]:
    $$ I(D) = I_0 e^{-\int_{s_0}^D \tau(t) dt} + \int_{s_0}^D q(s) e^{-\int_{s}^D \tau(t) dt} ds $$
    Where $I_0$ is entry intensity, $q(s)$ is emission, and $\tau(t)$ is attenuation [S1].
7.  **Spatialization (Optional):** Apply a pre-computed Head-Related Transfer Function (HRTF) to convolve the generated sounds for left and right ears, using the Head-Related Impulse Response (HRIR) in the frequency domain [S1].
8.  **Interactive Musical Queries (Optional):** For analysis, users can define "musical queries" as sequences of MIDI key numbers. The system searches the scalar field for areas matching the pitch pattern defined by $MIDI_n$ to highlight regions of interest [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def intersect_box(origin, direction, bounds):
    """Standard slab method for ray-box intersection [G]."""
    t_min = float('-inf')
    t_max = float('inf')
    for axis in range(3):
        if direction[axis] == 0:
            if origin[axis] < bounds[axis] or origin[axis] > bounds[axis + 3]:
                return float('inf'), float('-inf')
        else:
            t1 = (bounds[axis] - origin[axis]) / direction[axis]
            t2 = (bounds[axis + 3] - origin[axis]) / direction[axis]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    if t_min > t_max: return float('inf'), float('-inf')
    return t_min, t_max

def degree_to_midi(degree, N):
    """Maps a continuous scale degree [0, N] to a MIDI key using a major scale structure [S1]."""
    # Major scale intervals in semitones: T=2, S=1 -> [2, 2, 1, 2, 2, 2, 1]
    # Assuming N corresponds to the number of semitones in the chosen range.
    scale_steps = [0, 2, 4, 5, 7, 9, 11]
    octaves = int(degree / 12)
    semitone = int(degree) % 12
    # Snap to closest major scale note
    closest = min(scale_steps, key=lambda x: abs(x - semitone))
    return 60 + octaves * 12 + closest

def render_auditory_volume(scalar_field, ray_origin, ray_direction, f_min, f_max, N, step_size):
    # 1. Ray-box intersection to determine entry and exit parameters [G]
    t_near, t_far = intersect_box(ray_origin, ray_direction, scalar_field.bounds)
    if t_near > t_far:
        return [], [0.0, 0.0, 0.0]

    # 2. Initialize optical accumulators [G]
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0

    # 3. Initialize auditory event buffer
    auditory_events = []

    t = t_near
    while t <= t_far:
        # Sample scalar field
        pos = ray_origin + ray_direction * t
        f_val = scalar_field.sample(pos)

        # Optical transfer function (simplified placeholder for demonstration) [G]
        alpha = 0.5
        color = [0.8, 0.2, 0.1]

        # Front-to-back compositing
        contrib = alpha * (1.0 - acc_opacity)
        acc_color = [acc_color[k] + color[k] * contrib for k in range(3)]
        acc_opacity += contrib

        # Auditory mapping
        # Step 1: Scale degree calculation
        if f_val < f_min or f_val > f_max:
            n_i = 0.0  # Map outside domain to tonic
        else:
            n_i = ((f_val - f_min) / (f_max - f_min)) * N

        # Step 2: Scale degree to MIDI key
        midi_key = degree_to_midi(n_i, N)

        # Step 3: MIDI key to frequency
        freq = 440.0 * (2.0 ** ((midi_key - 69) / 12.0))

        # Step 4: Store event with distance D_i
        auditory_events.append((t, 1.0, freq))

        t += step_size

    # 5. Distance-dependent sound synthesis [S1]
    # I(d) = sum(A_i * M_i * exp(dur_i * (D_i - d))) for D_i > d
    sound_output = []
    dur_i = step_size
    for d in range(0, int(t_far) + 1):
        intensity = 0.0
        for D_i, A_i, freq_i in auditory_events:
            if D_i > d:
                intensity += A_i * freq_i * math.exp(dur_i * (D_i - d))
        sound_output.append(intensity)

    return sound_output, acc_color
```

### Edge Cases and Pitfalls
*   **Sampling Resolution:** Small resolution may miss important features, leading to inaccurate auditory representation [S1].
*   **User Skill:** The method requires auditory skills from the user; it is difficult for untrained researchers to interpret the musical intervals [S1].
*   **Domain Boundaries:** Values outside the scalar field domain must be mapped to the tonic to prevent undefined musical degrees [S1].
*   **Computational Cost:** The method is computationally expensive due to the light transfer based optical model and the sound production resulting from initial impulse propagation [S1].

## Operating characteristics
*   **Performance:** The method is computationally expensive compared to standard volume rendering due to the dual optical/acoustic processing and time-dependent sound propagation modeling [S1].
*   **Strengths:** Effective for detecting small changes in symmetry and vortex geometry that are hard to see visually; allows for background monitoring; complements visual analysis [S1].
*   **Limitations:** Requires user auditory training; limited by sampling resolution; computationally intensive [S1].
*   **When to Use:** When analyzing dynamic scalar fields for small local changes (e.g., superconductor fields) where visual fatigue or color perception limits are a bottleneck [S1].
*   **When Not to Use:** For users without auditory training or when real-time performance is critical and hardware is limited [S1].

## Background
Auditory Volume Rendering was presented at The 25th International Conference on Auditory Display (ICAD 2019) in June 2019 [S1]. It builds on the concept of data sonification and the similarities between light and sound propagation models [S1]. The HyperVolume model was introduced to represent objects with both optical and auditory properties [S1]. The technique was demonstrated using a case study of superconductor field analysis, specifically looking at Abrikosov vortices [S1]. Implementation was done using C++/Python with VTK, OpenAL, and OpenCV [S1].

## Sources

[S1] Visual-auditory Volume Rendering of Scalar Fields, https://doi.org/10.21785/icad2019.004, fetched 2026-10-26
