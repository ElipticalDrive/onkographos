# Time-Dependent Animation
Also called: Temporal Visualization, Time Animation Update, VCR-like Controls

## Overview
Time-Dependent Animation visualizes temporal development by concatenating all time steps of a variable into a single file and playing them back with VCR-like controls [S2, unofficial]. It differs from static rendering by enabling start/stop, stepping, speed adjustment, and direct time-step selection during playback [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sequence of $N$ volumetric data sets (time steps), each with dimensions $D_x \times D_y \times D_z$.
- Output: A rendered image sequence or real-time video stream representing the animation.

**Data Structures:**
The core data structure is a single concatenated file containing all time steps [S2, unofficial]. To fit available memory, the data sets are pre-processed to resample them to smaller sizes [S2, unofficial].

**Parameters:**
- `animation_duration`: Total duration of the animation loop in seconds.
- `dt`: Time step interval in seconds.
- `render_settings.time`: Current normalized time position in $[0, 1)$.

**Steps:**
1. **Pre-processing**: Resample all time steps to smaller sizes to fit available memory, then concatenate all time steps into a single file on disk [S2, unofficial].
2. **Initialization**: Load the concatenated data into GPU texture memory. Initialize `render_settings.time` to 0 [G].
3. **Animation Loop**:
   - If playing is true and `volumes[0].volume.timesteps > 1`:
     - Add `dt.as_secs_f32() / animation_duration.as_secs_f32()` to `render_settings.time` [S1, unofficial].
     - Apply `fract()` to `render_settings.time` to wrap it to $[0, 1)$ [S1, unofficial].
   - Use `render_settings.time` to select the appropriate time step from the concatenated data for ray casting [G].
4. **User Controls**: Provide VCR-like controls on the interface to start/stop animation, single step forward/backward, set playback speed, and select specific time steps [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_animation(render_settings, dt, animation_duration, is_playing, num_timesteps):
    if is_playing and num_timesteps > 1:
        render_settings.time += dt / animation_duration
        render_settings.time %= 1.0
```

**Edge Cases and Pitfalls:**
- Memory constraints: Large data sets must be resampled to fit into texture memory [S2, unofficial].
- Boundary conditions: Time wraps to $[0, 1)$ via modulo, requiring the renderer to map the normalized value back to the discrete time-step index [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Proportional to the total size of all concatenated time steps, constrained by available texture memory [S2, unofficial].
- **Strengths**: Enables direct comparison of multiple data sets side-by-side and temporal analysis [S2, unofficial].
- **Limitations**: Limited by available memory for storing all time steps; performance depends on resolution and ray-casting efficiency [G].

## Background
This technique was demonstrated in the IEEE Visualization 2004 Contest, where the Cave software suite was used to explore volume data sets [S2, unofficial]. The method was implemented using the Virvo software suite's VConv tool to merge channels and time steps into a single data file [S2, unofficial]. It was tested on an nVidia 3000G graphics card with data sets such as CLOUDf at resolutions of $128 \times 128 \times 100$ and $500 \times 500 \times 100$ voxels [S2, unofficial].

## Sources
[S1] jonathonb21/volume4d-viewer, https://github.com/jonathonb21/volume4d-viewer, fetched 2026-10-26 (unofficial)
[S2] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://web.eng.ucsd.edu/~jschulze/projects/vis04-contest/, fetched 2026-10-28 (unofficial)
