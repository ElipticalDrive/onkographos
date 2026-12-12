# Half-Angle Slicing with Odd-Even Merge Sort

Also called: Half angle slicing technique

## Overview
Half-angle slicing with odd-even merge sort is a GPU-based volume rendering technique for particle systems that sorts particles along a view-dependent axis (the half-angle between light and view) to correctly handle transparency and shadows [S1, unofficial]. It differs from standard front-to-back or back-to-front splatting by dynamically aligning the sorting axis with the light direction, enabling efficient single-pass opacity accumulation in a light-space texture for shadow casting [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** Particle positions, velocities, lifetimes, and spawn data; camera view and projection matrices; light view and projection matrices; time delta [S1, unofficial].
*   **Outputs:** Final composited image with shadows; accumulated opacity texture for shadow casting [S1, unofficial].

### Data Structures
The implementation relies on several Framebuffer Objects (FBOs) and textures stored in GPU memory [S1, unofficial].
1.  **Simulation FBOs (Ping-Pong):** Two FBOs (`mSimulationFbo[0]` and `mSimulationFbo[1]`) of size `PARTICLES` × `PARTICLES` (256×256), internal format `GL_RGBA32F`, data type `GL_FLOAT`, no depth buffer [S1, unofficial].
2.  **Particle Data Texture:** A texture of size `PARTICLES` × `PARTICLES` (256×256) containing `vec4` data (position.x, position.y, position.z, lifetime/spawn data), format `GL_RGBA32F` [S1, unofficial].
3.  **Opacity FBO:** One FBO of size `OPACITY_TEXTURE_RESOLUTION` × `OPACITY_TEXTURE_RESOLUTION` (1024×1024), internal format `GL_RGBA`, data type `GL_UNSIGNED_BYTE`, no depth buffer [S1, unofficial].
4.  **Spawn Data Texture:** Used during simulation to inject new particles, bound to texture unit 1 [S1, unofficial].

### Parameters
*   `PARTICLES`: Square root of total particle count. Value: 256 [S1, unofficial].
*   `mMaxParticleCount`: Total particles = `PARTICLES` × `PARTICLES` = 65,536 [S1, unofficial].
*   `SLICES`: Number of depth slices for rendering. Value: 128 [S1, unofficial].
*   `OPACITY_TEXTURE_RESOLUTION`: Resolution of the opacity FBO. Value: 1024 [S1, unofficial].
*   `BASE_LIFETIME` / `PRESIMULATION_DELTA_TIME`: Used to determine pre-simulation frames on the first frame [S1, unofficial].

### Algorithm Steps
1.  **Half-Vector Calculation:** Determine the sorting axis based on the angle between the view direction ($V$) and the light view direction ($L$) [S1, unofficial]. Calculate dot product: $d = \text{dot}(V, L)$ [S1, unofficial]. If $d > 0.0$, set $H = \text{normalize}(L + V)$ and $mFlipped = \text{false}$; else set $H = \text{normalize}(L - V)$ and $mFlipped = \text{true}$ [S1, unofficial].
2.  **Particle Simulation:** Bind the previous frame's position texture (`mSimulationFbo[1 - mCurrent]`) to unit 0 and spawn data texture to unit 1 [S1, unofficial]. Execute the simulation shader for 1 frame per render frame (or `BASE_LIFETIME/PRESIMULATION_DELTA_TIME` frames on the first frame) [S1, unofficial].
3.  **Odd-Even Merge Sort:** Sort particles along the half-vector axis $H$ using a parallel odd-even merge sort implemented on the GPU via fragment shaders and FBO ping-ponging [S1, unofficial]. Total sort steps: $mTotalSortSteps = \frac{\log_2(mMaxParticleCount) \times (\log_2(mMaxParticleCount) + 1)}{2}$ [S1, unofficial]. Loop $mTotalSortSteps$ times: swap read/write FBOs (`mCurrent = 1 - mCurrent`) [S1, unofficial]. Decrement `mSortPass`; if `mSortPass < 0`, increment `mSortStage` and set `mSortPass = mSortStage` [S1, unofficial]. Bind the source texture to unit 0 [S1, unofficial]. Pass `uPass = float(1 << mSortPass)` and `uStage = float(1 << mSortStage)` to the sort shader [S1, unofficial]. The shader compares particles at indices $i$ and $i + uPass$ along axis $H$ and swaps them if out of order [G]. Decrement `mSortStepsLeft`; if it reaches 0, reset counters [S1, unofficial].
4.  **Rendering Slices:** Loop $i$ from 0 to $SLICES - 1$ [S1, unofficial]. Determine particle range: `start_index = i * (mMaxParticleCount / SLICES)`, `count = mMaxParticleCount / SLICES` [S1, unofficial].
    *   **View Pass:** Set matrices to camera [S1, unofficial]. Bind opacity texture to unit 1 [S1, unofficial]. Set blend mode to `GL_ONE_MINUS_DST_ALPHA`, `GL_ONE` if $mFlipped$ is true, else `GL_ONE`, `GL_ONE_MINUS_SRC_ALPHA` [S1, unofficial]. Draw the current slice of particles [S1, unofficial].
    *   **Opacity Pass (Light View):** Bind the opacity FBO [S1, unofficial]. Set matrices to light camera [S1, unofficial]. Draw the same particle slice with blend mode `GL_ONE`, `GL_ONE_MINUS_SRC_ALPHA` to accumulate opacity into the opacity texture [S1, unofficial].
    *   **Final Composite:** Draw the floor and fullscreen quad using the accumulated opacity texture (bound to unit 2) and light view projection matrix, with blend mode `GL_ONE_MINUS_DST_ALPHA`, `GL_ONE` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants [S1, unofficial]
PARTICLES = 256
MAX_PARTICLES = PARTICLES * PARTICLES  # 65536
SLICES = 128
OPACITY_RES = 1024

# Data structures [S1, unofficial]
sim_fbo = [None, None]
for i in range(2):
    sim_fbo[i] = {"width": PARTICLES, "height": PARTICLES, "format": "RGBA32F", "data": None}
opacity_fbo = {"width": OPACITY_RES, "height": OPACITY_RES, "format": "RGBA", "data": None}
particle_texture = {"width": PARTICLES, "height": PARTICLES, "format": "RGBA32F", "data": None}

# State [S1, unofficial]
current_fbo_idx = 0
mFlipped = False
mSortStage = 0
mSortPass = 0
mSortStepsLeft = 1

def calculate_half_vector(view_direction, light_view_direction):
    dot_val = dot(view_direction, light_view_direction)
    if dot_val > 0.0:
        half_vec = normalize(light_view_direction + view_direction)
        mFlipped = False
    else:
        half_vec = normalize(light_view_direction - view_direction)
        mFlipped = True
    return half_vec, mFlipped

def simulation_step(dt, time, is_first_frame):
    # Bind sim_fbo[1 - current_fbo_idx] to unit 0, spawn texture to unit 1 [S1, unofficial]
    # Execute simulation shader for 1 frame (or BASE_LIFETIME/PRESIMULATION_DELTA_TIME on first frame) [S1, unofficial]
    nonlocal current_fbo_idx
    current_fbo_idx = 1 - current_fbo_idx

def odd_even_merge_sort_step():
    nonlocal mSortStage, mSortPass, mSortStepsLeft, current_fbo_idx
    current_fbo_idx = 1 - current_fbo_idx  # Swap read/write FBOs [S1, unofficial]
    # Bind source texture (current sorted state) to unit 0 [S1, unofficial]
    uPass = 1 << mSortPass
    uStage = 1 << mSortStage
    # Execute sort shader: compares particles at indices i and i + uPass along half-vector [G]
    mSortPass -= 1
    if mSortPass < 0:
        mSortStage += 1
        mSortPass = mSortStage
    mSortStepsLeft -= 1
    if mSortStepsLeft == 0:
        # Reset counters for next stage (exact logic not given in sources) [G]
        pass

def render_slices(view_matrix, proj_matrix, light_view_matrix, light_proj_matrix):
    half_vec, mFlipped = calculate_half_vector(view_matrix, light_view_matrix)
    opacity_fbo["data"] = clear(opacity_fbo["data"])  # Clear FBO [G]
    particles_per_slice = MAX_PARTICLES // SLICES

    for i in range(SLICES):
        start_idx = i * particles_per_slice
        count = particles_per_slice

        # View Pass [S1, unofficial]
        # Set camera matrices to view_matrix, proj_matrix [G]
        # Bind opacity texture to unit 1 [S1, unofficial]
        if mFlipped:
            # Set blend mode to GL_ONE, GL_ONE_MINUS_SRC_ALPHA [S1, unofficial]
            pass
        else:
            # Set blend mode to GL_ONE_MINUS_DST_ALPHA, GL_ONE [S1, unofficial]
            pass
        # Draw the current slice of particles [S1, unofficial]

        # Opacity Pass (Light View) [S1, unofficial]
        # Bind the opacity FBO [S1, unofficial]
        # Set camera matrices to light_view_matrix, light_proj_matrix [G]
        # Set blend mode to GL_ONE, GL_ONE_MINUS_SRC_ALPHA [S1, unofficial]
        # Draw the same particle slice to accumulate opacity into the opacity texture [S1, unofficial]

    # Final Composite [S1, unofficial]
    # Bind default framebuffer [G]
    # Set camera matrices to light_view_matrix, light_proj_matrix [G]
    # Bind accumulated opacity texture (bound to unit 2) [S1, unofficial]
    # Set blend mode to GL_ONE_MINUS_DST_ALPHA, GL_ONE [S1, unofficial]
    # Draw the floor and fullscreen quad [S1, unofficial]

# Helper definitions (standard GPU operations) [G]
def clear(data): return [0.0] * len(data)
```

## Subtopics

### Multiple Scattering Phase Function Lighting Approximation
This variant extends the half-angle slicing technique to handle the gradual angular spreading of light during multiple scattering events, which is essential for capturing fine angularly dependent effects with large forward-scattering particles [S2]. It models the angular dispersion of light experiencing its first few scattering events for efficient single-pass rendering [S2]. A key implementation pitfall is the presence of the radiance term $L_\lambda$ on both sides of the governing equation (Equation 7 in the source), requiring approximation by separating intensity and distribution [S2].

## Operating characteristics
*   **Time Complexity:** The sorting phase dominates the computational cost. The odd-even merge sort requires $mTotalSortSteps = \frac{\log_2(mMaxParticleCount) \times (\log_2(mMaxParticleCount) + 1)}{2}$ steps for $N$ particles, where $N = 65,536$ [S1, unofficial]. With $N=65536$, $\log_2 N = 16$, so total steps = 136 [S1, unofficial]. Each step involves a full texture read/write pass via FBO ping-ponging [S1, unofficial]. The rendering phase involves $SLICES$ (128) draw calls for the view pass and 128 for the opacity pass, plus 1 composite pass [S1, unofficial].
*   **Memory Complexity:** Requires storage for two simulation FBOs ($256 \times 256 \times 4 \times 4$ bytes $\approx 512$ KB each), one opacity FBO ($1024 \times 1024 \times 4$ bytes $\approx 4$ MB), and particle textures [S1, unofficial].
*   **Performance:** The method is designed for GPU efficiency, leveraging parallel sorting and texture-based particle representation [S1, unofficial]. Performance scales with the number of particles (sorting cost) and the number of slices (rendering cost) [S1, unofficial].
*   **Strengths:** Correctly handles transparency and shadows for large particle counts in a single pass per frame (after sorting) [S1, unofficial].
*   **Limitations:** Sorting is view-dependent and must be recomputed every frame if the camera or light moves [S1, unofficial]. The fixed grid resolution for particle storage (`PARTICLES`) limits the maximum number of particles to a square number [S1, unofficial].
*   **When to use:** Real-time rendering of particle systems where shadows and transparency are required, and the particle count is moderate to high (up to 65k in this implementation) [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The half-angle slicing technique was originally described by Kniss et al. [KPHE02] for volume rendering [G]. The specific implementation using GPU-based odd-even merge sort and ping-pong FBOs for particle systems is detailed in an unofficial GitHub repository [S1, unofficial], which ports a WebGL implementation by David Li and is based on a NVIDIA article about smoke particles [S1, unofficial]. The technique has been extended to handle multiple scattering in atmospheric phenomena, as described by Riley et al. [S2].

## Sources
[S1] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
[S2] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
