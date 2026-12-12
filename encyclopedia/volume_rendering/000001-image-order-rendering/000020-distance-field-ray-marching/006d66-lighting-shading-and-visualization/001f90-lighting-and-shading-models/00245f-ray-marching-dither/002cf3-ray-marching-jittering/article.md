# Ray Marching Jittering

Also called: Dithering Offset, Jittered Ray Marching, Randomized Step Size Ray Marching

## Overview
Ray marching jittering is a technique that adds random variation to ray marching step sizes or sample positions to counteract aliasing artifacts, specifically banding, in volume rendering [S2, unofficial][S4]. Unlike fixed stepping which causes clearly defined bands of intensity, jittering removes these artifacts while keeping features like god rays sharp and focused [S2, unofficial]. It builds on [Ray Marching Dither](3269-ray-marching-dither.md) by perturbing the march rather than just the UV coordinates, and differs from [Blue Noise Dithering](3945-blue-noise-dithering.md) by using simple random offsets rather than structured noise patterns [S2, unofficial][S4].

## How it works
**Inputs:** Ray origin $o$, direction $\omega$, volume data (extinction coefficient $\sigma_e$), fixed step size $\Delta$, dithering strength parameter $d$ (typically $1.0$), and a hash function $H$.
**Outputs:** Sampled points along the ray for integration.

**Data Structures:**
- Volume data: 3D grid storing $\sigma_e$, accessed via tri-linear interpolation [S4].
- Hash function: A deterministic pseudo-random number generator mapping 2D/3D coordinates to $[0, 1)$ [S1, unofficial].

**Steps:**
1. **Calculate Jitter Offset:** Compute a random offset based on the ray's position or texture coordinates.
   $$ \text{jitter} = \begin{cases} H(v_{\text{tex\_coord}}) \cdot \Delta \cdot d & \text{if } d > 0.0 \\ 0.0 & \text{otherwise} \end{cases} $$
   Where $v_{\text{tex\_coord}}$ is the current UV coordinate or ray parameter, $\Delta$ is the fixed step size, and $d$ is the dithering strength [S1, unofficial].
2. **Determine Step Size:** March the ray a random distance between $0.5\Delta$ and $1.5\Delta$ [S2, unofficial]. This is often implemented by adding the jitter offset to the current position or adjusting the step size dynamically.
3. **Set Start Time:** Initialize the ray parameter $t$ with the jitter offset to break correlation with the camera grid.
   $$ t_{\text{start}} = t_{\text{min}} + \text{jitter} $$
   [S1, unofficial]
4. **March and Sample:** Advance the ray by the randomized step size. For inhomogeneous media, accumulate $\sigma_e$ along the segment until a threshold is met or the segment ends [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_jittered(ray_origin, ray_direction, volume, step_size, dithering_strength):
    # 1. Calculate jitter offset based on ray origin or UV
    # Using a simple hash function for reproducibility
    jitter = hash_function(ray_origin) * step_size * dithering_strength
    
    # 2. Set start time with jitter
    t = ray_origin.t_min + jitter
    
    # 3. March loop
    while t < ray_origin.t_max:
        # 4. Determine random step size between 0.5x and 1.5x fixed step
        # In practice, this is often done by adding a random offset to the current t
        # or by varying the step size itself.
        # Here we implement the "random distance" approach described in [S2, unofficial]
        random_factor = 0.5 + hash_function(t) * 1.0  # Range [0.5, 1.5]
        current_step = step_size * random_factor
        
        # 5. Sample volume at current position
        pos = ray_origin + ray_direction * t
        sigma_e = volume.sample(pos)  # Tri-linear interpolation [S4]
        
        # 6. Accumulate or process sample (e.g., for extinction calculation)
        # ...
        
        # 7. Advance ray
        t += current_step
```

**Edge Cases and Pitfalls:**
- **Aliasing:** Fixed step sizes introduce aliasing in the form of clearly defined bands of intensity [S2, unofficial][S4].
- **Correlation:** Equidistant sampling causes light interactions to occur within the same horizontal layers, correlating different transport paths [S4].
- **Precision:** Jittering must be applied consistently to avoid gaps or overlaps in the integration [S4].

## Subtopics

### Adaptive Dithering
A rendering technique using dithering without temporal accumulation (TAA) to break up slicing artifacts from undersampling, ensuring stability in VR where HMD movement causes smearing in TAA [S3]. It adapts the raymarch step size based on varying performance conditions to maintain frame targets [S3]. Adapted step counts can vary by a factor of 4; without dithering, this causes juddering, but with dithering, the image remains stable with only small noise [S3]. Tested on NVIDIA RTX 3080 with 1.5cm voxel scale at 2016x2240x2 resolution, achieving raymarch times of ~3.7-4.8ms per frame [S3].

### Random Offset Sampling
A method to compute the distance $d$ to the next interaction in inhomogeneous media by solving $\ln(1 - \xi) = \int_0^d \sigma_e(x + t\omega) dt$ [S4]. Instead of independent random samples in each segment, it chooses an initial random offset applied to all subsequent samples of the current ray [S4]. This breaks correlation and reduces aliasing while keeping integration deterministic and efficient, offering a 30-45% efficiency gain over stratified sampling and a ~10% decrease in overall rendering time [S4].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of steps per ray. Jittering adds negligible overhead compared to fixed stepping [S4].
- **Memory Complexity:** $O(V)$ for volume storage, where $V$ is the number of voxels [S4].
- **Performance:** In VR scenarios, adaptive dithering allows step counts to vary by a factor of 4 without visual artifacts, maintaining frame targets [S3].
- **Strengths:** Removes banding artifacts effectively while keeping features sharp [S2, unofficial]. Stable in VR without TAA smearing [S3]. More efficient than stratified sampling for 1D smooth integration [S4].
- **Limitations:** Introduces small noise that may require further smoothing if high precision is needed [S3]. Not as efficient as deterministic approaches for very smooth, low-dimensional integrals compared to pure equidistant sampling, but necessary to avoid aliasing [S4].
- **When to use:** When fixed step sizes cause visible banding in volumes or participating media [S2, unofficial][S4]. In VR rendering where TAA is problematic [S3].

## Background
Originated in the context of ray marching through participating media to address aliasing artifacts caused by fixed step sizes [S2, unofficial][S4]. Early implementations in underwater scene rendering noted that jittering effectively removed banding while keeping god rays sharp [S2, unofficial]. Later, it was adapted for VR rendering to avoid temporal accumulation artifacts [S3]. The concept of random offset sampling was formalized in the context of Metropolis Light Transport for participating media, showing efficiency gains over stratified sampling [S4].

## Sources
[S1] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S2] CS348b Final Project - Rendering Underwater Scenes, http://www.graphics.stanford.edu/courses/cs348b-competition/cs348b-04/underwater/index.html, fetched 2026-10-30 (unofficial)
[S3] Ignis: Eulerian Fluid Simulation and Rendering at VR Frame Rates, https://doi.org/10.1145/3610542.3626120, fetched 2026-10-30
[S4] Metropolis Light Transport for Participating Media, https://doi.org/10.1007/978-3-7091-6303-0_2, fetched 2026-10-26
