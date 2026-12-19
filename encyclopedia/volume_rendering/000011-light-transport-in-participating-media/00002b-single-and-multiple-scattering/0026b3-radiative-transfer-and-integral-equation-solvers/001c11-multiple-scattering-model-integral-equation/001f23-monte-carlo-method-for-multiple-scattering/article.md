# Monte Carlo Method for Multiple Scattering

Also called: Monte Carlo Method for Directional Scattering, Monte Carlo ray tracing, Monte-Carlo based real scattering, Two-pass Monte Carlo

## Overview
The Monte Carlo method for multiple scattering solves the integral equation for directional scattering intensity $I(X, \omega)$ by stochastically tracing rays through a participating medium [S1, unofficial][S2, unofficial]. Rays are traced from the eye through a pixel and undergo random absorption or scattering with probabilities based on the extinction coefficient $\tau$, albedo $a$, and phase function $p$ [S1, unofficial][S2, unofficial]. Rays that reach a light source or volume emitter contribute flux to the pixel intensity [S1, unofficial]. Because contributing rays are generally a small fraction of all considered rays, the method produces noisy images and requires many samples to decrease variance, taking a long time to compute [S1, unofficial][S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Volume geometry defined by voxels or spatial regions [S1, unofficial][S2, unofficial].
*   Optical properties per voxel: extinction coefficient $\tau$, albedo $a$, and phase function $p(\omega_i, \omega_o)$ [S1, unofficial][S2, unofficial].
*   Light source definitions (position, intensity, directionality) [S1, unofficial][S2, unofficial].
*   Camera parameters (eye position, pixel grid) [S1, unofficial][S2, unofficial].

**Outputs:**
*   Pixel intensity values representing the radiance reaching the eye [S1, unofficial].

### Data Structures
*   **Voxel Grid:** Stores $\tau$, $a$, and $p$ for each spatial cell [S1, unofficial][S2, unofficial].
*   **Caustic Texture Map (Optional):** A 2D or 3D texture used in two-pass variants to store intermediate radiance values propagated from light sources [S1, unofficial]. It may store isotropic scattering intensity or directional scattered texture $I(X_i, \omega)$ [S1, unofficial].
*   **Ray State:** Position $X$, direction $\omega$, current weight/throughput [S1, unofficial][S2, unofficial].

### Algorithm Steps

The method can be implemented as a direct eye-tracing approach or a hybrid two-pass approach to mitigate the low probability of eye-to-light connectivity [S1, unofficial].

#### 1. Direct Eye Tracing (Basic)
1. For each pixel, cast a primary ray from the eye into the volume [S1, unofficial].
2. Sample the distance to the next interaction event using the extinction coefficient $\tau$ [G].
3. At the interaction point $X_i$:
   * Determine if the photon is absorbed or scattered based on albedo $a$ [S1, unofficial].
   * If absorbed, terminate the path.
   * If scattered, sample a new direction $\omega_{new}$ from the phase function $p(\omega_{old}, \omega_{new})$ [S1, unofficial].
4. Update the ray's throughput weight by multiplying by $a$ and the phase function value [S1, unofficial].
5. Repeat steps 2-4 until the ray exits the volume or hits a light source/emitter [S1, unofficial].
6. If the ray hits a light source, add the source's radiance (weighted by the current throughput) to the pixel's accumulated color [S1, unofficial].

#### 2. Two-Pass Hybrid Approach (Caustic Texture)
To address the inefficiency of direct tracing where few rays reach light sources, a two-pass method can be used [S1, unofficial].

**Pass 1: Light Propagation**
1. Cast rays from light sources into the volume [S1, unofficial].
2. Trace these rays through the medium, simulating scattering events using $\tau$, $a$, and $p$ [S1, unofficial].
3. At each scattering voxel $X_i$, record the scattered radiance [S1, unofficial].
4. Store this radiance in a **Caustic Texture Map** [S1, unofficial].
   * *Note:* Blasi et al. stored only an isotropic scattering texture, but the method generalizes to storing directional scattered texture $I(X_i, \omega)$ [S1, unofficial].

**Pass 2: Eye Tracing with Pre-computed Data** [S1, unofficial]
1. Cast rays from the eye through the pixel [S1, unofficial].
2. For each interaction or exit from the volume, query the Caustic Texture Map to retrieve the radiance arriving from the light side [S1, unofficial].
3. Combine the eye-side path throughput with the pre-computed light-side radiance to determine the final pixel contribution [S1, unofficial].

#### 3. Volumetric Backprojection Variant
A specific implementation for high-albedo scattering involves volumetric backprojection [S4, unofficial]:
1. Cast a large set of rays from energy sources into the volume [S4, unofficial].
2. At each voxel, roll a "dice" (sample a random number) to determine energy absorption and scattering direction [S4, unofficial].
3. Iterate this process for many steps to simulate energy transport among voxels [S4, unofficial].
4. Perform a final scattering pass from the computed radiosity volume towards the eye point [S4, unofficial].

### Formulas
*   **Scattering/Absorption Probabilities:** Probabilities are based on albedo $a$ [S1, unofficial]. Exact formulas not given in the sources.
*   **Phase Function Sampling:** Direction $\omega_{new}$ is sampled from $p(\omega_{old}, \omega_{new})$ [S1, unofficial].
*   **Weight Update:** $W_{new} = W_{old} \cdot a \cdot p(\omega_{old}, \omega_{new})$ [S1, unofficial].

### Parameters
*   **Extinction Coefficient ($\tau$):** Controls the mean free path [S1, unofficial].
*   **Albedo ($a$):** Ratio of scattering coefficient to extinction coefficient [S1, unofficial].
*   **Phase Function ($p$):** Describes angular distribution of scattering [S1, unofficial].
*   **Number of Samples:** High sample counts are required to decrease variance [S1, unofficial].

### Edge Cases and Pitfalls
*   **Noise:** The method produces noisy images because contributing rays (those connecting eye to light via multiple scattering) are a small fraction of all considered rays [S1, unofficial][S2, unofficial].
*   **Performance:** Computation time is long due to the need for many samples to achieve acceptable variance [S1, unofficial][S2, unofficial].
*   **Connectivity:** In direct tracing, rays from the eye rarely end up at a light source, and rays from a light source rarely end up at the eye [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_free_path(extinction_coeff):
    """Sample distance to next interaction using exponential distribution."""
    return -math.log(random.random()) / extinction_coeff

def random_unit_vector():
    """Generate a random unit vector on the sphere."""
    u = random.random()
    v = random.random()
    theta = 2.0 * math.pi * u
    phi = math.acos(2.0 * v - 1.0)
    return (math.sin(phi)*math.cos(theta), math.sin(phi)*math.sin(theta), math.cos(phi))

def monte_carlo_multiple_scattering(volume, camera, lights, use_two_pass=False):
    """
    Solves multiple scattering using Monte Carlo ray tracing.
    """
    image = {}
    
    if use_two_pass:
        caustic_map = compute_light_propagation(volume, lights)
        render_eye_pass(camera, volume, caustic_map, image)
    else:
        for pixel in camera.pixels:
            pixel_color = trace_eye_ray(pixel, volume, lights)
            image[pixel] = pixel_color
            
    return image

def compute_light_propagation(volume, lights):
    """Pass 1: Propagate light from sources to build a caustic texture map."""
    caustic_map = {}
    
    for light in lights:
        # Cast rays from light source
        rays = generate_rays_from_light(light, volume)
        for ray in rays:
            throughput = 1.0
            pos = ray.origin
            direction = ray.direction
            
            while not ray_exited_volume(pos, volume):
                distance = sample_free_path(volume.extinction[pos])
                next_pos = (pos[0] + direction[0]*distance, pos[1] + direction[1]*distance, pos[2] + direction[2]*distance)
                
                if is_inside_volume(next_pos, volume):
                    if random.random() < volume.albedo[next_pos]:
                        # Scattering event
                        new_dir = random_unit_vector()
                        phase_val = volume.phase_function(direction, new_dir)
                        throughput *= volume.albedo[next_pos] * phase_val
                        
                        # Store scattered radiance in caustic map
                        caustic_map[next_pos] = throughput
                        
                        # Update direction
                        direction = new_dir
                        pos = next_pos
                    else:
                        # Absorption event
                        break
                else:
                    break
                    
    return caustic_map

def trace_eye_ray(pixel, volume, lights):
    """Direct tracing: Trace ray from eye."""
    ray = generate_ray_from_eye(pixel, volume)
    throughput = 1.0
    color = 0.0
    pos = ray.origin
    direction = ray.direction
    
    while not ray_exited_volume(pos, volume):
        distance = sample_free_path(volume.extinction[pos])
        next_pos = (pos[0] + direction[0]*distance, pos[1] + direction[1]*distance, pos[2] + direction[2]*distance)
        
        if is_inside_volume(next_pos, volume):
            if random.random() < volume.albedo[next_pos]:
                # Scattering
                new_dir = random_unit_vector()
                phase_val = volume.phase_function(direction, new_dir)
                throughput *= volume.albedo[next_pos] * phase_val
                direction = new_dir
                pos = next_pos
            else:
                # Absorption
                break
        else:
            # Ray exited volume without hitting light or being absorbed
            break
            
    # If ray hit a light source directly (in direct tracing)
    if ray_hit_light(pos, direction, lights):
        color = throughput * light_radiance(pos, direction, lights)
        
    return color

def render_eye_pass(camera, volume, caustic_map, image):
    """Final rendering pass using pre-computed caustic map."""
    for pixel in camera.pixels:
        ray = generate_ray_from_eye(pixel, volume)
        throughput = 1.0
        color = 0.0
        pos = ray.origin
        direction = ray.direction
        
        while not ray_exited_volume(pos, volume):
            distance = sample_free_path(volume.extinction[pos])
            next_pos = (pos[0] + direction[0]*distance, pos[1] + direction[1]*distance, pos[2] + direction[2]*distance)
            
            if is_inside_volume(next_pos, volume):
                if random.random() < volume.albedo[next_pos]:
                    # Scattering
                    new_dir = random_unit_vector()
                    phase_val = volume.phase_function(direction, new_dir)
                    throughput *= volume.albedo[next_pos] * phase_val
                    
                    # Query caustic map for light contribution
                    light_contrib = caustic_map.get(next_pos, 0.0)
                    color += throughput * light_contrib
                    
                    direction = new_dir
                    pos = next_pos
                else:
                    break
            else:
                break
                
        # Direct light contribution if applicable
        if ray_hit_light(pos, direction, lights):
            color += throughput * light_radiance(pos, direction, lights)
            
        image[pixel] = color

def generate_rays_from_light(light, volume):
    # Returns list of rays originating from light
    return []

def ray_exited_volume(pos, volume):
    return not is_inside_volume(pos, volume)

def is_inside_volume(pos, volume):
    # Check bounds
    return True

def generate_ray_from_eye(pixel, volume):
    # Returns ray from eye through pixel
    return {'origin': (0,0,0), 'direction': (0,0,1)}

def ray_hit_light(pos, direction, lights):
    return False

def light_radiance(pos, direction, lights):
    return 0.0
```

## Subtopics

### [Multiple Scattering Albedo Estimation](6357-multiple-scattering-albedo-estimation.md)
This method estimates the multiple scattering albedo $\alpha_{ms}$ (RGB) for a low-resolution voxel such that its effective albedo $\alpha_e$ matches the effective albedo $\alpha_e^{\text{input}}$ of the corresponding high-resolution input block. It solves the problem of preserving the color and density of light scattered at least twice at the microscopic scale during volume downsampling. Unlike [Light Tracing for Participating Media](12255-light-tracing-for-participating-media.md), which simulates light transport from the light source, this method operates as a pre-computation step to derive parameters for a standard Monte Carlo renderer, ensuring the low-res voxel reproduces the multi-scattering behavior of the original high-res data without iterative optimization.

### [Light Tracing for Participating Media](12255-light-tracing-for-participating-media.md)
Light tracing for participating media is a Monte Carlo method that traces bundles of light from the source through the volume to find interaction points (absorption or scattering). Unlike constant distance sampling, it is unbiased because it samples the distance to the next interaction continuously rather than restricting it to multiples of a discrete step size.

### Volumetric Backprojection (Monte-Carlo)
A method for computing high-albedo scattering illumination using Monte-Carlo simulations to solve the integral equation of light transport [S4, unofficial]. It casts a large set of rays from energy sources into the volume, where at each voxel a "dice is rolled" to determine energy absorption and scattering direction [S4, unofficial]. After many iterations, the simulation is stopped, and a final scattering of the radiosity volume is performed towards an arbitrarily positioned eye point [S4, unofficial]. Backprojection is usually performed on a voxel-by-voxel basis [S4, unofficial].

## Operating characteristics

*   **Time Complexity:** High. The method requires many samples to decrease variance because contributing rays are a small fraction of all considered rays [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Depends on implementation. Direct tracing uses minimal memory. Two-pass approaches require storage for the caustic texture map [S1, unofficial].
*   **Measured Performance:** Images tend to appear noisy and take a very long time to compute [S1, unofficial][S2, unofficial].
*   **Strengths:** Accounts for real scattering (e.g., visible light beams in smoky rooms) and handles complex geometries [S2, unofficial]. Unbiased solution to the radiative transfer equation [G].
*   **Limitations:** High variance (noise); slow convergence; inefficient for eye-to-light connectivity in highly scattering media [S1, unofficial].
*   **When to use:** When unbiased results are required and computational time is not a primary constraint, or when used in hybrid approaches (e.g., two-pass) to capture specific interreflection effects [S1, unofficial].
*   **When not to use:** When real-time performance is required or when the volume is highly scattering and direct eye tracing is too noisy [G].

## Background

The Monte Carlo method for volume rendering was originally developed by physicists for neutron transport and applied to rendering surface interreflection by Cook et al. and Kajiya [S1, unofficial][S2, unofficial]. It was applied to volume applications by Rushmeier [S1, unofficial][S2, unofficial]. The method traces sample rays from the eye through a pixel, undergoing random absorption or scattering based on the extinction coefficient $\tau$, albedo $a$, and phase function $p$ [S1, unofficial][S2, unofficial]. To address the inefficiency of direct tracing, Rushmeier suggested calculating $g(X, \omega)$ by the zonal method and performing a final rendering pass using Monte Carlo for one extra directional bounce toward the viewpoint [S1, unofficial][S2, unofficial]. Shirley and Chen et al. used such a final Monte Carlo bounce in rendering images of interreflecting surfaces [S1, unofficial][S2, unofficial]. Heckbert proposed "caustic texture maps" to capture directional interreflection propagated by Monte Carlo means from light sources [S1, unofficial][S2, unofficial]. For volume rendering, Blasi et al. used a similar two-pass approach, propagating light from sources and storing scattering in a texture map for a final eye-tracing pass [S1, unofficial][S2, unofficial].

## Sources

[S1] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S3] Optical models for direct volume rendering (PDF) - Academia.edu, https://www.academia.edu/49467168/Optical_models_for_direct_volume_rendering, fetched 2026-10-27
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
