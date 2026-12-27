# Neural Network Model for Participating Media Scattering

Also called: Neural Network Model

## Overview
A method for interactive simulation of scattering effects in participating media that uses a neural network to evaluate multiple and double scattering, combined with a single scattering approximation [S1]. It sets itself apart from table-based approaches like [Neural Network Multiple Scattering Representation](7796-neural-network-multiple-scattering-representation.md) by storing the entire parameter space in kilobytes (23.6 KB) rather than megabytes, and from Virtual Ray Lights by avoiding the artifact-prone need for massive light counts under equal time constraints [S1].

## How it works
**Inputs:** Camera ray origin and direction, scene geometry, participating media properties (homogeneous, Henyey-Greenstein phase function, refractive boundaries), and light source positions [S1].
**Outputs:** Radiance value for the pixel [S1].

**Data Structures:**
*   **Neural Network:** A fully connected feed-forward network [S1].
    *   Architecture: Multiple layers, each with 50 nodes [S1].
    *   Activation function: $\tanh$ [S1].
    *   Memory footprint: 23.6 KB for the entire parameter space [S1].

**Steps:**
1.  **Single Scattering Evaluation:** Sample 100 regular points along the camera ray [S1]. For each sample point, connect to all light sources [S1]. Compute the single scattering contribution without considering refraction at the medium boundary [S1].
2.  **Multiple and Double Scattering Evaluation (Neural Network):** The neural network is trained to predict Segment-to-Point contributions rather than Segment-to-Segment contributions [S1]. During training, the camera segment length is constrained to 5 mean-free paths (mfp) [S1]. During inference, define the camera segment based on the current ray and the 5 mfp constraint [S1]. Encode the camera segment and light point geometry as input features [S1]. Pass these features into the trained neural network to predict the Segment-to-Point contribution [S1]. Accumulate the Segment-to-Point predictions along the camera segment to approximate the total multiple scattering effect [S1].

**Pitfalls:**
*   **Segment-to-Segment Training:** Training the network directly on Segment-to-Segment contributions overestimates the scattering effects [S1]. This is because accumulation amplifies differences between lobes, making the network less accurate [S1]. Consequently, the resulting images appear lighter than the reference [S1].
*   **Index-Matching Materials:** For materials with no refraction at boundaries (index-matching), the algorithm assumes a single interface and a semi-infinite material [S1]. This assumption tends to overestimate extinction [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_scattering(camera_ray_origin, camera_ray_direction, media_extinction, light_sources):
    # 1. Single Scattering Evaluation
    single_scattering = 0.0
    num_samples = 100
    ray_length = math.sqrt(camera_ray_direction[0]**2 + camera_ray_direction[1]**2 + camera_ray_direction[2]**2)

    for i in range(num_samples):
        ray_t = (i + 0.5) / num_samples * ray_length
        sample_point = [
            camera_ray_origin[0] + camera_ray_direction[0] * ray_t,
            camera_ray_origin[1] + camera_ray_direction[1] * ray_t,
            camera_ray_origin[2] + camera_ray_direction[2] * ray_t
        ]

        for light in light_sources:
            dx = light.position[0] - sample_point[0]
            dy = light.position[1] - sample_point[1]
            dz = light.position[2] - sample_point[2]
            distance = math.sqrt(dx**2 + dy**2 + dz**2)
            
            # [G] Standard single scattering computation ignoring boundary refraction
            # L = light.emission * exp(-media_extinction * distance) * phase_function / distance^2
            ss_contribution = light.emission * math.exp(-media_extinction * distance) / (distance ** 2)
            single_scattering += ss_contribution

    # 2. Multiple and Double Scattering Evaluation (Neural Network)
    # Camera segment length constrained to 5 mean-free paths (mfp) during training
    mfp = 1.0 / media_extinction
    camera_segment_length = 5.0 * mfp

    multiple_scattering = 0.0
    # [G] Number of accumulation points along the 5 mfp segment is not specified in the sources
    num_accumulation_points = 10 

    for i in range(num_accumulation_points):
        accum_t = (i + 0.5) / num_accumulation_points * camera_segment_length
        segment_point = [
            camera_ray_origin[0] + camera_ray_direction[0] * accum_t,
            camera_ray_origin[1] + camera_ray_direction[1] * accum_t,
            camera_ray_origin[2] + camera_ray_direction[2] * accum_t
        ]

        for light in light_sources:
            # Segment-to-Point geometry: camera segment of length 5 mfp to a point light
            light_dx = light.position[0] - segment_point[0]
            light_dy = light.position[1] - segment_point[1]
            light_dz = light.position[2] - segment_point[2]
            light_dist = math.sqrt(light_dx**2 + light_dy**2 + light_dz**2)

            # [G] Feature vector encoding is not specified in the sources; standard geometric features assumed
            seg_len = camera_segment_length
            nn_input = [seg_len, light_dist, media_extinction]

            # Neural Network Forward Pass: Input -> Dense(50, tanh) -> Output
            # [G] Network weights and biases are trained parameters, not provided in the sources
            hidden = [math.tanh(sum(nn_input[j] * W1[j][k] for j in range(len(nn_input))) + b1[k]) for k in range(50)]
            contribution = sum(hidden[k] * W2[k][0] for k in range(50)) + b2[0]

            multiple_scattering += contribution

    # Accumulate Segment-to-Point contributions
    multiple_scattering /= num_accumulation_points

    return single_scattering + multiple_scattering

# [G] Network weights and biases initialized to zeros; replaced by trained values during inference
W1 = [[0.0] * 50]
b1 = [0.0] * 50
W2 = [[0.0]]
b2 = [0.0]
```

## Operating characteristics
*   **Performance:** 50 ms per frame for multiple scattering only; 150 ms per frame for the full solution (single, double, and multiple scattering) [S1].
*   **Memory:** 23.6 KB for storing parameters for the entire space of participating media [S1]. This is significantly lower than the 100 MB required for a single material in Wang and Holzschuch [4] [S1].
*   **Scaling:** Rendering cost varies with mean-free path (mfp) [S1]. In the Candle scene, cost increases from 26 ms to 65 ms as mfp decreases, while the number of virtual ray lights increases from 40,000 to 2 million [S1].
*   **Grid Hierarchy:** Using a grid hierarchy has minimal impact on quality (around 5%) but prevents significant performance degradation as mfp decreases [S1].
*   **Strengths:** Instantaneous material parameter changes (single network for all homogeneous media); interactive frame rates; better quality than Dipole approximation in thin areas [S1].
*   **Limitations:** Overestimates extinction for index-matching materials due to the single interface/semi-infinite assumption; requires careful training on Segment-to-Point contributions to avoid overestimation [S1].

## Background
The method was proposed by the authors of "Interactive Simulation of Scattering Effects in Participating Media Using a Neural Network Model" [S1]. It builds upon the single scattering approximation by Jensen et al. [3] and compares against Wang and Holzschuch [4] and Virtual Ray Lights (VRL) [S1].

## Sources
[S1] Interactive Simulation of Scattering Effects in Participating Media Using a Neural Network Model, https://doi.org/10.1109/TVCG.2019.2963015, fetched 2026-10-26
