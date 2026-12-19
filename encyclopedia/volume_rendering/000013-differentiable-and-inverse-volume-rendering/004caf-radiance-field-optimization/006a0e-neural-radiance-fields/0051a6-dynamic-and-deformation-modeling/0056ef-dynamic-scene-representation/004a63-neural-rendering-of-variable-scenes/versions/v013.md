# Neural Rendering of Variable Scenes

Also called: Variable Scene Methods

## Overview
Neural Rendering of Variable Scenes refers to methods that explicitly incorporate scene variation into the training phase by assuming a predefined range for each variable scene element, which is encoded into a structured representation (typically a vector) [S1]. Unlike Neural Irradiance Volumes (NIV) that generalize to unseen configurations via dynamic ambient occlusion without explicit interaction modeling, these methods learn a surface radiance field for all possible permutations of scene variables [S1]. They are distinguished by their ability to capture higher-order interactions between dynamic objects and the static scene, potentially producing shading effects resembling path-traced global illumination, but at the cost of requiring retraining when the set of scene parameters changes and failing to achieve real-time performance [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of scene variables (e.g., object positions, orientations, emitter angles) encoded into a structured vector. The vector may be used directly or processed through a learned encoding.
*   **Outputs:** A neural surface radiance field capable of rendering the scene for any permutation of the input variables.

**Data Structures:**
*   **Scene Variable Vector:** A structured representation encoding the predefined range of each variable scene element [S1].
*   **Neural Model:** A network (e.g., MLP or hash-based) that takes spatial coordinates and the scene variable vector as input to predict radiance and density/opacity [S1].

**Steps:**
1.  **Encode Scene Variables:** Convert the dynamic scene parameters into a vector representation. This can be done directly or via a learned encoding scheme [S1].
2.  **Train Radiance Field:** Train the neural model to predict the surface radiance field for all possible permutations of the encoded scene variables. During training, the variable scene parameters are randomly sampled to ensure coverage of the parameter space [S1].
3.  **Rendering:** For a given query, combine the spatial coordinates with the current scene variable vector to query the trained radiance field [S1].

**Formulas:**
The specific mathematical formulation for the radiance field query is not explicitly detailed in the sources beyond the general concept of mapping $(\mathbf{x}, \text{variables}) \rightarrow \text{radiance}$ [S1]. The rendering integration follows the standard volume rendering equation, but applied to the learned surface radiance field conditioned on the variable vector [S1].

**Parameters:**
*   **Encoding Method:** Frequency encoding [MST* 21] is used in variants like Higher-dimensional Irradiance Fields to add little inference overhead [S1].
*   **Model Capacity:** The sources note that for a fixed model size, NIV often achieves comparable or lower rendering error than variable-scene methods as the number of scene variables increases [S1].

**Edge Cases and Pitfalls:**
*   **Retraining Requirement:** The method requires retraining whenever the set of scene parameters changes (e.g., objects added, removed, or modified) [S1].
*   **Performance:** Inference times exceed 100 ms, failing to achieve real-time performance [S1].
*   **Scalability:** Inference time scales with the number of dynamic objects, limiting the use of primitives with many scene variables like animated meshes [S1].
*   **Capacity Limits:** Scaling to more than two scene variables at the same representational capacity causes visible reconstruction error [S1].

## Subtopics

### Higher-dimensional Irradiance Fields
Extends a pre-computed neural irradiance volume by adding inputs for known runtime-changing scene parameters (e.g., emitter positions) to avoid real-time representation updates and temporal artifacts [S1]. It trains the irradiance field while randomly sampling the variable scene parameter during the training phase [S1]. It targets learning 1-2 variables modeling dynamic phenomena, using frequency encoding [MST* 21] to minimize inference overhead [S1]. To ensure artifact-free results, the hash table size encoding scene position is doubled to ~10MB [S1]. Scaling to more than two scene variables at the same capacity causes visible reconstruction error, which could be resolved with learned encodings but introduces disadvantages noted in the main section [S1]. Implemented use cases include a rotating directional light source simulating a time-of-day cycle and a moving occluding object [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Inference Time:** Exceeds 100 ms, failing to achieve real-time performance [S1].
*   **Scaling:** Inference time scales with the number of dynamic objects present in the scene [S1].
*   **Memory:** For Higher-dimensional Irradiance Fields, the hash table size encoding scene position is ~10MB [S1].

**Measured Performance:**
*   **Quality:** Variable-scene methods can drop below the theoretical lower bound of irradiance volumes (error level of path-traced static irradiance field) as capacity grows, producing shading effects resembling path-traced GI including higher-order interactions [S1].
*   **Comparison:** For a fixed model size, NIV often achieves comparable or lower rendering error than variable-scene methods, particularly as the number of scene variables increases, because variable-scene methods must devote capacity to learning interactions on top of outgoing radiance [S1].

**Strengths and Limitations:**
*   **Strengths:** Can capture higher-order interactions between dynamic objects and the scene, producing high-quality shading effects like color bleed and path-traced GI [S1].
*   **Limitations:** Requires retraining for parameter changes; not real-time; scales poorly with the number of dynamic objects; limited to 1-2 variables for artifact-free results at fixed capacity [S1].

**When to Use:**
*   Use when high-fidelity global illumination effects involving dynamic objects are required and real-time performance is not critical.
*   Use when the set of scene parameters is fixed and known in advance.

**When Not to Use:**
*   Do not use for real-time applications (inference > 100 ms) [S1].
*   Do not use if the set of scene parameters changes frequently, as retraining is required [S1].
*   Do not use for scenes with many dynamic objects or animated meshes due to scaling limitations [S1].

## Background
Originating from research on neural irradiance volumes, this approach contrasts with methods that constrain learning to a single manifold within parameters [S1]. It is discussed in the context of "Real-time Rendering with a Neural Irradiance Volume" [S1].

## Sources
[S1] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
