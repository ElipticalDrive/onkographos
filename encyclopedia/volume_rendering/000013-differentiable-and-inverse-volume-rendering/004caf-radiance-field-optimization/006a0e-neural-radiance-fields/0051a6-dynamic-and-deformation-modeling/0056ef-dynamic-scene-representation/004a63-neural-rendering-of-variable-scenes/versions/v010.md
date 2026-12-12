# Neural Rendering of Variable Scenes

Also called: Variable Scene Methods

## Overview
Neural Rendering of Variable Scenes is a method that explicitly incorporates scene variation into the training phase by encoding predefined dynamic elements into a structured vector representation [S1]. Builds on [Neural Radiance Fields](4972-neural-radiance-fields.md) [S1]. Unlike techniques that constrain learning to a single manifold within these parameters, these approaches learn a surface radiance field capable of handling all permutations of the specified scene variables [S1]. This distinguishes them from neural irradiance volume (NIV) methods, which do not explicitly model higher-order interactions between dynamic objects and the static scene and often achieve comparable or lower rendering error for a fixed model size as the number of variables increases [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of predefined scene variables (e.g., emitter positions, object transforms) encoded into a structured vector [S1]. The vector may be used directly or processed through a learned encoding [S1].
*   **Outputs:** A surface radiance field that predicts color and density for any ray intersection given the current state of the scene variables [S1].

**Data Structures:**
*   **Scene Variable Vector:** A structured representation containing the values of all dynamic scene elements [S1].
*   **Neural Model:** A neural network that takes spatial coordinates and the scene variable vector as input to predict the surface radiance field [S1].

**Steps:**
1.  **Encode Scene Variables:** Define the range and structure for each variable scene element and encode these into a vector representation [S1]. This can be done directly or via a learned encoding scheme [S1].
2.  **Train Radiance Field:** Train the neural model to predict the surface radiance field for all possible permutations of the scene variables [S1]. During training, the variable scene parameters are randomly sampled to ensure the model generalizes across the defined range [S1].
3.  **Inference:** For a given frame, construct the scene variable vector corresponding to the current state of the dynamic elements [S1]. Pass this vector along with ray origins and directions into the trained neural model to compute the output radiance [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Number of Variables:** Typically limited to 1-2 variables for efficient training and inference [S1].
*   **Encoding Method:** Frequency encoding can be used to process parameter changes, adding little inference overhead [S1].

**Edge Cases and Pitfalls:**
*   **Retraining Requirement:** The model requires retraining whenever the set of scene parameters changes (e.g., objects added, removed, or modified) [S1].
*   **Performance:** Inference times often exceed 100 ms, failing to achieve real-time performance [S1].
*   **Scalability:** Inference time scales with the number of dynamic objects, limiting the use of primitives with many scene variables, such as animated meshes [S1].
*   **Capacity vs. Variables:** Scaling to more than two scene variables at a fixed representational capacity causes visible reconstruction error [S1].

## Subtopics

### Higher-dimensional Irradiance Fields
Extends a pre-computed neural irradiance volume by adding inputs for known runtime-changing scene parameters (e.g., emitter positions) to avoid real-time representation updates and temporal artifacts [S1]. The irradiance field is trained while randomly sampling the variable scene parameter [S1]. This approach targets 1-2 variables modeling dynamic phenomena, using frequency encoding [MST* 21] to minimize inference overhead [S1]. To ensure artifact-free results, the hash table size encoding scene position is doubled to ~10MB [S1]. Implemented use cases include a rotating directional light source simulating a time-of-day cycle and a moving occluding object [S1]. Scaling to more than two variables at the same capacity causes visible reconstruction error, which could be resolved with learned encodings but introduces disadvantages noted in the main section [S1].

## Operating characteristics
*   **Time Complexity:** Inference time scales with the number of dynamic objects present in the scene [S1].
*   **Memory Complexity:** Not explicitly given, but hash table sizes can be adjusted (e.g., doubled to ~10MB for higher-dimensional irradiance fields) [S1].
*   **Measured Performance:** Inference times exceed 100 ms in experiments, failing to achieve real-time performance [S1].
*   **Strengths:** Can drop below the theoretical lower bound of irradiance volumes as capacity grows, producing shading effects resembling path-traced GI, including higher-order interactions between variable parameters and the scene [S1].
*   **Limitations:** Requires retraining for changes in scene parameters; inference time scales with dynamic object count; limited to a small number of variables (1-2) for acceptable quality at fixed capacity [S1].
*   **When to Use:** When explicit modeling of higher-order interactions between dynamic objects and the scene is required, and real-time performance is not critical [S1].
*   **When Not to Use:** When the number of dynamic objects is large, or when scene parameters change frequently requiring retraining [S1].

## Background
Originating from research into neural rendering of variable scenes, this method was introduced in "Real-time Rendering with a Neural Irradiance Volume" by Coomans & Nazzaro et al. [S1]. The work contrasts these explicit variable-scene methods with neural irradiance volume (NIV) approaches, highlighting the trade-offs between modeling complex interactions and computational efficiency [S1].

## Sources
[S1] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
