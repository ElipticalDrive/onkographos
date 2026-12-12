# Image-based TF Design
Also called: Scribble-based TF Design, User-guided TF Design

## Overview
Image-based TF Design is a user-guided classification method where users draw scribbles on image slices to indicate Regions of Interest (ROIs), which are then classified using Random Forest on Implicit Neural Representation (INR) features to generate probabilistic volume rendering [S1, unofficial]. It solves the problem of manually defining complex transfer functions by allowing sparse user supervision to automatically classify volumetric data [S1, unofficial]. Unlike its sibling [Sketch-based Transfer Function Editing](5943-sketch-based-transfer-function-editing.md), which typically edits existing transfer function curves directly, this method builds a probabilistic classifier from scratch based on labeled regions [S1, unofficial]. It builds on the shared principles of [Interaction and Editing Interfaces](6592-interaction-and-editing-interfaces.md) [G].

## How it works
**Inputs:**
- Volumetric dataset $V$ [S1, unofficial].
- User scribbles (brush strokes) on 2D cross-sectional slices, labeling voxels for $N$ specific ROIs [S1, unofficial].

**Outputs:**
- A probabilistic volume rendering where each voxel $v$ has a class probability vector $P(v)$ [S1, unofficial].
- Final color and opacity determined by a multi-class probabilistic renderer [S1, unofficial].

**Data Structures:**
- **Labeled Voxels:** Set of voxels $v_{label}$ with user-assigned class indices $c \in \{1, \dots, N\}$ [S1, unofficial].
- **Feature Vector:** For each voxel, an Implicit Neural Representation (INR) feature vector is extracted [S1, unofficial].
- **Classifier:** A Random Forest model trained on the feature vectors of labeled voxels [S1, unofficial].
- **Probability Map:** For every voxel $v$, a vector $P(v) = [p_1(v), p_2(v), \dots, p_N(v)]$, where $p_n(v)$ is the probability that voxel $v$ belongs to the $n$-th ROI class [S1, unofficial].

**Steps:**
1. **User Interaction:** Users draw scribbles on cross-sectional image slices using a brush tool to label voxels belonging to specific ROIs [S1, unofficial].
2. **Feature Extraction:** Extract feature representations (INR features) from the labeled voxels [S1, unofficial].
3. **Classification Training:** Train a Random Forest classifier using the extracted features and the user-provided labels [S1, unofficial].
4. **Probability Prediction:** Predict ROI-wise class probabilities $P(v)$ for all unlabeled voxels in the volume [S1, unofficial].
5. **Rendering:** Feed the probability vectors into a standard front-to-back volume compositing pipeline with a multi-class probabilistic volume renderer [S1, unofficial].

**Formulas:**
The probabilistic renderer assigns optical properties based on predicted probabilities. The final color $C(v)$ for a voxel $v$ is calculated as a weighted sum of all $N$ ROI classes [S1, unofficial]:

$$
C(v) = \sum_{n=1}^{N} TF_{c,n} \cdot p_n(v)^2
$$

Where:
- $C(v)$ is the final color of voxel $v$ [S1, unofficial].
- $TF_{c,n}$ is the color transfer function value for the $n$-th ROI class [S1, unofficial].
- $p_n(v)$ is the probability that voxel $v$ belongs to the $n$-th ROI class [S1, unofficial].
- The term $p_n(v)^2$ applies a quadratic weighting to the class probabilities during compositing [S1, unofficial].

**Parameters:**
- Number of ROIs ($N$): Determined by user interaction [S1, unofficial].
- Random Forest hyperparameters: Not given in the sources [G].
- Voxel opacity: Not specified in the sources; typically a constant or data-driven function [G].

**Edge Cases and Pitfalls:**
- **Sparse Supervision:** The method is designed to work with sparse user input, but insufficient labeling may lead to inaccurate probability maps [S1, unofficial].
- **Boundary Precision:** Scribbles on 2D slices must accurately reflect 3D boundaries; misalignment between slices may cause classification errors in adjacent voxels [G].
- **Probability Squaring:** Squaring probabilities $p_n(v)^2$ suppresses low-confidence predictions but may reduce contrast for ambiguous regions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_based_tf_design(volume_shape, user_scribbles, num_classes, alpha=0.5, step_size=1.0):
    # Step 1 & 2: Collect labeled voxels and their INR features
    # Note: INR feature extraction details are not provided in the sources [G].
    labeled_features = []
    labeled_labels = []
    for slice_idx, strokes in user_scribbles:
        for stroke in strokes:
            for voxel_coord in stroke.get_labeled_voxels():
                # In a real implementation, this would compute the INR feature vector
                feature = [0.0] * 10  # Placeholder dimension [G]
                labeled_features.append(feature)
                labeled_labels.append(stroke.class_id)

    # Step 3: Train Random Forest classifier [G]
    # Note: RandomForestClassifier is a standard machine learning algorithm [G].
    # classifier = RandomForestClassifier(n_estimators=100)
    # classifier.fit(labeled_features, labeled_labels)

    # Step 4: Predict probabilities for all voxels
    # Note: Feature extraction for unlabeled voxels follows the same INR process [G].
    total_voxels = volume_shape[0] * volume_shape[1] * volume_shape[2]
    probabilities = [[0.0] * num_classes for _ in range(total_voxels)]
    # probabilities = classifier.predict_proba(all_features) [G]

    # Step 5: Render using probabilistic renderer
    width, height = volume_shape[1], volume_shape[2]
    output_image = []
    for y in range(height):
        row = []
        for x in range(width):
            ray_origin = [float(x), float(y), 0.0]
            ray_direction = [0.0, 0.0, 1.0]
            pixel_color = ray_march(volume_shape, probabilities, ray_origin, ray_direction, alpha, num_classes, step_size)
            row.append(pixel_color)
        output_image.append(row)
    return output_image

def ray_march(volume_shape, probabilities, origin, direction, alpha, num_classes, step_size):
    # Standard front-to-back compositing initialization
    accum_color = [0.0, 0.0, 0.0]
    accum_alpha = 0.0
    step_vec = [direction[0] * step_size, direction[1] * step_size, direction[2] * step_size]
    steps = int(max(volume_shape) / step_size) + 1

    for i in range(steps):
        voxel_pos = [origin[j] + i * step_vec[j] for j in range(3)]
        # Map continuous position to integer voxel index
        idx = int(voxel_pos[0]) * volume_shape[1] * volume_shape[2] + \
              int(voxel_pos[1]) * volume_shape[2] + int(voxel_pos[2])
        
        if 0 <= idx < len(probabilities):
            p = probabilities[idx]
            # Calculate voxel color: C(v) = sum(TF_c,n * p_n(v)^2)
            voxel_color = [0.0, 0.0, 0.0]
            for n in range(num_classes):
                tf_color = get_tf_color(n)
                weight = p[n] * p[n]
                voxel_color[0] += tf_color[0] * weight
                voxel_color[1] += tf_color[1] * weight
                voxel_color[2] += tf_color[2] * weight

            # Front-to-back compositing
            if accum_alpha >= 1.0:
                break
            accum_color[0] = accum_color[0] * (1.0 - alpha) + voxel_color[0] * alpha
            accum_color[1] = accum_color[1] * (1.0 - alpha) + voxel_color[1] * alpha
            accum_color[2] = accum_color[2] * (1.0 - alpha) + voxel_color[2] * alpha
            accum_alpha = accum_alpha + alpha * (1.0 - accum_alpha)

    return accum_color + [1.0 - accum_alpha]

def get_tf_color(class_id):
    # Returns predefined color for class_id [G]
    colors = {0: [1.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0], 2: [0.0, 0.0, 1.0]}
    return colors.get(class_id, [0.5, 0.5, 0.5])
```

## Subtopics

### [Slice-guided Semiautomatic Multivariate Volume Exploration](9484-slice-guided-semiautomatic-multivariate-volume-exploration.md)
GuideME is an interactive volume visualization workflow that replaces trial-and-error transfer function tuning with a guided, uncertainty-aware region selection process on 2D slices. It solves the problem of exploring high-dimensional, multivariate volumetric data by allowing users to define Regions of Interest (ROIs) via a lasso that snaps to detected feature boundaries, automatically extracting features to generate a probabilistic transfer function. Unlike its parent [Image-based TF Design](7807-image-based-tf-design.md), which relies on Random Forest classification of user scribbles, GuideME utilizes edge detection and shortest-path algorithms for boundary-aware selection and direct response function optimization for transfer function generation.

## Operating characteristics
- **Time Complexity:** Training time for Random Forest is fast even under sparse user supervision [S1, unofficial]. Prediction time scales linearly with the number of voxels and trees in the forest [G].
- **Memory Complexity:** Requires storing the trained Random Forest model and the probability map for all voxels [S1, unofficial].
- **Performance:** Robust classification performance is achieved with sparse user input [S1, unofficial].
- **Strengths:** Allows expert users to perform finer TF adjustments to visualize subtle structures (e.g., small vessels or lung bronchus) [S1, unofficial]. Fast training time [S1, unofficial].
- **Limitations:** Relies on user-provided scribbles; quality depends on user accuracy [S1, unofficial]. INR feature extraction details are not specified [G].
- **When to use:** When users have a rough idea of ROIs and want to quickly generate a probabilistic TF without manual curve editing [G].
- **When not to use:** When high-precision boundary detection is required without user intervention (use GuideME instead) or when automated classification is preferred [G].

## Background
The method is described in the context of NeuVolEx, which uses Implicit Neural Features for Volume Exploration [S1, unofficial]. The approach leverages Random Forest classifiers for robust performance and fast training times [S1, unofficial].

## Sources
[S1] NeuVolEx: Implicit Neural Features for Volume Exploration, https://doi.org/10.48550/arxiv.2604.11172, fetched 2026-10-26 (unofficial)
