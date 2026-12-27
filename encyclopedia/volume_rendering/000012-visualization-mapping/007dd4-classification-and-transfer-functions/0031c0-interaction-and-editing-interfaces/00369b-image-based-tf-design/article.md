# Image-based TF Design

Also called: Scribble-based TF Design, User-guided TF Design

## Overview
Image-based TF Design is a user-guided classification method where users draw scribbles on image slices to indicate Regions of Interest (ROIs), which are then classified using Random Forest on Implicit Neural Representation (INR) features to generate probabilistic volume rendering [S1, unofficial]. It solves the problem of manual transfer function tuning by allowing sparse user supervision to automatically classify volumetric data [S1, unofficial]. It differs from its sibling [2D Transfer Function Widget](5735-2d-transfer-function-widget.md) by relying on machine learning classification of spatial features rather than direct manipulation of 1D or 2D function curves [G].

## How it works
**Inputs:**
*   A 3D volume dataset $V$ [S1, unofficial].
*   User-drawn scribbles on 2D cross-sectional slices, indicating specific ROIs [S1, unofficial].
*   A set of $N$ ROI classes to classify [G].

**Outputs:**
*   A probabilistic transfer function mapping voxel features to optical properties (color and opacity) [S1, unofficial].
*   A rendered volume image [S1, unofficial].

**Data Structures:**
*   **Feature Vector:** For each voxel $v$, a feature representation $\mathbf{f}(v)$ is extracted using an Implicit Neural Representation (INR) model [S1, unofficial].
*   **Probability Vector:** For each voxel $v$, a vector $P(v) = [p_1(v), p_2(v), \dots, p_N(v)]$, where $p_n(v)$ is the probability that voxel $v$ belongs to the $n$-th ROI class [S1, unofficial].
*   **Transfer Function Parameters:** For each class $n$, a color $C_n$ and opacity $\alpha_n$ are defined by the user or system defaults [G].

**Steps:**
1.  **User Interaction:** The user selects cross-sectional image slices of the volume and uses a brush tool to draw scribbles on voxels belonging to specific ROIs [S1, unofficial].
2.  **Feature Extraction:** Feature representations are extracted from the labeled voxels using the INR model [S1, unofficial].
3.  **Classification Training:** A Random Forest classifier is trained using the extracted features from the labeled voxels [S1, unofficial]. Random Forest is chosen for its robust performance and fast training time under sparse supervision [S1, unofficial].
4.  **Probability Prediction:** The trained classifier predicts ROI-wise class probabilities $P(v)$ for all unlabeled voxels in the volume [S1, unofficial].
5.  **Probabilistic Rendering:** The probability vectors are fed into a front-to-back volume compositing pipeline [S1, unofficial]. The optical properties for each voxel are calculated as a weighted sum of the properties of all $N$ ROI classes [S1, unofficial].

**Formulas:**
The final optical properties $C(v)$ (color) and $\alpha(v)$ (opacity) for a voxel $v$ are computed as a weighted sum of the $N$ ROI classes [S1, unofficial]:
$$C(v) = \sum_{n=1}^{N} C_n \cdot p_n(v)$$
$$\alpha(v) = \sum_{n=1}^{N} \alpha_n \cdot p_n(v)$$
Where:
*   $N$ is the number of ROI classes.
*   $C_n$ is the color vector for class $n$.
*   $\alpha_n$ is the opacity scalar for class $n$.
*   $p_n(v)$ is the probability that voxel $v$ belongs to class $n$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_based_tf_design(volume, scribbles, num_classes):
    # volume: 3D array of voxel intensities
    # scribbles: dict mapping class_id -> list of (slice_idx, row, col)
    # num_classes: int, number of ROI classes
    
    # 1. Extract INR features for all voxels
    # [G] INR feature extraction is a standard step not detailed in sources.
    all_features = []
    voxel_coords = []
    for d in range(volume.shape[0]):
        for h in range(volume.shape[1]):
            for w in range(volume.shape[2]):
                voxel_coords.append((d, h, w))
                all_features.append(extract_inr_feature(volume, d, h, w))
                
    # 2. Prepare training data from scribbles
    train_X = []
    train_y = []
    for class_id, points in scribbles.items():
        for d, h, w in points:
            idx = d * volume.shape[1] * volume.shape[2] + h * volume.shape[2] + w
            train_X.append(all_features[idx])
            train_y.append(class_id)
            
    # 3. Train Random Forest classifier
    # [G] Standard Random Forest training algorithm
    classifier = train_random_forest(train_X, train_y)
    
    # 4. Predict probabilities for all voxels
    probabilities = classifier.predict_proba(all_features)
    
    # 5. Render using probabilistic compositing
    class_colors = get_default_colors(num_classes)
    class_opacities = get_default_opacities(num_classes)
    
    rendered_data = []
    for i, prob_vector in enumerate(probabilities):
        color = sum(class_colors[c] * prob_vector[c] for c in range(num_classes))
        opacity = sum(class_opacities[c] * prob_vector[c] for c in range(num_classes))
        rendered_data.append({'color': color, 'opacity': opacity, 'pos': voxel_coords[i]})
        
    return render_front_to_back(rendered_data)

def extract_inr_feature(volume, d, h, w):
    # [G] Standard INR feature extraction logic
    pass

def train_random_forest(X, y):
    # [G] Standard Random Forest training algorithm
    pass

def get_default_colors(n):
    # [G] Returns n default color vectors
    pass

def get_default_opacities(n):
    # [G] Returns n default opacity scalars
    pass

def render_front_to_back(data):
    # [G] Standard front-to-back volume compositing algorithm
    pass
```

**Parameters:**
*   **Number of Trees in Random Forest:** Not specified in sources. [G] Typical values range from 100 to 500.
*   **Scribble Density:** Sparse supervision is sufficient due to the robustness of Random Forest [S1, unofficial].

**Edge Cases:**
*   **Class Imbalance:** If one ROI class has significantly more scribbles than others, the classifier may be biased. [G] Standard techniques like class weighting in Random Forest should be applied.

## Subtopics

### [Slice-guided Semiautomatic Multivariate Volume Exploration](9484-slice-guided-semiautomatic-multivariate-volume-exploration.md)
Uses edge detection and shortest-path algorithms for boundary-aware selection and direct response function optimization, differing from Image-based TF Design's Random Forest classification.

## Operating characteristics
*   **Time Complexity:** Training time is fast due to the efficiency of Random Forests, even with sparse data [S1, unofficial]. Prediction is linear with respect to the number of voxels and trees [G].
*   **Memory Complexity:** Requires storing the INR features for all voxels and the Random Forest model [G]. INR features can be high-dimensional, potentially increasing memory usage compared to simple intensity-based methods [G].
*   **Strengths:** Robust classification performance, fast training, handles sparse user input well [S1, unofficial].
*   **Limitations:** Relies on the quality of the INR feature representation [S1, unofficial]. Requires a trained classifier, adding a preprocessing step compared to direct widget manipulation [G].
*   **When to use:** When users want to quickly segment complex volumetric data with minimal interaction and where traditional thresholding is insufficient [G].
*   **When not to use:** When real-time interactive adjustment of the transfer function is required without retraining, or when computational resources for INR feature extraction are limited [G].

## Background
The method was introduced in the NeuVolEx system, which utilizes Implicit Neural Features for volume exploration [S1, unofficial]. It addresses the limitations of manual transfer function design by leveraging machine learning to generalize from sparse user inputs [S1, unofficial].

## Sources
[S1] NeuVolEx: Implicit Neural Features for Volume Exploration, https://doi.org/10.48550/arxiv.2604.11172, fetched 2026-10-26 (unofficial)
