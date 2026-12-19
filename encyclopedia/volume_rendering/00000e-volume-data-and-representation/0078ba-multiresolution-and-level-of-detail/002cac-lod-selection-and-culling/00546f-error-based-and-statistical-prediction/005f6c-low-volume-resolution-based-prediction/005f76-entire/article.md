# ENTIRE

Also called: Learning-based Volume Rendering Time Prediction, rEnderiNg TIme pREdiction network

## Overview
ENTIRE is a deep learning-based method for predicting volume rendering time that decouples volume feature extraction from time prediction to handle multiple factors including volume data characteristics, image resolution, camera configuration, and transfer function settings [S1, unofficial]. It consists of two stages: an autoencoder (VolumeNet) extracts a compact feature vector from the volume, and a prediction network (PredNet) estimates the rendering time using this vector along with rendering parameters [S1, unofficial]. Unlike its sibling [Low Volume Resolution-based Prediction](17890-low-volume-resolution-based-prediction.md), which relies on rendering at lower resolution and linear scaling, ENTIRE uses a neural network to capture non-linear effects and generalizes across different hardware and rendering methods without manual adjustment [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume $V_i$ (downsampled to a fixed resolution, typically $128^3$), image resolution, camera pose $\eta$, and transfer function parameters $\kappa$ [S1, unofficial].
*   **Output:** Predicted rendering time $t_{pred}$ [S1, unofficial].

**Data Structures:**
1.  **VolumeNet (Autoencoder):** Encoder consists of 5 convolutional layers followed by a fully connected layer; decoder uses transposed convolutional layers [S1, unofficial]. Outputs a feature vector $X_i$ of dimension $F$ [S1, unofficial].
2.  **PredNet (Prediction Network):** Consists exclusively of fully connected layers with SELU activation [S1, unofficial]. Input is the concatenation of $X_i$, $\eta$, $\kappa$, and image resolution [S1, unofficial].

**Parameters:**
*   **Volume Resolution:** Input downsampled to $128^3$ (or $64^3$ for specific configurations) [S1, unofficial].
*   **Feature Vector Dimension ($F$):** Output dimension of VolumeNet; typically 2–4, varies by dataset [S1, unofficial].
*   **Transfer Function Representation ($\kappa$):** Parameter vector $\kappa = (c_0, w_0, h_0, \dots, c_{m-1}, w_{m-1}, h_{m-1})$ representing Gaussian lobes, where $m$ is the number of lobes [S1, unofficial].
*   **Camera Pose ($\eta$):** Vector consisting of rotation angles $R = (R_x, R_y)$ in degrees and translation distance $D_z$ along the z-axis [S1, unofficial].
*   **Optimizer:** Adam with $\beta_1 = 0.9, \beta_2 = 0.999$ [S1, unofficial].
*   **Learning Rate:** VolumeNet: $[10^{-3}, 10^{-5}]$; PredNet: $[10^{-4}, 10^{-6}]$ [S1, unofficial].
*   **Batch Size:** 16 [S1, unofficial].
*   **Epochs:** 200 for both networks [S1, unofficial].
*   **Gradient Clipping:** Max norm 1.0 [S1, unofficial].

**Steps:**
1.  **Downsample:** Downsample original volumes to a fixed resolution (e.g., $128^3$) for VolumeNet input [S1, unofficial].
2.  **Train VolumeNet:** Train the autoencoder to reconstruct the volume $V_i$ and output feature vector $X_i$ using reconstruction loss $\mathcal{L}_{rec}$ [S1, unofficial]. High-fidelity reconstruction is not required; the vector must be distinct and expressive [S1, unofficial].
3.  **Capture Ground Truth:** Render the original full-resolution volumes with various camera poses, transfer functions, and resolutions to capture ground-truth rendering times $t$ [S1, unofficial].
4.  **Train PredNet:** Train the prediction network using the feature vectors $X_i$, rendering parameters, and captured times $t$ [S1, unofficial]. Loss is $\mathcal{L}_{pred} = \frac{1}{2K} \sum_{k=0}^{K-1} (t_k - t_k^{pred})^2$ [S1, unofficial].
5.  **Inference:** Run VolumeNet once per volume to get $X_i$, then run PredNet with $X_i$, current $\eta$, $\kappa$, and resolution to get $t_{pred}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_net_forward(volume, encoder_weights):
    # 5 convolutional layers followed by fully connected layer
    x = volume
    for w in encoder_weights[:5]:
        x = relu(conv3d(x, w))
    x = flatten(x)
    fc_w = encoder_weights[5]
    feature = linear(x, fc_w)
    return feature

def pred_net_forward(feature, cam_pose, tf_params, resolution, pred_weights):
    # Concatenate inputs
    combined = concatenate([feature, cam_pose, tf_params, resolution])
    x = combined
    for i, w in enumerate(pred_weights):
        x = linear(x, w)
        if i < len(pred_weights) - 1:
            x = selu(x)
    return x

def train_entire(volumes, ground_truth_times, camera_poses, tf_params, resolutions):
    # Initialize encoder and prednet weights
    encoder_weights = initialize_weights()
    pred_weights = initialize_weights()
    for epoch in range(200):
        # Stage 1: Train VolumeNet
        features = []
        reconstructions = []
        for V in volumes:
            feat, recon = volume_net_forward(V, encoder_weights)
            features.append(feat)
            reconstructions.append(recon)
        rec_loss = mean_squared_error(reconstructions, volumes)
        encoder_weights = update_weights(encoder_weights, rec_loss, clip_norm=1.0)
        
        # Stage 2: Train PredNet
        pred_times = []
        for feat, cam, tf, res in zip(features, camera_poses, tf_params, resolutions):
            pred_times.append(pred_net_forward(feat, cam, tf, res, pred_weights))
        pred_loss = mean_squared_error(pred_times, ground_truth_times)
        pred_weights = update_weights(pred_weights, pred_loss, clip_norm=1.0)
        
        if validation_loss_stops_decreasing():
            break
```

**Edge Cases and Pitfalls:**
*   **Systematic Bias:** ENTIRE tends to underpredict when ground-truth rendering times are large ($\approx 0.15$s) due to training data imbalance where high-cost scenarios comprise $< 10\%$ of samples [S1, unofficial].
*   **Feature Dimension:** Setting $F=1$ is insufficient for complex structural variations; $F=2$ is the minimum viable dimension. Excessively high $F$ introduces noise and diminishes generalization [S1, unofficial].
*   **Parameter Importance:** Removing the volume feature vector decreases accuracy by $\approx 40\times$. Removing image resolution decreases accuracy by $4\times$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** VolumeNet inference is $< 10$ ms; PredNet inference is $< 0.5$ ms [S1, unofficial]. Training VolumeNet takes $\approx 2.5$ hours; PredNet takes $\approx 5$ minutes [S1, unofficial].
*   **Memory Complexity:** Compact feature vector (e.g., dimension 4) significantly reduces memory compared to implicit neural representations or storing full volume weights [S1, unofficial].
*   **Performance:** Achieves high prediction accuracy across multiple rendering frameworks (CPU/GPU) and datasets (Nyx, MAESTROeX, Castro, Chameleon) [S1, unofficial].
*   **Strengths:** Fast inference, decoupled volume processing (feature extracted once, reused for multiple camera/TF changes), no assumptions about underlying rendering method or hardware [S1, unofficial].
*   **Limitations:** Requires training data; systematic underprediction for high-cost scenarios; sensitive to feature vector dimension choice [S1, unofficial].
*   **When to Use:** Dynamic parameter adaptation for stable frame rates, load balancing in distributed rendering, interactive exploration where rapid time estimation is needed [S1, unofficial].
*   **When Not to Use:** When training data is unavailable or insufficient to capture the distribution of rendering scenarios; when extreme accuracy for rare, high-cost peaks is critical without addressing data imbalance [S1, unofficial].

## Background
ENTIRE was introduced by Z. Yin, H. Gadirov, J. Kosinka, and S. Frey from the University of Groningen in 2026 [S1, unofficial]. It is the first deep learning-based approach for dynamic volume rendering time prediction [S1, unofficial]. The method was evaluated on datasets from scientific simulations (Nyx, MAESTROeX, Castro, Chameleon) and rendering frameworks (CUDA raycaster, yt renderer) [S1, unofficial]. It addresses the limitations of prior statistical methods that required manual modeling or assumed specific rendering inner workings [S1, unofficial].

## Sources
[S1] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
