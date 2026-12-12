# TomOpt Optimisation Callbacks

Also called: TomOpt Update Cycle, TomOpt callbacks, TomOpt fitting procedure, TomOpt training loop

## Overview
TomOpt Optimisation Callbacks are a modular system within the TomOpt framework that augments the standard differentiable optimization loop to stabilize training, enforce physical constraints, and manage data sampling for muon tomography detector design [S1]. Unlike generic training loops, this method specifically addresses the stochastic nature of muon propagation and the physical interpretability of detector parameters by providing specialized hooks for loss aggregation, gradient sanitization, and parameter regularization [S1].

## How it works
The method operates within the context of differentiable optimization for particle detector design, where the goal is to minimize a performance-based loss function by adjusting detector parameters such as panel coordinates [S1]. The system relies on a callback architecture that intercepts specific stages of the training epoch to modify data, loss, or parameters [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Detector parameters $\theta$ (e.g., panel coordinates) [S1].
    *   A batch of passive volumes (target objects to be imaged) [S1].
    *   A batch of muon tracks (generated or sampled) [S1].
    *   Ground-truth muon trajectories for the passive volumes [S1].
    *   Configuration for the optimizer (e.g., Adam, SGD) [S1].
*   **Outputs:**
    *   Updated detector parameters $\theta'$ [S1].
    *   Diagnostic metrics (loss history, panel layouts) [S1].

### Data Structures
The implementation uses standard PyTorch tensors for parameters and gradients [S1]. Specific callbacks maintain internal state:
*   **LinearCorrection:** Stores raw predictions and targets collected during a volume batch to fit linear correction parameters [S1].
*   **SpreadRangeLoss:** Stores a population of volume predictions to compute aggregate loss statistics [S1].
*   **OptConfig:** Stores average gradient values computed during a warm-up phase [S1].

### Numbered Steps
The optimization cycle proceeds as follows [S1]:

1.  **Initialization:** Initialize detector parameters $\theta$ [S1]. If using `OptConfig`, enter a warm-up phase where parameters are fixed to compute average gradients [S1].
2.  **Epoch Loop:** Repeat for a specified number of epochs [S1].
    a.  **Volume Batch Iteration:** For each passive volume in the batch:
        i.  **Muon Generation:** Generate a batch of muons [S1].
        ii. **MuonResampler Callback:** If enabled, regenerate muons until all muons in the batch interact with the passive volume [S1]. This removes background noise and improves generation efficiency [S1].
        iii. **Scanning:** Pass the muons through the passive volume using the differentiable renderer [S1]. Infer tracks and compute the hit-recording [S1].
        iv. **Loss Computation:** Compute the loss for the volume [S1].
        v.  **SpreadRangeLoss Callback:** If enabled, collect predictions over the course of the volume batch [S1].
        vi. **LinearCorrection Callback:** If enabled, collect raw predictions and targets during the volume batch [S1].
    b.  **Aggregate Loss:** Compute the sum or average of losses across all volumes in the batch [S1].
    c.  **Backward Pass:** Compute gradients $\nabla_\theta \mathcal{L}$ via back-propagation through the inference and hit-recording steps [S1].
    d.  **NoMoreNaNs Callback:** After back-propagation but before parameter updates, scan all gradients [S1]. Set any NaN gradients to zero to prevent optimization failure [S1].
    e.  **Parameter Update:** Update $\theta$ using the optimizer (e.g., Adam, SGD) [S1].
    f.  **PanelCentreing Callback:** If enabled, compute the mean x-y position of panels above and below the passive volume separately [S1]. Set all upper panels to the upper mean and all lower panels to the lower mean [S1]. This limits configuration originality but avoids instabilities [S1].
    g.  **OptConfig Callback:** If in the warm-up phase, accumulate average gradients [S1]. If warm-up is complete, set the learning rate $\gamma$ for each parameter using:
        $$ \gamma = \frac{\text{desired change}}{\nabla\bar{\text{param}}} $$
        where $\nabla\bar{\text{param}}$ is the average gradient magnitude for that parameter [S1].
    h.  **OneCycle Callback:** If enabled, adjust the learning rate (and optionally momentum) according to a 1-cycle schedule, allowing larger updates initially and gradual decrease for convergence [S1].
    i.  **EpochSave Callback:** Save the state of the detector after every update [S1].
    j.  **PanelMetricLogger Callback:** Display current layout, loss history, and diagnostics [S1].
3.  **Termination:** Stop after the specified number of epochs [S1]. Optionally run validation mode where parameters are not updated [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_nan(x):
    """Returns True if x is NaN, False otherwise."""
    return x != x

def create_optimizer(params):
    """Creates a standard gradient descent optimizer (e.g., Adam or SGD)."""
    return Optimizer(params)

def generate_muons():
    """Generates a batch of initial muon trajectories."""
    return MuonBatch()

def all_muons_interact(muons, volume):
    """Checks if every muon in the batch intersects the passive volume."""
    for muon in muons:
        if not muon.intersects(volume):
            return False
    return True

def infer_tracks(muons, volume, params):
    """Propagates muons through the volume and infers tracks using current detector parameters."""
    return Predictions()

def compute_loss(predictions, ground_truth):
    """Computes the scalar loss between predictions and ground truth."""
    return LossTensor()

def center_panels(params, volume):
    """Centers panels above and below the volume to their respective mean x-y positions."""
    upper_panels = [p for p in params.panels if p.position.z > volume.center.z]
    lower_panels = [p for p in params.panels if p.position.z < volume.center.z]
    
    if upper_panels:
        mean_x = sum(p.position.x for p in upper_panels) / len(upper_panels)
        mean_y = sum(p.position.y for p in upper_panels) / len(upper_panels)
        for p in upper_panels:
            p.position.x = mean_x
            p.position.y = mean_y
            
    if lower_panels:
        mean_x = sum(p.position.x for p in lower_panels) / len(lower_panels)
        mean_y = sum(p.position.y for p in lower_panels) / len(lower_panels)
        for p in lower_panels:
            p.position.x = mean_x
            p.position.y = mean_y

def tomopt_training_loop(detector_params, volumes, num_epochs, callbacks):
    """Main training loop for TomOpt."""
    optimizer = create_optimizer(detector_params)
    
    # Warm-up phase for OptConfig
    if 'OptConfig' in callbacks:
        warmup_gradients = {}
        for param_name, param in detector_params.items():
            warmup_gradients[param_name] = 0.0
        # Accumulate gradients over a few fixed-parameter iterations
        for _ in range(callbacks['OptConfig'].warmup_steps):
            for volume in volumes:
                muon_batch = generate_muons()
                predictions = infer_tracks(muon_batch, volume, detector_params)
                loss = compute_loss(predictions, volume.ground_truth)
                loss.backward()
                for param_name, param in detector_params.items():
                    if param.grad is not None:
                        warmup_gradients[param_name] += param.grad
            optimizer.zero_grad()
        # Set learning rates based on average gradients
        for param_name, avg_grad in warmup_gradients.items():
            desired_change = callbacks['OptConfig'].get_desired_change(param_name)
            if avg_grad != 0:
                detector_params[param_name].lr = desired_change / avg_grad
            else:
                detector_params[param_name].lr = 0.01  # [G] Default fallback if gradient is zero

    for epoch in range(num_epochs):
        total_loss = 0.0
        volume_predictions = []  # For SpreadRangeLoss
        raw_predictions = []     # For LinearCorrection
        
        for volume in volumes:
            # 1. Muon Generation and Resampling
            muon_batch = generate_muons()
            if 'MuonResampler' in callbacks:
                while not all_muons_interact(muon_batch, volume):
                    muon_batch = generate_muons()
            
            # 2. Forward Pass (Scanning)
            predictions = infer_tracks(muon_batch, volume, detector_params)
            
            # 3. Callback Data Collection
            if 'SpreadRangeLoss' in callbacks:
                volume_predictions.append(predictions)
            if 'LinearCorrection' in callbacks:
                raw_predictions.append((predictions, volume.ground_truth))
            
            # 4. Compute Loss
            loss = compute_loss(predictions, volume.ground_truth)
            total_loss += loss.item()
            
            # 5. Backward Pass
            loss.backward()
            
            # 6. NoMoreNaNs Callback
            if 'NoMoreNaNs' in callbacks:
                for param in detector_params.values():
                    if param.grad is not None:
                        for i in range(len(param.grad)):
                            if is_nan(param.grad[i]):
                                param.grad[i] = 0.0
            
            # 7. Parameter Update
            optimizer.step()
            optimizer.zero_grad()
            
            # 8. PanelCentreing Callback
            if 'PanelCentreing' in callbacks:
                center_panels(detector_params, volume)
            
            # 9. LinearCorrection Callback (Re-fit after update)
            if 'LinearCorrection' in callbacks:
                callbacks['LinearCorrection'].refit_correction(raw_predictions)
        
        # 10. SpreadRangeLoss Callback (Compute aggregate loss prior to back-prop)
        if 'SpreadRangeLoss' in callbacks:
            loss = callbacks['SpreadRangeLoss'].compute_loss(volume_predictions)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        # 11. OneCycle Callback
        if 'OneCycle' in callbacks:
            callbacks['OneCycle'].update_learning_rate(optimizer, epoch, num_epochs)
            
        # 12. Logging and Saving
        if 'PanelMetricLogger' in callbacks:
            callbacks['PanelMetricLogger'].log(epoch, total_loss, detector_params)
        if 'EpochSave' in callbacks:
            callbacks['EpochSave'].save(detector_params, epoch)
```

### Parameters
*   **Learning Rate ($\gamma$):** Determined dynamically by `OptConfig` based on desired physical change (e.g., 1 cm/iteration) divided by average gradient [S1].
*   **Optimizer:** Standard PyTorch optimizers (SGD, Adam) [S1].
*   **Loss Function:** Purely performance-based; no balancing coefficients for cost are required [S1].
*   **Epochs:** Number of iterations specified by the user [S1].

### Edge Cases and Pitfalls
*   **NaN Gradients:** Invalid gradients can occur due to the complexity of muon propagation and reconstruction [S1]. The `NoMoreNaNs` callback is essential to prevent optimization termination [S1].
*   **Non-interacting Muons:** Muons may not interact with the passive volume, creating background noise [S1]. The `MuonResampler` callback addresses this by regenerating muons [S1].
*   **Geometric Instability:** Unconstrained panel movement can lead to divergent configurations [S1]. The `PanelCentreing` callback mitigates this by enforcing mean positions, though it limits the search space [S1].
*   **Loss Aggregation:** Some losses (e.g., "spread over range") require a population of predictions and cannot be computed per-muon or per-volume in isolation [S1]. The `SpreadRangeLoss` callback handles this aggregation [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of epochs and the number of volumes/muons per batch [S1]. The `MuonResampler` may introduce variable overhead depending on interaction probability [S1].
*   **Memory Complexity:** Linear with respect to the number of parameters and the batch size [S1]. `SpreadRangeLoss` and `LinearCorrection` require storing intermediate predictions/targets [S1].
*   **Strengths:** Stabilizes training in a noisy, stochastic environment; enforces physical constraints; provides interpretable learning rates; prevents common failure modes (NaNs, divergence) [S1].
*   **Limitations:** `PanelCentreing` restricts the diversity of detector configurations that can be explored; `MuonResampler` may be computationally expensive if interaction rates are low [S1].
*   **When to use:** When optimizing particle detector geometries using differentiable muon tomography simulations where stability and physical interpretability are critical [S1].
*   **When not to use:** When the detector configuration requires highly asymmetric or non-centered panel arrangements that `PanelCentreing` would suppress [S1].

## Background
TomOpt was introduced in the paper "TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography" [S1]. The method addresses the challenge of designing muon tomography detectors by treating detector parameters as learnable variables in a differentiable simulation pipeline [S1]. The callback system was developed to handle the specific numerical and physical challenges of this domain, such as the need for representative sampling of passive volumes and the stability of gradient-based optimization in the presence of complex scattering models [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
