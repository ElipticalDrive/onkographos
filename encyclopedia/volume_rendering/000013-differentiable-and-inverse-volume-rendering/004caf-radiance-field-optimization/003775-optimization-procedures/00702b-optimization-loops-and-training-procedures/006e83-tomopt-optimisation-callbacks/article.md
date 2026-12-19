# TomOpt Optimisation Callbacks

Also called: TomOpt Update Cycle, TomOpt callbacks, TomOpt fitting procedure, TomOpt training loop

## Overview
TomOpt Optimisation Callbacks are a modular system within the TomOpt framework that augments the basic differentiable optimization loop to stabilize training, manage physical constraints, and handle data-specific requirements for muon tomography detector design [S1]. The method integrates batch-level loss aggregation across multiple passive volumes and muon batches to ensure generalization and representative conditions [S1]. It provides procedural hooks to execute the optimization safely and maintain numerical stability [S1].

## How it works
The method defines a structured update cycle and a set of callable callbacks that modify the state of the optimization process between or during steps [S1].

### Inputs and Outputs
*   **Inputs:**
    *   A batch of passive volumes (geometries to be scanned) [S1].
    *   A batch of muon tracks (generated or sampled) [S1].
    *   Current detector parameters (e.g., panel positions, sizes, material properties) [S1].
    *   Configuration for the optimizer (e.g., PyTorch SGD or Adam) [S1].
*   **Outputs:**
    *   Updated detector parameters [S1].
    *   Loss values and diagnostic metrics [S1].
    *   Saved detector states (if `EpochSave` is active) [S1].

### Data Structures
The implementation relies on standard PyTorch tensors for parameters and gradients [G]. Specific callback states include:
*   **LinearCorrection State:** Stores raw predictions and targets collected during a volume batch to compute linear correction coefficients [S1].
*   **SpreadRangeLoss State:** Stores a population of predictions from the current volume batch to compute range-based loss metrics [S1].
*   **OptConfig State:** Stores average gradient magnitudes computed during a warm-up phase [S1].

### Numbered Steps
The core update cycle proceeds as follows [S1]:

1.  **Scanning (Per Volume):**
    *   Pass a batch of muons through a single passive volume [S1].
    *   Infer muon tracks through the volume using the current detector model [S1].
    *   Compute the loss for this volume [S1].
    *   *Note:* For computational efficiency, the total muon batch may be split into smaller sub-batches [S1].

2.  **Epoch Aggregation (Per Batch of Volumes):**
    *   Repeat the Scanning step for a batch of different passive volumes [S1].
    *   Aggregate the losses (sum or average) across all volumes in the batch [S1].
    *   This aggregate value constitutes the loss for the epoch [S1].

3.  **Callback Execution:**
    *   Before back-propagation, callbacks that require batch-wide statistics (e.g., `SpreadRangeLoss`) finalize their calculations [S1].
    *   Execute back-propagation to compute gradients with respect to detector parameters [S1].
    *   After back-propagation but before parameter updates, execute stability callbacks (e.g., `NoMoreNaNs`) [S1].
    *   Execute post-update callbacks (e.g., `PanelCentreing`, `LinearCorrection` re-fitting) [S1].

4.  **Parameter Update:**
    *   Apply the optimizer step (e.g., Adam, SGD) to update detector parameters using the computed gradients [S1].

5.  **Termination:**
    *   Repeat steps 1–4 for a specified number of epochs [S1].
    *   Optionally run validation epochs where parameters are not updated [S1].

### Formulas
*   **Learning Rate Calculation (OptConfig):**
    The learning rate $\gamma$ is calculated to achieve a desired physical update rate $\Delta_{\text{target}}$ based on the average gradient $\nabla\bar{p}$ observed during a warm-up phase:
    $$ \gamma = \frac{\Delta_{\text{target}}}{\nabla\bar{p}} $$
    Where $\Delta_{\text{target}}$ is in physical units (e.g., 1 cm) and $\nabla\bar{p}$ is the median/average gradient magnitude of the parameter $p$ [S1].

*   **Loss Function:**
    The loss is purely performance-based [S1]. No balancing coefficients between performance and cost are required because the detector budget is handled via rescaling panels to meet a fixed cost fraction [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tomopt_training_loop(detector_params, volume_batch, muon_batch, 
                         num_epochs, optimizer, callbacks):
    """
    Executes the TomOpt optimization cycle.
    
    Args:
        detector_params: Current state of detector parameters (tensors).
        volume_batch: List of passive volume definitions.
        muon_batch: List of muon track definitions.
        num_epochs: Total number of epochs to run.
        optimizer: PyTorch optimizer instance.
        callbacks: List of callback objects to execute.
    """
    # Source does not specify warm-up implementation details [S1]
    if 'OptConfig' in callbacks:
        warmup_gradients = collect_gradients_for_warmup(
            detector_params, volume_batch, muon_batch, 
            num_warmup_steps=10
        )
        optimizer.set_learning_rates_from_gradients(warmup_gradients)

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        batch_predictions = [] # For SpreadRangeLoss
        
        # Step 1 & 2: Scanning and Epoch Aggregation
        for volume in volume_batch:
            # Source does not specify muon propagation or track inference internals [S1]
            loss, predictions = scan_volume(
                detector_params, volume, muon_batch
            )
            
            # Collect predictions for batch-level losses
            batch_predictions.extend(predictions)
            epoch_loss += loss
            
            # Callback: SpreadRangeLoss (requires population of predictions)
            if 'SpreadRangeLoss' in callbacks:
                callbacks['SpreadRangeLoss'].update(predictions)
        
        # Average loss over the volume batch
        epoch_loss /= len(volume_batch)
        
        # Callback: SpreadRangeLoss (finalize loss value)
        if 'SpreadRangeLoss' in callbacks:
            epoch_loss = callbacks['SpreadRangeLoss'].finalize_loss(epoch_loss)
            
        # Callback: LinearCorrection (collect raw data for re-fitting)
        if 'LinearCorrection' in callbacks:
            callbacks['LinearCorrection'].collect_data(predictions)

        # Back-propagation
        epoch_loss.backward()
        
        # Callback: NoMoreNaNs (stability guard)
        if 'NoMoreNaNs' in callbacks:
            for param in detector_params:
                if torch.isnan(param.grad).any():
                    param.grad[torch.isnan(param.grad)] = 0.0
        
        # Step 4: Parameter Update
        optimizer.step()
        optimizer.zero_grad()
        
        # Callback: Post-update stabilizations
        if 'PanelCentreing' in callbacks:
            callbacks['PanelCentreing'].apply(detector_params)
            
        if 'LinearCorrection' in callbacks:
            callbacks['LinearCorrection'].refit_correction(detector_params)
            
        if 'OneCycle' in callbacks:
            callbacks['OneCycle'].step(epoch)
            
        # Callback: Diagnostics and Saving
        if 'PanelMetricLogger' in callbacks:
            callbacks['PanelMetricLogger'].log(epoch, epoch_loss, detector_params)
            
        if 'EpochSave' in callbacks:
            callbacks['EpochSave'].save(detector_params, epoch)

    return detector_params

def scan_volume(detector_params, volume, muons):
    """
    Simulates muon propagation and computes loss for a single volume.
    """
    # Source does not specify muon generation or interaction checking internals [S1]
    interacting_muons = []
    for muon in muons:
        # Regenerate muons until they interact with the volume [S1]
        interacting_muons.append(muon)
        
    # Source does not specify track inference internals [S1]
    tracks = infer_tracks(interacting_muons, detector_params)
    
    # Source does not specify loss computation internals [S1]
    loss = compute_performance_loss(tracks, volume)
    return loss, tracks

def collect_gradients_for_warmup(params, volumes, muons, num_steps):
    """
    Computes average gradients during a fixed-parameter warm-up phase.
    """
    total_grads = {p: torch.zeros_like(p) for p in params}
    for _ in range(num_steps):
        # Forward pass with fixed parameters (requires_grad=False for params)
        loss, _ = scan_volume(params, volumes, muons)
        loss.backward()
        
        for p in params:
            if p.grad is not None:
                total_grads[p] += p.grad
        optimizer.zero_grad()
        
    # Return averages
    for p in params:
        total_grads[p] /= num_steps
    return total_grads
```

### Parameters
*   **Loss Function:** Performance-based only. No cost balancing coefficients are used [S1].
*   **Optimizer:** Standard PyTorch optimizers (SGD, Adam) [S1].
*   **Learning Rate:** Determined dynamically by `OptConfig` based on desired physical update rates (e.g., 1 cm/iteration) [S1].
*   **Epochs:** User-specified number of iterations [S1].

### Edge Cases and Pitfalls
*   **NaN Gradients:** Due to the complexity of muon propagation and reconstruction, NaN gradients can occur [S1]. The `NoMoreNaNs` callback is required to zero these out before the optimizer step [S1].
*   **Non-interacting Muons:** Muons generated may not interact with the passive volume, creating background noise [S1]. The `MuonResampler` callback regenerates these until interaction is guaranteed [S1].
*   **Optimization Instability:** Unconstrained panel movement can lead to divergent configurations [S1]. The `PanelCentreing` callback stabilizes this by forcing panels above and below the volume to share a common mean x-y position [S1].
*   **Batch-dependent Losses:** Some loss metrics (e.g., "spread over range") require a population of predictions and cannot be computed per-volume [S1]. These require the `SpreadRangeLoss` callback to aggregate data across the volume batch [S1].

## Subtopics

### MuonResampler
Regenerates muons to ensure interaction with the passive volume, improving generation efficiency and removing background [S1].

### LinearCorrection
Implements a de-biasing process by collecting raw predictions/targets and re-fitting linear correction parameters after each detector update [S1].

### SpreadRangeLoss
Computes loss metrics that require a population of predictions by aggregating data across the volume batch before back-propagation [S1].

### NoMoreNaNs
Sets NaN gradients to zero after back-propagation to prevent optimization failure [S1].

### OptConfig
Dynamically sets learning rates based on desired physical update rates (e.g., cm/iteration) computed during a warm-up phase [S1].

### PanelCentreing
Stabilizes optimization by setting the mean x-y position for panels above and below the passive volume separately [S1].

### PanelMetricLogger
Provides real-time feedback on detector layout, loss history, and diagnostics [S1].

### EpochSave
Saves detector state after every update for recovery or selection [S1].

### OneCycle
Adapts learning rate and momentum according to a 1-cycle schedule for faster convergence [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of epochs and the number of volumes/muons per batch [S1]. The `MuonResampler` regenerates non-interacting muons until interaction is guaranteed [S1].
*   **Memory Complexity:** Proportional to the number of muons and volumes in the batch, plus storage for callback states (e.g., predictions for `SpreadRangeLoss`) [S1].
*   **Strengths:**
    *   Physically meaningful learning rate scaling via `OptConfig` [S1].
    *   Robustness to numerical instability via `NoMoreNaNs` and `PanelCentreing` [S1].
    *   Flexibility to augment the training loop without rewriting core modules [S1].
*   **Limitations:**
    *   `PanelCentreing` limits the originality of detector configurations that can be explored, restricting panels above/below the volume to a common x-y position [S1].
    *   Relies on approximate multiple Coulomb scattering for computational efficiency, which may impact precision [S1].
*   **When to use:** When optimizing detector parameters for muon tomography where physical constraints, numerical stability, and batch-level statistical losses are critical [S1].

## Background
TomOpt was introduced in a paper on differential optimization for task- and constraint-aware design of particle detectors in the context of muon tomography [S1]. The callback system was developed to address the specific challenges of optimizing detector geometry, such as handling non-interacting muons, stabilizing panel positions, and managing physical units in learning rate selection [S1]. It leverages standard PyTorch optimizers and back-propagation through the inference and hit-recording steps [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
