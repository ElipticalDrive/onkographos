# Brick Distribution Optimization

Also called: Device Brick Distribution, Load Balancing via Brick Swapping

## Overview
Brick Distribution Optimization is an optimization step where devices swap bricks to maximize the minimum distance between bricks assigned to any single device, using a quality function based on pairwise distances [S1]. It addresses uneven rendering workloads caused by clustered brick assignments [S1]. Unlike its sibling [Homogeneous Brick Optimization](5151-homogeneous-brick-optimization.md), which reduces memory overhead for uniform data, this method focuses on computational load distribution by ensuring bricks on each device are spatially dispersed [S1].

## How it works
The method operates in two phases: an initial random distribution followed by an iterative optimization loop that swaps bricks between device pairs to improve a global quality metric [S1].

### Inputs and Outputs
- **Inputs**: A set of devices, a set of bricks, and an initial assignment map produced by the initialization step [S1]. Each device has a capacity limit [S1].
- **Outputs**: An updated assignment map where bricks are swapped to maximize the pairwise distance metric [S1].

### Data Structures
- **Device List**: A list of device objects, each containing a set of assigned bricks and a capacity limit [S1].
- **Brick List**: A list of brick objects, each containing its spatial coordinates and an identifier [S1].
- **Assignment Map**: A mapping from device ID to a set of brick IDs [S1].

### Quality Function
The quality of a distribution for a device $d$ is defined as the sum of the distances between all pairs of bricks assigned to that device [S1]. The square root of the distance is used to penalize clustered small distances more heavily than large ones, promoting a uniform spread [S1].

$$q(d) = \sum_{b0 \in B(d)} \sum_{b1 \in B(d)} \sqrt{|b0 - b1|}$$

Where:
- $B(d)$ is the set of bricks assigned to device $d$ [S1].
- $|b0 - b1|$ is the distance between brick $b0$ and brick $b1$ [S1].
- The total quality for a pair of devices is the sum of their individual qualities [S1].

### Algorithm Steps

#### 1. Brick Distribution Initialization
Before optimization, bricks are distributed randomly but fairly to ensure no brick is assigned twice and capacity constraints are respected [S1].

1. Shuffle the list of devices and the list of bricks randomly [S1].
2. Initialize indices $b=0$ (brick index) and $d=0$ (device index) [S1].
3. Initialize `attemptingInsertSince` to $-1$ [S1].
4. Loop while both device and brick lists are not empty:
   - Attempt to insert `bricks[b]` into `deviceBricks[devices[d]]` [S1].
   - If insertion is successful:
     - Increment $b$ [S1].
     - If `devices[d]` is now full (size == capacity):
       - Erase `devices[d]` from the device list [S1].
       - Decrement $d$ [S1].
   - If insertion fails:
     - Handle pending insertion:
       - If $d \neq -1$ and $d == \text{attemptingInsertSince}$:
         - The brick cannot be inserted anywhere. Erase `bricks[b]` from the brick list [S1].
         - Clear `attemptingInsertSince` (set to $-1$) [S1].
       - If $d == -1$:
         - Set `attemptingInsertSince = d` to start a new attempt [S1].
     - Increment $d$ [S1].
     - If $d$ reaches `devices.size()`:
       - Reset $d=0$ [S1].
       - If `attemptingInsertSince == -1` (no pending brick), shuffle the device list [S1].
     - If $b$ reaches `bricks.size()`:
       - Reset $b=0$ [S1].
       - Shuffle the brick list [S1].

#### 2. Brick Distribution Optimization
Iteratively swap bricks between device pairs to maximize the quality function [S1].

1. Set `stable = false` [S1].
2. Loop while `stable` is false:
   - Set `stable = true` [S1].
   - For each pair of devices $(d_0, d_1)$ where $d_0 \neq d_1$:
     - Calculate `baseQuality` = $q(d_0) + q(d_1)$ [S1].
     - Initialize `bestQuality` = `baseQuality` [S1].
     - Initialize `bestSwap` = `None` [S1].
     - For each brick $b_0$ in $B(d_0)$:
       - For each brick $b_1$ in $B(d_1)$:
         - Create temporary sets `tmp0` and `tmp1` as copies of $B(d_0)$ and $B(d_1)$ [S1].
         - Remove $b_0$ from `tmp0` [S1].
         - Attempt to insert $b_1$ into `tmp0`. If insertion fails (duplicate), continue to next pair [S1].
         - Remove $b_1$ from `tmp1` [S1].
         - Attempt to insert $b_0$ into `tmp1`. If insertion fails (duplicate), continue to next pair [S1].
         - Calculate `newQuality` = $q(\text{tmp0}) + q(\text{tmp1})$ [S1].
         - If `newQuality` > `baseQuality`:
           - Update `bestQuality` = `newQuality` [S1].
           - Record `bestSwap` = $(b_0, b_1)$ [S1].
     - If `bestQuality` > `baseQuality`:
       - Perform the swap:
         - Erase `bestSwap[0]` from $B(d_0)$ [S1].
         - Erase `bestSwap[1]` from $B(d_1)$ [S1].
         - Insert `bestSwap[1]` into $B(d_0)$ [S1].
         - Insert `bestSwap[0]` into $B(d_1)$ [S1].
       - Set `stable = false` [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_quality(bricks):
    """
    Calculates the quality metric for a set of bricks.
    q(d) = sum(sqrt(|b0 - b1|)) for all pairs in bricks.
    """
    quality = 0.0
    n = len(bricks)
    for i in range(n):
        for j in range(n):
            # Euclidean distance between brick centers
            dist = 0.0
            for k in range(3):
                diff = bricks[i].center[k] - bricks[j].center[k]
                dist += diff * diff
            quality += dist ** 0.5
    return quality

def optimize_brick_distribution(devices, bricks):
    """
    Optimizes brick distribution by swapping bricks between devices.
    devices: list of device objects, each with .bricks (set) and .capacity (int)
    bricks: list of brick objects, each with .id and .center
    """
    stable = False
    while not stable:
        stable = True
        # Iterate over all unique pairs of devices
        for i in range(len(devices)):
            for j in range(i + 1, len(devices)):
                d0 = devices[i]
                d1 = devices[j]
                
                base_quality = calculate_quality(d0.bricks) + calculate_quality(d1.bricks)
                best_quality = base_quality
                best_swap = None
                
                # Iterate over all brick pairs between the two devices
                for b0 in list(d0.bricks):
                    for b1 in list(d1.bricks):
                        # Create temporary sets for simulation
                        tmp0 = set(d0.bricks)
                        tmp1 = set(d1.bricks)
                        
                        # Remove b0 from tmp0 and try to add b1
                        tmp0.remove(b0)
                        if b1 in tmp0:
                            continue # Duplicate would occur in d0
                        tmp0.add(b1)
                        
                        # Remove b1 from tmp1 and try to add b0
                        tmp1.remove(b1)
                        if b0 in tmp1:
                            continue # Duplicate would occur in d1
                        tmp1.add(b0)
                        
                        new_quality = calculate_quality(tmp0) + calculate_quality(tmp1)
                        
                        if new_quality > best_quality:
                            best_quality = new_quality
                            best_swap = (b0, b1)
                
                # Perform swap if beneficial
                if best_swap is not None:
                    b0, b1 = best_swap
                    d0.bricks.remove(b0)
                    d1.bricks.remove(b1)
                    d0.bricks.add(b1)
                    d1.bricks.add(b0)
                    stable = False

def initialize_brick_distribution(devices, bricks):
    """
    Initializes brick distribution randomly but fairly.
    """
    import random
    
    # Shuffle devices and bricks
    random.shuffle(devices)
    random.shuffle(bricks)
    
    b_idx = 0
    d_idx = 0
    attempting_insert_since = -1
    
    while devices and bricks:
        inserted = False
        current_device = devices[d_idx]
        current_brick = bricks[b_idx]
        
        # Attempt insertion
        if current_brick.id not in current_device.bricks:
            if len(current_device.bricks) < current_device.capacity:
                current_device.bricks.add(current_brick.id)
                inserted = True
        
        if inserted:
            b_idx += 1
            if len(current_device.bricks) == current_device.capacity:
                # Device is full, remove from list
                devices.pop(d_idx)
                d_idx -= 1 # Adjust index after pop
        else:
            # Insertion failed
            if d_idx != -1 and d_idx == attempting_insert_since:
                # Brick cannot be inserted anywhere
                bricks.pop(b_idx)
                attempting_insert_since = -1
            elif d_idx == -1:
                # Start new attempt
                attempting_insert_since = d_idx
            
            d_idx += 1
            if d_idx >= len(devices):
                d_idx = 0
                if attempting_insert_since == -1:
                    random.shuffle(devices)
            
            if b_idx >= len(bricks):
                b_idx = 0
                random.shuffle(bricks)
```

### Parameters and Edge Cases
- **Distance Metric**: Euclidean distance is used [S1].
- **Capacity Constraints**: Devices have a maximum brick capacity [S1]. Initialization respects this, and optimization assumes the initial assignment respects capacity [S1]. Swaps do not change the number of bricks per device, so capacity constraints remain satisfied [S1].
- **Duplicate Prevention**: Swaps are only valid if they do not result in duplicate bricks on a device [S1]. The algorithm checks for this before accepting a swap [S1].
- **Convergence**: The algorithm terminates when a full pass over all device pairs results in no swaps [S1]. This is guaranteed because the quality function is bounded and strictly increases with each swap [S1].

## Subtopics

### Brick Distribution Initialization
An algorithm to distribute bricks to devices randomly but fairly, ensuring no brick is assigned to a device twice and devices do not exceed capacity, while maximizing the minimum distance between bricks on a device [S1]. It shuffles devices and bricks, then iteratively attempts to insert bricks into devices, shuffling lists when indices wrap around [S1]. If a brick cannot be inserted after a full cycle, it is discarded [S1]. Devices are removed from the list when full [S1]. This provides a balanced starting point for the optimization step [S1].

## Operating characteristics
Not given in the sources.

## Background
Brick Distribution Optimization was introduced in the context of distributed volume rendering to address load imbalance issues [S1]. It builds on the idea of using spatial distribution as a proxy for computational load [S1]. The method is similar to point swapping procedures used for optimizing point clusters [S1]. It is part of a broader strategy of load balancing in distributed rendering systems, where data redundancy and smart assignment are used to improve performance [S1].

## Sources
[S1] Load Balancing Utilizing Data Redundancy in Distributed Volume Rendering, https://diglib7.eg.org/items/80fcd467-63bd-4107-be7d-1ac2e99cfe0e, fetched 2026-12-26
