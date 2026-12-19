# Block Loading Badges

Also called: pending badge

## Overview
Block loading badges track the status of GPU upload queues for volume chunks, providing a visual or logical indicator of streaming progress [S1, unofficial]. Unlike traditional progress bars that measure completion against a static plan total, this method keys on the movement of the resident count, ensuring the indicator reflects actual data residency changes rather than requested work [S1, unofficial]. It solves the problem of misleading progress feedback in dynamic streaming scenarios where absent or empty bricks are skipped and eviction occurs [S1, unofficial].

## How it works
The method maintains a per-pane badge state that updates based on the actual number of resident chunks, rather than the total chunks requested by the streaming plan [S1, unofficial].

**Inputs and Outputs:**
- Input: Current resident chunk count, previously recorded high-water mark, and the set of chunks currently in the GPU upload queue [S1, unofficial].
- Output: A badge value (e.g., progress bar position) that only moves forward, representing the peak resident count achieved in the current session [S1, unofficial].

**Data Structures:**
- `resident_count`: Integer tracking the number of chunks currently resident in GPU memory.
- `high_water_mark`: Integer tracking the maximum `resident_count` observed since the start of the episode/session.
- `badge_value`: Integer or float representing the current progress state, derived from `high_water_mark`.

**Steps:**
1. **Initialize High-Water Mark:** At the start of an episode or session, set `high_water_mark` to the initial `resident_count` [S1, unofficial].
2. **Monitor Resident Count:** Continuously track the `resident_count` as chunks are loaded into GPU memory and evicted via LRU (Least Recently Used) policies [S1, unofficial].
3. **Update High-Water Mark:** If the current `resident_count` exceeds `high_water_mark`, update `high_water_mark` to the new `resident_count` [S1, unofficial].
4. **Calculate Badge Value:** The badge value is derived from `high_water_mark` and scaled against the chunks the stream actually asked for, not the plan total [S1, unofficial].
5. **Handle Absent/Empty Bricks:** Chunks that are absent or empty are never fetched and do not contribute to the `resident_count` or the badge progress [S1, unofficial].
6. **Count Against Actual Requests:** The badge progress is calculated against the chunks the stream actually asked for and successfully residented, not the total chunks defined in the initial plan [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BlockLoadingBadge:
    def __init__(self, initial_resident_count):
        self.high_water_mark = initial_resident_count
        self.current_resident_count = initial_resident_count

    def update_resident_count(self, new_count):
        """
        Called whenever the number of resident chunks changes.
        """
        self.current_resident_count = new_count
        # Update high-water mark if current count is higher
        if new_count > self.high_water_mark:
            self.high_water_mark = new_count

    def get_badge_value(self):
        """
        Returns the current badge value, which only increases.
        UI scaling should divide this by the actual requested chunk count, not the plan total.
        """
        return self.high_water_mark

    def reset_for_episode(self):
        """
        Resets the badge state for a new episode/session.
        """
        self.high_water_mark = self.current_resident_count
```

**Parameters:**
- `initial_resident_count`: The number of chunks resident at the start of the session.
- `badge_value`: The output value, typically normalized or scaled for UI display.

**Edge Cases and Pitfalls:**
- **LRU Eviction:** When chunks are evicted, `resident_count` decreases, but `high_water_mark` remains unchanged, preserving the forward-moving nature of the badge [S1, unofficial].
- **Absent/Empty Bricks:** These chunks are skipped during fetching and do not affect the badge progress, preventing stalls or misleading gaps in progress [S1, unofficial].
- **Plan vs. Actual:** The badge does not reflect the total plan size, which may be larger than the actual data fetched, ensuring accuracy in dynamic environments [S1, unofficial].

## Subtopics

### [GPU-CPU Upstreaming](10091-gpu-cpu-upstreaming.md)
GPU-CPU Upstreaming is a chunk management technique that prioritizes the transfer of volume subvolumes from CPU to GPU memory based on their immediate visibility during ray-casting. It solves the problem of inefficient memory usage by ensuring that only the most actively sampled subvolumes reside in VRAM, thereby reducing runtime memory requirements and enabling higher resolution rendering. It differs from its parent [Block Loading Badges](6011-block-loading-badges.md) by using ray-casting step counters for priority rather than resident count movement, and from [GPU-CPU Data Synchronization](6012-gpu-cpu-data-synchronization.md) by focusing on initial loading priority rather than bidirectional data consistency.

### View Distance Memory Calculation
View Distance Memory Calculation determines the maximum view distance supported by available system memory, based on chunk resident size and a memory share budget [S2, unofficial].

**Steps:**
1. **Get Available Memory:** Retrieve the available system memory from the OS. On Linux, read from `/proc/meminfo`; on Windows, use `GlobalMemoryStatusEx` [S2, unofficial].
2. **Fallback:** If available memory cannot be determined, return `MAX_VIEW_DIST` (64) as the default [S2, unofficial].
3. **Calculate Budget:** Compute the memory budget by multiplying available memory by `WORLD_MEMORY_SHARE` (0.55) [S2, unofficial].
4. **Calculate Affordable Chunks:** Divide the budget by `CHUNK_RESIDENT_BYTES` (262 * 1024 bytes) to determine the maximum number of chunks that can be resident [S2, unofficial].
5. **Calculate Radius:** Compute the view distance radius `r` from the number of affordable chunks using the formula $r = (\sqrt{\text{chunks}} - 1) / 2$ [S2, unofficial].
6. **Return Result:** Return `r` as an `i32` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_view_distance():
    # Standard OS call to get available memory [G]
    # Linux: read /proc/meminfo, Windows: GlobalMemoryStatusEx
    available_mem = get_os_available_memory()
    if available_mem is None:
        return 64
    budget = available_mem * 0.55
    affordable_chunks = budget / (262 * 1024)
    r = (math.sqrt(affordable_chunks) - 1) / 2
    return int(r)
```

**Parameters:**
- `MAX_VIEW_DIST`: Constant maximum view distance of 64 chunks (1024 blocks) [S2, unofficial].
- `CHUNK_RESIDENT_BYTES`: Measured cost per resident chunk, 262 * 1024 bytes (262 KB) [S2, unofficial].
- `WORLD_MEMORY_SHARE`: Fraction of available memory allocated to the world, 0.55 (55%) [S2, unofficial].

**Numbers:**
- At view distance 64, the loaded set is $(2 \times 64 + 1)^2 = 16641$ chunks, costing over 4 GB of RAM [S2, unofficial].

## Operating characteristics
- **Performance:** The method provides accurate, forward-moving progress feedback without the overhead of tracking the entire plan total [S1, unofficial].
- **Strengths:** Accurate reflection of actual data residency; handles dynamic loading and eviction gracefully; no misleading stalls from absent bricks [S1, unofficial].
- **Limitations:** Does not provide information about the total remaining work, only the peak progress achieved [S1, unofficial].
- **When to Use:** Ideal for streaming scenarios where resident count fluctuates and accurate progress feedback is critical [S1, unofficial].

## Background
Block loading badges were introduced in the niivue project to improve the user experience of streamed volume rendering [S1, unofficial]. The method addresses the limitations of traditional progress bars in dynamic streaming environments, where plan totals may not reflect actual data fetched [S1, unofficial]. It has been verified against fake clocks and live backends, ensuring robustness in real-world applications [S1, unofficial].

## Sources
[S1] feat(niivue): streamed multi-LOD rendering fixes, LOD compensation, budget plans, and block inspection, https://github.com/niivue/mono/pull/138, fetched 2026-10-27 (unofficial)
[S2] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
