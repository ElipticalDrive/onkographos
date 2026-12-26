# Equal-Event Event Binning

Also called: Temporal blur prior binning

## Overview
Equal-Event Event Binning divides an event stream into bins containing an equal number of events to leverage the temporal blur prior for event loss optimization in HDR NeRF training [S1]. It sets itself apart from uniform time-step binning by adapting bin boundaries to event density, ensuring that each bin contributes equally to the temporal integration of the blur model [S1].

## How it works
**Inputs:**
- Event stream $B(t_{\text{start}}, t_{\text{end}})$, a list of events sorted by timestamp [S1].
- Number of bins $b$ [S1].

**Outputs:**
- A sequence of $b$ bins $B(t_i, t_{i+1})$ for $i=0 \dots b-1$, where $t_0 = t_{\text{start}}$ and $t_b = t_{\text{end}}$ [S1].
- For each bin, the timestamps and polarities of the first and last triggered events at each pixel are extracted for calibration [S1].

**Data Structures:**
- The event stream is stored as a list of tuples or objects: `(timestamp, x, y, polarity)` [G].
- Bins are represented by their start and end timestamps $(t_i, t_{i+1})$ [G].
- Per-pixel metadata for a bin $i$ includes:
  - $t_{\text{first}}^i$: Timestamp of the first event in bin $i$ at a specific pixel [S1].
  - $t_{\text{last}}^i$: Timestamp of the last event in bin $i$ at a specific pixel [S1].
  - $p_{\text{first}}^i$: Polarity of the first event in bin $i$ [S1].
  - $p_{\text{last}}^i$: Polarity of the last event in bin $i$ [S1].

**Steps:**
1. **Set Boundaries:** Define $t_0 = t_{\text{start}}$ and $t_b = t_{\text{end}}$ [S1].
2. **Determine Intermediate Boundaries:** Find time points $t_1, \dots, t_{b-1}$ such that each bin $B(t_i, t_{i+1})$ contains an equal number of events [S1].
3. **Extract Per-Pixel Extremes:** For each bin $i$ and each pixel $(x,y)$ that has events in this bin:
   - Identify the event with the minimum timestamp as the "first" event. Record its timestamp $t_{\text{first}}^i$ and polarity $p_{\text{first}}^i$ [S1].
   - Identify the event with the maximum timestamp as the "last" event. Record its timestamp $t_{\text{last}}^i$ and polarity $p_{\text{last}}^i$ [S1].
   - If a pixel has no events in bin $i$, the calibration function handles the missing values by returning a default offset [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def equal_event_binning(events, b):
    """
    events: list of (timestamp, x, y, polarity), sorted by timestamp.
    b: number of bins.
    Returns: list of bins, where each bin is a dict with 'start_time', 'end_time',
             and 'pixel_extremes' (dict mapping (x,y) to {'t_first', 't_last', 'p_first', 'p_last'}).
    """
    n = len(events)
    if n == 0:
        return []
    
    k = n // b  # Target events per bin; assumes n is divisible by b per method definition [S1]
    bins = []
    
    for i in range(b):
        start_idx = i * k
        end_idx = (i + 1) * k if i < b - 1 else n
        
        # Boundary timestamps: t_i is the timestamp of the first event in bin i
        # t_{i+1} is the timestamp of the last event in bin i (or stream end for last bin)
        t_i = events[start_idx][0]
        t_i_plus_1 = events[end_idx - 1][0] if i < b - 1 else events[-1][0]
        
        pixel_extremes = {}
        for ts, x, y, p in events[start_idx:end_idx]:
            key = (x, y)
            if key not in pixel_extremes:
                pixel_extremes[key] = {
                    't_first': ts, 't_last': ts,
                    'p_first': p, 'p_last': p
                }
            else:
                if ts > pixel_extremes[key]['t_last']:
                    pixel_extremes[key]['t_last'] = ts
                    pixel_extremes[key]['p_last'] = p
                if ts < pixel_extremes[key]['t_first']:
                    pixel_extremes[key]['t_first'] = ts
                    pixel_extremes[key]['p_first'] = p
        
        bins.append({
            'index': i,
            'start_time': t_i,
            'end_time': t_i_plus_1,
            'pixel_extremes': pixel_extremes
        })
        
    return bins
```

**Parameters:**
- $b$: Number of bins. Typical values for $b$ are not given in the sources. [S1]

**Edge Cases and Pitfalls:**
- **Boundaries:** $t_0$ and $t_b$ are fixed to the start and end of the entire stream. Intermediate $t_i$ values are determined by event counts, not time intervals [S1].
- **Degenerate Input:** If the event stream is empty, no bins are created. If a pixel has no events in a bin, the conditional function $\phi$ returns 0.5 for the missing terms, preventing undefined arithmetic [S1].

## Subtopics

### Event Calibration Function
Computes the photometric quantity calibration offset for an event bin $B(t_i, t_{i+1})$ using the first and last triggered events at each pixel [S1]. It sets itself apart by using a conditional function $\phi$ that checks for adjacent events and polarity consistency to determine the offset [S1]. Choose this when integrating event data into the NeRF loss to account for temporal blur and exposure [S1].

**Formula:**
$$h(B(t_i, t_{i+1})) = \phi\left(\frac{t_{i+1}-t_{\text{last}}^i}{t_{\text{first}}^{i+1}-t_{\text{last}}^i}, p_{\text{first}}^{i+1}\right) - \phi\left(\frac{t_i-t_{\text{last}}^{i-1}}{t_{\text{first}}^i-t_{\text{last}}^{i-1}}, p_{\text{first}}^i\right)$$

$$\phi(z, p_{\text{first}}^i) = \begin{cases} z p_{\text{first}}^i & \text{if } p_{\text{first}}^i = p_{\text{last}}^{i-1} \\ 0 & \text{if } p_{\text{first}}^i \neq p_{\text{last}}^{i-1} \\ 0.5 & \text{if } \nexists p_{\text{first}}^i \lor \nexists p_{\text{last}}^{i-1} \end{cases}$$

**Parameters:**
- $t_{\text{first}}^i, t_{\text{last}}^i$: Start and end times of the first/last event in bin $i$ at a specific pixel [S1].
- $p_{\text{first}}^i, p_{\text{last}}^i$: Polarities of those events [S1].
- $z$: The normalized time ratio passed to $\phi$ [S1].

**Pitfalls:**
- The $(x,y)$ coordinates are omitted from the equations because the operation is identical for all pixels, but the values $t_{\text{first}}, t_{\text{last}}, p_{\text{first}}, p_{\text{last}}$ are pixel-specific [S1].
- If adjacent events do not exist (e.g., at the start or end of the stream, or if a pixel has no events in bin $i-1$ or $i+1$), the function returns 0.5 [S1].
- Polarity mismatch between adjacent bins results in a zero contribution for that term [S1].

## Operating characteristics
- **Time Complexity:** $O(N)$ to sort and split the event stream, where $N$ is the total number of events [G]. Per-pixel extraction is also $O(N)$ in total across all bins [G].
- **Memory Complexity:** $O(N)$ to store the event stream and bin metadata [G].
- **Measured Performance:** The method achieves better performance in HDR NeRF training compared to uniform binning by leveraging the temporal blur prior [S1].
- **Strengths:** Adapts to varying event densities, ensuring consistent statistical contribution from each bin [G].
- **Limitations:** Requires sorted events and careful handling of edge cases where adjacent events or polarities are missing [G].
- **When to Use:** Used for HDR NeRF training from single-exposure images and events to leverage the temporal blur prior in event distribution [S1].
- **When Not to Use:** When real-time processing is critical and sorting events is too expensive, or when event data is sparse and uniform time bins are sufficient [G].

## Background
Originated in the context of HDR NeRF training from single-exposure images and events, specifically in the "Seeing through Light and Darkness" paper [S1]. It builds on the E3 NeRF method [S1], which first leveraged the temporal blur prior in event distribution for event loss optimization. The method is used in sensor-physics grounded deblurring HDR NeRF frameworks to improve novel view synthesis performance [S1].

## Sources
[S1] Seeing through Light and Darkness: Sensor-Physics Grounded Deblurring HDR NeRF from Single-Exposure Images and Events, https://arxiv.org/abs/2601.15475v4, fetched 2026-10-26
