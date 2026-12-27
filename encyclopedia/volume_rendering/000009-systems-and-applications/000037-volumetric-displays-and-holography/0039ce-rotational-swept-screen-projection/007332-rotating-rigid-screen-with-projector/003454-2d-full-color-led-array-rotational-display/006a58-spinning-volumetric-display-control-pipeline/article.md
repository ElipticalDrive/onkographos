# Spinning Volumetric Display Control Pipeline

Also called: LED Volumetric Display Serial Protocol, Volumetric Pattern Encoding

## Overview
This pipeline converts text-based volumetric patterns into polar coordinates, packs them into a serial data stream, and transmits them to an Arduino to drive a spinning 3D LED volumetric display [S1, unofficial]. It builds on [2D Full-Color LED Array Rotational Display](7246-2d-full-color-led-array-rotational-display.md) by providing the host-side control logic that parses text patterns, transforms coordinates, and handles raw serial transmission to the embedded controller [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
1. **Configuration File:** Text file containing `vol_slices`, `vol_layers`, `vol_radius`, `display_wipe`, `serialport`, and `baudrate` [S1, unofficial].
2. **Pattern File:** Text file defining the 3D shape in one of three modes: `TOPDOWN`, `FRONTBACK`, or `OUTSIDEIN` [S1, unofficial]. Active voxels are marked with `'0'`, and in `FRONTBACK` mode, `'E'` marks a line break [S1, unofficial].

**Outputs:**
* A raw binary serial stream sent to the Arduino via the specified serial port [S1, unofficial].

### Data Structures

**Configuration Globals:**
* `vol_slices`: `int`. Number of angular divisions for the spinning display [S1, unofficial].
* `vol_layers`: `int`. Number of vertical layers in the volumetric display [S1, unofficial].
* `vol_radius`: `int`. Maximum radial extent of the display, excluding the center point [S1, unofficial].
* `display_wipe`: `uint8_t`. Initial wipe command [S1, unofficial].
* `serialport`: `char[32]`. Port identifier (e.g., "/dev/tty.usbserial" or "COM1") [S1, unofficial].
* `baudrate`: `int`. Serial communication speed [S1, unofficial].

**Coordinate Objects:**
* `CartPnt`: Stores `height` (int), `x` (int), `y` (int) [S1, unofficial].
* `PolPnt`: Stores `height` (int), `slice` (int), `radius` (int), `deg` (int) [S1, unofficial].

**Serial Data Buffer:**
* `serialData`: 2D array of `uint16_t` with dimensions `[360][vol_layers]` [S1, unofficial].
* Indexed as `serialData[slice][height]` [S1, unofficial].
* Each `uint16_t` acts as a bitmask representing active LEDs at a specific slice and height [S1, unofficial].

### Steps

1. **Parse Configuration:** Read `config.txt` to initialize global variables `vol_slices`, `vol_layers`, `vol_radius`, `display_wipe`, `serialport`, and `baudrate` [S1, unofficial].
2. **Parse Pattern File:** Read the mode string (`TOPDOWN`, `FRONTBACK`, or `OUTSIDEIN`) [S1, unofficial]. For `TOPDOWN`/`FRONTBACK` modes, iterate grid coordinates, read character markers, and collect active points [S1, unofficial]. For `FRONTBACK`, handle `'E'` markers as line breaks [S1, unofficial]. For `OUTSIDEIN`, iterate radius, height, and slice indices directly, and create a `PolPnt` if the marker is `'0'` [S1, unofficial]. Convert all `CartPnt` objects to `PolPnt` objects using the coordinate transformation formulas [S1, unofficial].
3. **Pack Serial Data:** Initialize `serialData` array to zero [S1, unofficial]. For each `PolPnt`, calculate the radius bitmask `data = 2^(vol_radius - (radius - 1))` and update the buffer via `serialData[polPnt.slice][polPnt.height] |= data` [S1, unofficial].
4. **Transmit Data:** Open serial port with 8N1 settings, raw mode, and no flow control [S1, unofficial]. Send `display_wipe` (1 byte) [S1, unofficial]. Iterate through `serialData` by slice index `i` and layer index `j` [S1, unofficial]. For each non-zero `serialData[i][j]`, send 2 bytes of data, followed by 1 byte of slice index `i`, and 1 byte of layer index `j` [S1, unofficial]. Pause for 1 second every 20 bytes transmitted [S1, unofficial]. Close serial port [S1, unofficial].

### Formulas

**Cartesian to Polar Slice:**
$$ \text{slice} = \left\lfloor \frac{\text{atan2}(y, x) \times 180}{\pi} \right\rfloor \times \frac{\text{vol\_slices}}{360.0} $$
If $\text{slice} < 0$, then $\text{slice} = \text{slice} + \text{vol\_slices}$ [S1, unofficial].

**Cartesian to Polar Radius:**
$$ \text{radius} = \text{round}\left(\sqrt{x^2 + y^2}\right) $$ [S1, unofficial].

**Radius Bitmask Encoding:**
$$ \text{data} = 2^{(\text{vol\_radius} - (\text{radius} - 1))} $$ [S1, unofficial].

### Parameters

* **vol_slices:** Number of angular divisions for the spinning display [S1, unofficial].
* **vol_layers:** Number of vertical layers in the volumetric display [S1, unofficial].
* **vol_radius:** Maximum radial extent of the display, excluding the center point [S1, unofficial].
* **baudrate:** Serial communication speed. Supported values: 4800, 9600, 14400, 19200, 28800, 38400, 57600, 115200 [S1, unofficial].
* **display_wipe:** A single byte command sent at the start to clear the display [S1, unofficial].

### Edge Cases and Pitfalls

* **Radius Overflow:** The radius encoding uses `pow(2, ...)` cast to `int` [S1, unofficial]. If `radius` exceeds `vol_radius` or is 0, the exponent becomes negative or large, potentially causing overflow or incorrect bitmasks [S1, unofficial]. The code assumes `radius` is in `[1, vol_radius]` [S1, unofficial].
* **Serial Framing:** The transmission uses raw binary writes without framing or checksums [S1, unofficial]. The Arduino expects exact byte sequences: 2 bytes data, 1 byte slice, 1 byte layer per active voxel [S1, unofficial].
* **Precision:** The slice calculation uses floating-point arithmetic for `atan2` and division [S1, unofficial]. Integer truncation occurs after multiplication by `vol_slices/360.0` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import struct
import time

# Global configuration
vol_slices = 360
vol_layers = 10
vol_radius = 5
display_wipe = 0x00
serialport = "/dev/ttyUSB0"
baudrate = 115200

def parse_config(config_path):
    # Standard key-value config reader [G]
    config = {}
    with open(config_path, 'r') as f:
        for line in f:
            if '=' in line:
                key, val = line.strip().split('=', 1)
                config[key.strip()] = val.strip()
    global vol_slices, vol_layers, vol_radius, display_wipe, serialport, baudrate
    vol_slices = int(config.get('vol_slices', 360))
    vol_layers = int(config.get('vol_layers', 10))
    vol_radius = int(config.get('vol_radius', 5))
    display_wipe = int(config.get('display_wipe', 0))
    serialport = config.get('serialport', '/dev/ttyUSB0')
    baudrate = int(config.get('baudrate', 115200))

def cartesian_to_polar(x, y, height, vol_slices, vol_radius):
    slice_idx = int(math.floor((math.atan2(y, x) * 180 / math.pi) * (vol_slices / 360.0)))
    if slice_idx < 0:
        slice_idx += vol_slices
    radius = int(round(math.sqrt(x**2 + y**2)))
    return height, slice_idx, radius

def pack_serial_data(pattern_points, vol_slices, vol_layers, vol_radius):
    # Initialize 2D array [360][vol_layers] with 0
    serial_data = [[0 for _ in range(vol_layers)] for _ in range(360)]
    
    for height, slice_idx, radius in pattern_points:
        # Clamp radius to valid range [1, vol_radius] to prevent overflow
        if radius < 1:
            radius = 1
        if radius > vol_radius:
            continue
            
        # Encode radius into bitmask: data = 2^(vol_radius - (radius - 1))
        exponent = vol_radius - (radius - 1)
        data = int(2**exponent)
        
        # Merge into buffer using bitwise OR
        serial_data[slice_idx][height] |= data
        
    return serial_data

def transmit_serial_data(serial_data, serialport, baudrate, display_wipe):
    # Open serial port in raw binary mode (8N1, no flow control) [G]
    with open(serialport, 'wb') as f:
        # Send display wipe (1 byte)
        f.write(bytes([display_wipe]))
        
        total_bytes = 1
        for slice_idx in range(360):
            for layer_idx in range(vol_layers):
                data_val = serial_data[slice_idx][layer_idx]
                if data_val != 0:
                    # Send 2 bytes data (little-endian uint16_t)
                    f.write(struct.pack('<H', data_val))
                    # Send 1 byte slice index
                    f.write(bytes([slice_idx]))
                    # Send 1 byte layer index
                    f.write(bytes([layer_idx]))
                    
                    total_bytes += 4
                    # Pause for 1 second every 20 bytes
                    if total_bytes % 20 == 0:
                        time.sleep(1)

def main():
    parse_config("config.txt")
    
    # Example pattern points (height, slice, radius)
    # In reality, these are parsed from a text file according to the mode
    pattern_points = [
        (0, 0, 1),
        (1, 10, 2),
        (2, 20, 3)
    ]
    
    serial_data = pack_serial_data(pattern_points, vol_slices, vol_layers, vol_radius)
    transmit_serial_data(serial_data, serialport, baudrate, display_wipe)

if __name__ == "__main__":
    main()
```

## Operating characteristics

* **Time Complexity:** Parsing is $O(N)$ where $N$ is the number of active voxels [G]. Packing is $O(N)$ [G]. Transmission is $O(N)$ but dominated by I/O latency and the 1-second pause every 20 bytes [G].
* **Memory Complexity:** $O(\text{vol\_slices} \times \text{vol\_layers})$ for the `serialData` buffer [G]. For typical values (360 slices, 10 layers), this is 7200 `uint16_t` entries, which is negligible [G].
* **Performance:** The bottleneck is the serial transmission speed and the explicit pauses [G]. At 115200 baud, transmitting 4 bytes takes ~0.35 ms [G]. However, the 1-second pause every 20 bytes (80 bytes of data) dominates the runtime [G].
* **Strengths:** Simple implementation, low hardware requirements (Arduino + shift registers), deterministic output [G].
* **Limitations:** Static patterns only (no dynamic animation without re-transmission), low bandwidth due to serial protocol, no error checking, fixed resolution based on configuration [G].
* **When to use:** For simple, static 3D LED displays where cost and simplicity are prioritized over dynamic content or high resolution [G].
* **When not to use:** For real-time interactive applications, high-resolution displays, or scenes requiring frequent updates [G].

## Background

The method is implemented in the `vol_display` repository [S1, unofficial]. It uses a computer-end interpreter to convert text shapes to byte strings and an Arduino-end sketch to drive LEDs via daisy-chained shift registers [S1, unofficial]. The serial communication library is based on work by Tod E. Kurt (2006–2013) [S1, unofficial].

## Sources

[S1] YangR13/vol_display, https://github.com/YangR13/vol_display, fetched 2026-10-26 (unofficial)
