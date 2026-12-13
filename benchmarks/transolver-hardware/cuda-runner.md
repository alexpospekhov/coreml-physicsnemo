# Transolver Surface CUDA comparison

Run on a dedicated NVIDIA GPU with a CUDA build of PyTorch, NVIDIA PhysicsNeMo 2.1.1, NumPy and nvidia-ml-py. This kit contains the same model weights and 1,024-point surface input used on the M3 Max, along with its measured single-worker reference. Check file integrity after extraction and run:

```sh
sha256sum -c SHA256SUMS
python benchmarks/transolver-hardware/cuda.py surface.mdlus run_197.json cuda-result.json
```

The CUDA worker times batch-one FP16 predictions with synchronization and records NVML device energy where the driver exposes the cumulative counter. Keep the GPU model, driver, precision, per-trial latencies, accuracy and measured energy domain together. For a whole-system energy comparison, record system power during the same measurement windows on the NVIDIA machine.

The input is an adaptation of DrivAerML run_197 by N. Ashton and coauthors, under CC BY-SA 4.0. The selection and reference outputs correspond to the 1,024 surface sites recorded in the JSON. The NVIDIA Transolver checkpoint is redistributed with its publisher card and NVIDIA Open Model Agreement. The source revision is 96477aeb86d24c26ccf0797bca1b3851268017d0. Script licensing is in licenses/Apache-2.0.txt.

After recording, run `python benchmarks/transolver-hardware/compare.py apple-reference.json cuda-result.json comparison.json`. The join checks hashes for the source weights, case and both packed FP16 arrays. It checks the elapsed window against synchronized predictions and validates reported joules against both NVML counter readings. It outputs latency ratios by Apple compute policy and labels the different energy domains. The input-parity receipt includes a functional run of the half-precision graph on PyTorch MPS, a separate backend from CUDA.

### Gross system energy with external meters

Record timestamped AC input power for the complete Mac system and complete CUDA host throughout their respective trials. Use comparable calibrated meters and synchronize the meter clocks to each benchmark host. Keep the Mac plugged in and avoid battery charging/discharging or quantify that contribution. Document display/peripheral load and other users of each system.

For each machine supply a CSV with columns `utc_epoch_s,watts` and a JSON descriptor with `domain` set to `whole-system-ac-input`, `sample_type` set to `point_power_W`, and fields `meter_id`, `host_id`, `clock_alignment`, `csv`, `csv_sha256` and `max_gap_seconds`. Relative CSV paths resolve beside the descriptor. Capture a measurement before and after every prediction window. Choose a maximum allowed gap based on the meter cadence; gaps exceeding one quarter of a prediction window are rejected. Rerun both workloads under metering for new comparisons, using the timestamps from those exact runs.

Pass `--apple-meter mac.json --cuda-meter nvidia.json` to compare.py. It integrates the linearly interpolated power trace to the exact window endpoints and divides by the completed predictions. The report retains the window-level joules, sample provenance and direction of each ratio. Window durations are four seconds or longer. Short-window integration requires a meter whose actual sampling and internal filtering resolve that interval.
