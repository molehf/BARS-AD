# BARS-AD

BARS-AD applies a per-decision upload budget to multivariate time-series anomaly detection. The Python implementation constructs a normal dependency graph, ranks motifs under a budget on unique variables, scores the uploaded residuals, and updates the next decision using node evidence and observed relation drift. The public release covers the method interface. The full paper benchmark workflow is managed separately.

## Installation

From the repository root, install the dependencies in a Python 3.8 or newer environment.

    python -m pip install -r requirements.txt

## Python interface

`from barsad import BarsAD`

| Interface | Contract |
| --- | --- |
| `BarsAD(window_length=..., hop=..., budget=...)` | Supply the history length, stride, and maximum number of unique variables per decision. Optional keyword arguments include `graph_threshold`, `warmup`, `reconstruction_epochs`, `reconstruction_seed`, `training_budget`, and `reference_limit`. |
| `fit(normal)` | Fit on a finite numeric array of shape `(samples, variables)` with at least `warmup + window_length` rows. Remove columns that are constant in this segment, and use the same remaining columns in the same order for all calls. |
| `calibrate(normal, quantile=..., min_cell=...)` | Optionally fit fusion statistics and quantile alarms on a separate normal segment supplied by the caller. |
| `score_windows(observations)` | Return one dictionary per decision, with `start` and `end` sample offsets for the half-open window, zero-based `nodes`, `observed_edges`, three channel scores, and estimated application-layer `application_bytes`. After calibration, records also contain `fused_score`, `threshold`, and `alarm`. The threshold and alarm are `None` when calibration has no supported threshold at the window's length. |

Each calibration or scoring call starts an independent segment. The caller supplies and prepares the arrays. The implementation runs on CPU.

## Dataset sources

- SWaT and WADI. [iTrust dataset access](https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/)
- PSM. [eBay RANSynCoders](https://github.com/eBay/RANSynCoders)
- SMD. [OmniAnomaly ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)

## Citation

*Budget-Constrained Active Sensing of Relational Subgraphs for Multivariate Time-Series Anomaly Detection*. Manuscript.
