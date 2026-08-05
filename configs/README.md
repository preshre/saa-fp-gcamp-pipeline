Not used yet.

`config.yaml` at the repo root is still the only config file the code
actually reads (and only `trial_classification.cs_duration_threshold_sec`
from it, at that — see the note in the root README). This folder is a
placeholder for if/when you want multiple named config variants (e.g.
`configs/manuscript.yaml`, `configs/dev.yaml`) — nothing wires it up
yet, so adding files here won't do anything until `run_analysis.py`'s
`--config` handling is pointed at it.
