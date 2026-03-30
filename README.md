# optimbench-py

Python/Numpy port of the Lua/Torch project `optimBench`.

What it does:
- builds synthetic optimization unit tests from a DSL
- runs many optimizer variants on those tests
- selects the best SGD per function as the reference
- produces paper-style heatmaps
- exports `optimbench_manifests.xlsx`

Run:
```bash
python run_demo.py
```