# Dataset Instructions (4-Bearing Test Subset & Full Benchmark)

Source: Paderborn University Chair of Design and Drive Technology (KAt) Bearing Data Center  
URL: https://groups.uni-paderborn.de/kat/BearingDataCenter/

## Recommended 4-Bearing Test Dataset (~650 MB total)
Download the following four `.rar` archives directly from the URL above into your local Downloads folder (e.g., `~/Downloads`), or run `python main.py --download-test`:

| Bearing Code | Direct File Name | Fault Class |
| :--- | :--- | :--- |
| `K001` | `K001.rar` | Healthy |
| `KA01` | `KA01.rar` | Outer Race Defect |
| `KI01` | `KI01.rar` | Inner Race Defect |
| `KB23` | `KB23.rar` | Complex/Mixed Faults |

Once downloaded, run the modular data sorter to pull, unpack, and organize them into `data/raw/`:

```bash
python main.py --sort --download-dir ~/Downloads
```
