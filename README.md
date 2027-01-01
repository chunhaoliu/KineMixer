# KineMixer: Compact aircraft trajectory prediction evaluated on received surveillance reports

Code, checkpoints and results for

> C. Liu, P. Wu, H. Ye, G. Pan, and J. H. Park, *KineMixer: Compact aircraft trajectory prediction evaluated on received
> surveillance reports*, manuscript submitted to Neurocomputing.

KineMixer forecasts the next 10 to 60 s of an aircraft from its last 60 one-second positions. Position and position relative
to the last observation are embedded in 32 channels and processed by three mixer blocks (72,633 to 75,683 parameters).

## Contents

| Path | What |
|---|---|
| `kinemixer/models.py` | KineMixer with the channel sets of the ablation, TSMixer, constant-velocity and constant-acceleration extrapolation |
| `kinemixer/data.py` | construction of the position data from the public files, windows, received-target mask |
| `kinemixer/reception.py` | position noise, burst loss, combined conditions, age of the last report |
| `kinemixer/metrics.py` | aircraft-weighted errors, Wilcoxon test over aircraft, Holm correction |
| `scripts/prepare_data.py` | builds the data and checks it byte for byte against the build used in the paper |
| `scripts/train.py` | trains KineMixer or a control, on clean or noisy histories |
| `scripts/evaluate.py` | test errors of the released checkpoints and of the extrapolation references |
| `scripts/transfer.py`, `scripts/degraded.py` | transfer between the datasets, degraded reception |
| `scripts/latency.py` | CPU time of one forecast |
| `scripts/reproduce_tables.py` | recomputes every error in Tables 3-8 of the paper for all compared methods |
| `checkpoints/` | 240 trained networks (KineMixer, its input and width controls, TSMixer; three seeds) and `index.json` |
| `results/` | error sums per test aircraft, run and metric for all compared methods, forecasts issued at a received position, transfer, degraded reception, running times, printed cells |
| `CONFIGS.md` | protocol, selected settings of every method, format of the result files |

The code of the other compared methods is not part of this repository; `CONFIGS.md` gives their sources and settings, and
`results/` their errors.

## Use

Python 3.12, `pip install -r requirements.txt`.

```bash
python -m unittest discover -s tests -t .
python scripts/reproduce_tables.py                     # needs neither data nor GPU
python scripts/prepare_data.py --trajair <TrajAir 111_days folder> --tartan-zip <TartanAviation kbtp/processed.zip> \
    --nantes <nantes_2020_2023.sql.gz> --output data
python scripts/evaluate.py --data data --names KineMixer
python scripts/transfer.py --data data --names KineMixer
python scripts/degraded.py --data data --names KineMixer "KineMixer [noise]"
python scripts/train.py --data data --dataset trajair --horizon 30 --seed 42
```

Without `--names` a script evaluates all released checkpoints. The evaluation scripts end with the largest relative
difference from the released results. GPU training is not bitwise deterministic, so a retrained network agrees with the
released one up to the spread between seeds.

## Data

The recordings are not redistributed. TrajAir: <https://theairlab.org/trajair/>; TartanAviation:
<https://github.com/castacks/TartanAviation> (ADS-B recordings of KBTP); Nantes Atlantique: A. Radi,
<https://doi.org/10.5281/zenodo.13896127> (CC BY 4.0). Transfer and degraded
reception are tested on the first two. Please cite their authors and follow their licenses.

## License

MIT, see `LICENSE`.

The mixer block follows the TSMixer implementation of the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) (MIT, Copyright (c) 2021 THUML @ Tsinghua University).
