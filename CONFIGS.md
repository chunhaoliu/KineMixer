# Protocol and settings

## Data

| Item | Setting |
|---|---|
| Positions | TrajAir, TartanAviation: published processed coordinates at 1 Hz, km x 1000. Nantes: built from raw reports, see below |
| Segments | per aircraft, cut at time gaps and at more than 300 m horizontal or 100 m vertical displacement in one second; at least 120 points |
| Windows | 60 observed and 60 future points, stride 15, identical windows of one aircraft removed; all horizons share the same windows |
| Split | by aircraft, 70/15/15, fixed SHA-256 rule (`split_code`; its label only fixes the assignment) |
| Standardization | mean and standard deviation of the training positions |
| Scored targets | received reports only: the published tracks are linearly interpolated between reports, and a point without horizontal second difference (at most 0.05 m) is taken as interpolated unless the aircraft stands still. For Nantes the received seconds are known |
| Error | mean over the scored points of an aircraft, then over aircraft; three seeds (42, 123, 456) averaged first |
| Test | two-sided Wilcoxon signed-rank test over aircraft, Holm correction inside one table column |

Nantes: reports of 2023 from the public archive, within 25 km of the airport (47.153 N, 1.6107 W) and at recorded altitudes below
3,000 m, without on-ground reports; local metres with x along runway 03/21. Reports are averaged in each second, seconds without a
report are filled linearly, and tracks are cut at gaps above 30 s. Segments, windows and split as above. This protocol was fixed
before any model was trained on these data.

## Training

AdamW, weight decay 1e-4, batch 128, gradient norm clipped at 1, cosine decay over at most 30 epochs, patience 8, mean squared
error on standardized positions, single precision, checkpoint with the lowest validation ADE. Exceptions are listed below.
Each learned method except FlightBERT++ was tuned with 12 candidates on validation windows only: all 12 on TrajAir, the best four on
TartanAviation and on Nantes. With `--noise 20`, half of the
training histories get zero-mean Gaussian noise whose standard deviation is uniform in 0-20 m; the targets stay unchanged.

CoDRE-Net was trained without early stopping where patience 8 had ended a run on clean histories early: these 10 of 36 runs were
repeated with all 30 epochs, and the checkpoint with the lowest validation ADE was kept as for every other model.

## Sources of the compared methods

| Method | Implementation |
|---|---|
| WTFTP+ | ported from the authors' code, <https://github.com/MusDev7/wtftp_plus>, with their training objective; "published" is the authors' setting, "selected" the best of the 12 candidates |
| FlightBERT++ | ported from the authors' code, <https://github.com/gdy-scu/FlightBERT_PP>, official configuration and objective |
| M2FlightNet | reimplemented from the paper, smooth L1 loss; "published rate" uses the learning rate of the paper |
| LightTDI | reimplemented from the paper, position and velocity input, its own min-max-scaled squared error |
| IDEA-FastTEN | reimplemented from the paper, smooth L1 loss; the tables use position and velocity for TartanAviation at H = 10, 20, 30 and position elsewhere (lower validation ADE) |
| CoDRE-Net | reimplemented from the paper; the width, depth, number of heads and dropout rate are not given there: 3 layers, 8 heads, width and dropout searched |
| DLinear, PatchTST, TimeMixer, iTransformer, TSMixer, Transformer | standard implementations with three position channels, 4 attention heads |
| Constant velocity / acceleration | least-squares fit through the last observation; fitting windows chosen on validation data, listed in `checkpoints/index.json` |

## Selected settings

d is the hidden width. "Displacement output" adds the output to the last observation.

| Model | Dataset and horizon | Setting |
|---|---|---|
| WTFTP+ (selected) | TrajAir | d 128, 4 layers, lr 0.001, dropout 0.1 |
| WTFTP+ (selected) | TartanAviation | d 128, 4 layers, lr 0.0005 |
| WTFTP+ (selected) | Nantes H = 10, 20, 30 | d 128, 4 layers, lr 0.001 (the published setting) |
| WTFTP+ (selected) | Nantes H = 60 | d 128, 4 layers, lr 0.0005 |
| WTFTP+ (published) | all | d 128, 4 layers, lr 0.001 |
| FlightBERT++ | all | d 128, 4 layers, lr 0.0001, dropout 0.1 |
| M2FlightNet (selected) | TrajAir H = 10, 20, 30; TartanAviation H = 10, 20, 30 | d 64, 3 layers, lr 0.0005 |
| M2FlightNet (selected) | TrajAir H = 60 | d 64, 3 layers, lr 0.0005, dropout 0.1 |
| M2FlightNet (selected) | TartanAviation H = 60 | d 128, 3 layers, lr 0.0001 |
| M2FlightNet (selected) | Nantes H = 10, 20, 30 | d 64, 3 layers, lr 0.0005 |
| M2FlightNet (selected) | Nantes H = 60 | d 64, 3 layers, lr 0.0001 |
| M2FlightNet (published rate) | all | d 128, 3 layers, lr 0.0001 |
| LightTDI | TrajAir H = 10, 20, 30; TartanAviation | d 32, 2 layers, lr 0.001, trend window 15, relative to the last observation, 90 epochs, patience 30 |
| LightTDI | TrajAir H = 60 | d 32, 2 layers, lr 0.001, trend window 9, relative to the last observation, 90 epochs, patience 30 |
| LightTDI | Nantes H = 10, 20, 30 | d 32, 2 layers, lr 0.001, trend window 9, relative to the last observation, 90 epochs, patience 30 |
| LightTDI | Nantes H = 60 | d 32, 2 layers, lr 0.001, trend window 31, relative to the last observation, 90 epochs, patience 30 |
| IDEA-FastTEN (position) | TrajAir H = 10, 20, 30; TartanAviation; Nantes | d 512, 2 layers, lr 0.0005, trend window 25 |
| IDEA-FastTEN (position) | TrajAir H = 60 | d 512, 2 layers, lr 0.001, trend window 25 |
| IDEA-FastTEN (position, velocity) | TrajAir H = 10, 20, 30; TartanAviation H = 60 | d 512, 2 layers, lr 0.001, trend window 25, absolute, 50 epochs, patience 10 |
| IDEA-FastTEN (position, velocity) | TartanAviation H = 10, 20, 30 | d 128, 2 layers, lr 0.001, trend window 25, absolute, 50 epochs, patience 10 |
| IDEA-FastTEN (position, velocity) | TrajAir H = 60 | d 512, 2 layers, lr 0.001, trend window 3, absolute, 50 epochs, patience 10 |
| CoDRE-Net | TrajAir H = 10, 20, 30; Nantes H = 60 | d 128, 3 layers, lr 0.001 |
| CoDRE-Net | TrajAir H = 60 | d 128, 3 layers, lr 0.001, dropout 0.1 |
| CoDRE-Net | TartanAviation H = 10, 20, 30; Nantes H = 10, 20, 30 | d 128, 3 layers, lr 0.0005 |
| CoDRE-Net | TartanAviation H = 60 | d 128, 3 layers, lr 0.0005, dropout 0.1 |
| DLinear | TrajAir; TartanAviation H = 60 | lr 0.001, trend window 25, absolute input, displacement output |
| DLinear | TartanAviation H = 10, 20, 30 | lr 0.001, trend window 13, absolute input, displacement output |
| PatchTST | TrajAir H = 10, 20, 30; TartanAviation | d 128, 3 layers, lr 0.0005, absolute input, displacement output |
| PatchTST | TrajAir H = 60 | d 128, 2 layers, lr 0.0005, absolute input, displacement output |
| TimeMixer | TrajAir | d 128, 2 layers, lr 0.001, channel mixing yes, absolute |
| TimeMixer | TartanAviation | d 128, 2 layers, lr 0.001, channel mixing yes, absolute input, displacement output |
| iTransformer | TrajAir | d 128, 3 layers, lr 0.001, absolute input, displacement output |
| iTransformer | TartanAviation | d 128, 3 layers, lr 0.0005, absolute input, displacement output |
| TSMixer | all | d 128, 3 layers, lr 0.001, absolute input, displacement output |
| TSMixer (d=256) | TrajAir H = 30, 60; TartanAviation H = 30, 60 | d 256, 3 layers, lr 0.001, absolute input, displacement output |
| Transformer | TrajAir H = 10, 20, 30; TartanAviation H = 10, 20, 30 | d 128, 3 layers, lr 0.001, absolute |
| Transformer | TrajAir H = 60; TartanAviation H = 60 | d 128, 3 layers, lr 0.0005, absolute |
| Transformer | Nantes | d 128, 3 layers, lr 0.0005, absolute input, displacement output |
| iTransformer (relative position, velocity) | TrajAir H = 60; TartanAviation H = 10, 20, 30 | d 96, 3 layers, lr 0.001 |
| iTransformer (relative position, velocity) | TrajAir H = 10, 20, 30 | d 64, 3 layers, lr 0.001 |
| iTransformer (relative position, velocity) | TartanAviation H = 60 | d 128, 3 layers, lr 0.001 |
| Transformer (relative position, velocity) | TrajAir H = 10, 20, 30 | d 128, 2 layers, lr 0.001 |
| Transformer (relative position, velocity) | TartanAviation H = 10, 20, 30 | d 64, 3 layers, lr 0.001 |
| Transformer (relative position, velocity) | Nantes H = 10, 20, 30 | d 96, 2 layers, lr 0.001 |
| Transformer (relative position, velocity) | TrajAir H = 60; TartanAviation H = 60; Nantes H = 60 | d 128, 3 layers, lr 0.001 |
| KineMixer (position) | all | d 128, 3 layers, lr 0.001 |
| KineMixer | all | d 128, 3 layers, lr 0.001 |
| KineMixer (velocity) | TrajAir H = 10, 20, 30; TartanAviation | d 96, 3 layers, lr 0.001 |
| KineMixer (velocity) | TrajAir H = 60 | d 128, 3 layers, lr 0.001 |
| KineMixer (relative position, velocity, three time scales) | TrajAir; TartanAviation H = 10, 20, 30 | d 128, 3 layers, lr 0.001 |
| KineMixer (relative position, velocity, three time scales) | TartanAviation H = 60 | d 64, 3 layers, lr 0.001 |
| KineMixer (relative position, velocity) | TrajAir; TartanAviation H = 60 | d 128, 3 layers, lr 0.001 |
| KineMixer (relative position, velocity) | TartanAviation H = 10, 20, 30 | d 96, 3 layers, lr 0.001 |
| KineMixer (position, C=8) | TrajAir H = 30, 60; TartanAviation H = 30, 60 | d 128, 3 layers, lr 0.001 |
| KineMixer (position, C=16) | TrajAir H = 30, 60; TartanAviation H = 30, 60 | d 128, 3 layers, lr 0.001 |
| KineMixer (position, C=64) | TrajAir H = 30, 60; TartanAviation H = 30, 60 | d 128, 3 layers, lr 0.001 |

Models trained with noisy histories use the setting selected on clean data for the same dataset and horizon.

## Result files

- `results/per_aircraft.npz`: `dataset|horizon|model|seed` holds error sums [metric, aircraft]; `dataset|horizon|count` the number
  of scored points; `metrics` the row names. `ADE_turn45` covers windows whose target heading changes by at least 45 degrees
  with more than 5 m/s at both ends. `climb` to
  `low_speed` are motion groups of the history: altitude slope over the last 11 points above 1 or below -1 m/s; heading change between
  the last two 10 s intervals above 10 degrees at more than 5 m/s. `ADE_all` scores all targets, interpolated ones included.
- `results/received_origin.npz`: ADE sums and counts as in `per_aircraft.npz` over the windows whose last history position was
  received (last two rows of Table 3).
- `results/transfer.npz`: the key names the training dataset; the rows are all windows and, at H = 30, covered and not covered windows.
- `results/degraded.npz`: rows as in `conditions|horizon`; `[noise]` marks networks trained with noisy histories.
- `results/latency.json`: milliseconds for one aircraft on one CPU thread (H = 30, TrajAir, seed 42); medians over five runs on one
  performance core of an Intel Core Ultra 9 285K, boost frequencies disabled.
- `results/paper_tables.json`: the printed cells; `+` stands for the dagger (difference from KineMixer not significant).
