# Examples

The files in `cases/` cover flat and curved surfaces, bridges, supports, tall parts and multiple plates. The cups in `joint-walls/` exercise wall settings.

## Pocket speed square

[Input project](speed-square.3mf)

Both YOLO runs used Bambu Studio 02.09.01.70, an A1 mini, a 0.4 mm nozzle and PLA Basic. The early run used 199 fresh slices, the later run 64. All three toolpaths were measured with the same replay and section estimator.

| Toolpath | Replay time | Estimated filament | Weakest known section vs. stock | Unsupported bridge starts |
| --- | ---: | ---: | ---: | ---: |
| Original | 82m 37s | 20.05 g | 100% | 3 |
| Early YOLO run | 44m 10s | 15.56 g | 80.2% | 51 |
| Later YOLO run | 49m 15s | 16.75 g | 81.7% | 1 |

The fastest result left many bridges starting in mid air. The later run gave up some speed to avoid that problem and still cut replay time by 40.4%.

The section scores estimate resistance to tension and bending along Z. Physical strength seems just as good as an unmodified run, but I don't have load testing or other data.

Run from the repo root:

```sh
scratch=$(mktemp -d)
opt3mf optimize examples/speed-square.3mf --yolo --budget 64 -o "$scratch/square-yolo.3mf"
opt3mf verify "$scratch/square-yolo.gcode.3mf"
```

## Compare examples

With opt3mf and Bambu Studio installed, run from the repo root.

```sh
python examples/run.py --optimize --budget 30
```

Use `--yolo` for YOLO, `--only NAME` to choose a case, or `--report PATH` to save the results. Times and filament use are estimates. Each optimized output is verified.

Regenerate a case with `python examples/generate.py --only NAME`. The multiplate case requires installed Studio presets.
