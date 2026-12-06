# opt3mf

The first thing you do when you buy a 3D printer is spend more time optimizing prints and optimal filament placement rather than actually printing stuff...


`opt3mf` is largely a G-code replay analyzer, it tries different settings combinations in Bambu Studio and picks the best result for the selected goal. Use `opt3mf` with a Bambu Studio `.3mf` or an STL and it saves an optimized `.3mf` you can open in Studio and print.
```bash
opt3mf optimize /tmp/myfile.3mf --goal fast --budget 65
```

I started `opt3mf` shortly after getting my first printer recently. I was changing Bambu Studio settings by hand and slicing the same part again to see what happened. I wanted to automate that, and I got interested in what the G-code could tell me.


## Run

*I've only tested opt3mf on my A1 mini with a 0.4 mm nozzle. The code still has A1 mini defaults and hard-coded motion limits. Use `--printer` to select another Studio preset. PRs for other printers are welcome.*

macOS, Python 3.11+, Bambu Studio `02.09.02.62` (default) or OrcaSlicer 2.5+

Install from this repo:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Save a Bambu Studio project as `project.3mf`, or start from an STL:

```sh
opt3mf optimize project.3mf # default is --goal balanced
opt3mf optimize project.3mf --slicer orca # or use OrcaSlicer
opt3mf verify project_BALANCED.3mf
```

Orca sliced 2.3× faster than Bambu Studio on one plate (median of 3 runs, YMMV)

Use `project_BALANCED.3mf` in Studio to slice and print. Use `-o` to name the output and `--goal` to choose a goal from the table below.

| Goal | How it picks a result | Changes it can try |
| --- | --- | --- |
| `balanced` | Balances time, filament, structure and quality. Minimum 98% structural score and 95% worst quality score. | 10–20% infill, adaptive cubic, three walls, outer wall speeds, 0.16 or 0.24 mm layers |
| `fast` | Shortest estimated print time. Minimum 95% structural score and 85% worst quality score. | 0.24–0.28 mm layers, combined infill, fewer bottom layers, wider walls, faster walls and bridges, reduced supports |
| `strong` | Highest modeled capacity along the weakest comparable load path. Minimum 92% worst quality score. | Up to five walls, 20–30% infill, thicker shells, infill direction, part orientation and regional reinforcement |
| `light` | Least filament. Minimum 95% weakest load-path capacity and 92% worst quality score. | Infill down to 5%, gyroid or adaptive cubic, as few as two walls, thinner shells and brim changes |
| `quality` | Best area-weighted quality score, with no individual quality check worse than stock. | 0.12–0.16 mm layers, five or six top layers, bottom shells, supports and seam placement |
| `all` | Runs one shared search for all five goals. | Saves a separate 3MF for each goal. |

The optimizer compares each slice with the original, quality and structural scores come from the toolpath. And as always, print tests are needed to measure finish and strength.

Set `BAMBU_STUDIO_CLI` env varto the absolute path if you're using a standalone Studio CLI 

`--budget` covers baseline samples, candidate evaluations and final verification
Use `opt3mf optimize --help` for the full help overview.

### YOLO mode

Use `--yolo` when you're willing to trade some print quality or modeled capacity for speed.

```sh
opt3mf optimize project.3mf --yolo
opt3mf verify project_YOLO.gcode.3mf
```

YOLO tries combinations of wall counts and widths, regional layer heights, placement changes and infill settings. A faster slice can win with thinner shells, more exposed overhangs, contour deviations or lower modeled capacity. Flow trials can request up to 135% of the configured limit, or more with matching calibration, within the machine limits. Before exporting, YOLO checks commanded flow against the filament profile, stock toolpath and any matching calibration.

On my [pocket speed square](examples/speed-square.3mf), a later YOLO run cut replay time from **82m 37s to 49m 15s (40.4%)**. Unsupported bridge starts fell from three to one, and the weakest known section scored 81.7% of stock. See the [run commands and results](examples/README.md) to try the same input. 

YOLO saves an editable `.3mf` and a verified `.gcode.3mf`. Print the `.gcode.3mf` to use the winning toolpath. Re-slicing the editable project in Studio drops custom G-code changes.

#### Experimental toolpaths

Add `--experimental-toolpaths` to try changes to Studio's G-code. These include stress-aligned infill, moving material between roads, and following shallow curves in Z. Install with `python -m pip install -e '.[experimental]'` to get SciPy for the stress-based trials. See the [toolpath notes](docs/toolpaths.md).

Any goal can try rewrites on prints sliced by layer. If a rewrite wins, use the output `.gcode.3mf` or raw `.gcode` to print it.

#### Honeycomb Storage Wall benchmark
[RostaP's `wall-honeycomb-part.stl`](https://www.printables.com/model/152592-honeycomb-storage-wall/files)
A1 mini (0.4 mm), PLA Basic, Studio `02.09.02.62`. Both `--goal all` and `--yolo` used `--budget 65 --jobs 3`

| Goal | Replay time | Time vs. stock | Estimated filament | Changes |
| --- | ---: | ---: | ---: | --- |
| Stock | 1h 48m 33s | — | 48.21 g | — |
| Balanced | 1h 34m 40s | −12.8% | 47.52 g | Combined gyroid infill, outer-wall target 250 mm/s and 6,000 mm/s², higher top-surface acceleration, seam position Aligned → Nearest |
| Fast | 1h 30m 13s | −16.9% | 44.97 g | Combined 5% adaptive cubic infill, outer-wall target 250 mm/s and 6,000 mm/s², higher top-surface acceleration, seam position Aligned → Nearest |
| Light | 1h 30m 12s | −16.9% | 44.97 g | Same settings as Fast |
| Strong | 1h 49m 54s | +1.2% | 50.81 g | Wider, slower inner walls and five bottom layers |
| Quality | 1h 48m 34s | Kept stock | 48.21 g | — |
| YOLO | 1h 14m 18s | −31.6% | 49.46 g | 0.28 mm layers, wider inner walls, fewer top and bottom layers, combined 12% gyroid infill, inner/outer wall targets 375/250 mm/s |

Compared with stock for this model, estimate was 104.3% for strong and 93.6% for YOLO. opt3mf uses the G-code to estimate how much load the weakest sections can carry. Operative word *estimate*. 

## The how

opt3mf invokes the Bambu Studio CLI for several slices, then reads back the G-code and replays the moves with acceleration, cornering and flow limits. It checks what was laid down, including the material around holes, bridge starts and how much of a shell is left after a settings change. For structural comparisons it estimates the weakest section of connected deposited material under a few load cases (don't rely on this if you're going to be stomping on your prints). Bambu Studio still does the slicing.

An early run on my speed square ([see here](examples/README.md)) cut replay from 83 to 44 minutes, but unsupported bridge starts went from 3 to 51. On a few prints with `--yolo` and a calibrated flow rate, I saw print times drop by about 10–30%. 

## Notes

- Cooling and per-object wall speeds ([Helio Addictive optimization deconstruction](docs/helio.md)).
- [Turning the raster and moving infill around an L-bracket](docs/infill.md)
- [G-code analysis, routing and the slice-data experiment](docs/toolpaths.md)
- I tried wave-based extrusion for unsupported geometry and dropped it after it failed to show a useful gain in the benchmark. [Paper](https://doi.org/10.1016/j.addlet.2026.100392)

When a run won't verify, check the slice first:

```sh
opt3mf diagnose project.3mf --slice
```

`--slice` shows where the time goes in a print

## License

opt3mf is licensed under the [GNU General Public License v3.0 only](LICENSE).

