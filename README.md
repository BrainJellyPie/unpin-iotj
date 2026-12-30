# UNPIN: sensor positions in interpolated color maps

UNPIN recovers the positions of the sensors behind a published sequence of interpolated color maps. A neural network
proposes sites, a second-order fit moves them until the redrawn maps match the color intervals of the published ones, and
a self-check accepts or rejects the result. The repository contains the method, the comparison methods, the protections
(including decoys with fitted readings), and all experiments, tables, and figures of the study.

The repository does not contain data, trained networks, or results. They are created by the steps below.

**Responsible use.** The sensors of the citizen networks stand at private homes. Do not publish recovered or true
positions. The scripts for the figures mirror or rotate all maps of these networks for this reason.

## Structure

| Folder | Content |
| --- | --- |
| `unpin/` | interpolators, simulated maps, networks, fit, self-check, inversion of kernel smoothing, protections |
| `data_prep/` | conversion of the public data sets into sensor networks |
| `experiments/` | one script for each experiment |
| `analysis/` | tables from the result files |
| `figures/` | figures from the result files, with a renamed copy of the font Inter and its license (`InterFig-LICENSE.txt`) |
| `run_all.sh` | all steps after the download of the input data, e.g., `./run_all.sh 4` with four processes |

Files that are created: `data/` (input data and prepared networks), `nets/` (trained networks and thresholds), and
`results/` (one JSON file for each case, `results/tables/*.csv`, `results/figures/*.pdf`). The variables `UNPIN_DATA`,
`UNPIN_NETS`, and `UNPIN_RESULTS` move these folders to another place.

## Environment

Python 3.13 with the packages in `requirements.txt`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`environment.yml` describes the same environment for conda and adds GDAL and R with the packages gstat and sp. These
programs are needed only for `experiments/gis_maps.py` and must be on the search path (`gdal_grid`, `gdal_translate`,
`gdaldem`, `gdalwarp`, `Rscript`). The code runs on the CPU, so a CPU build of PyTorch is
sufficient. Set `OMP_NUM_THREADS=1` if several processes run in parallel.

## Input data

All sources are public. Download the files and place them as follows.

| Source | Files | Folder |
| --- | --- | --- |
| Citizen PM2.5 sensors in Europe, doi 10.5281/zenodo.24678450 | `Sensor_Information.csv` and the archives `AUT BEL BGR BIH CHE CZE FRA GBR GRC HUN ITA LTU MKD POL SRB SWE` (`.zip`, not unpacked) | `data/pm/` |
| Street-level weather stations in Freiburg, doi 10.5281/zenodo.12732565 | `Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv` | `data/climate/` |
| Documentation of these stations, doi 10.5281/zenodo.12732552 | `Freiburg-Street-Level-Weather-Station-Network-MetaData-V1-0.csv` | `data/climate/` |
| Urban temperature network of Novi Sad, doi 10.5281/zenodo.7738094 | `NSUNET_Ta dataset_and_site metadata.zip`, unpacked to the folder of the same name | `data/climate/` |
| Personal weather stations (WOW-BE), doi 10.5281/zenodo.24711881 | `observations_2025_09_public.csv.gz` (not unpacked) | `data/climate/` |
| Daily maps of KNMI, https://www.knmi.nl/nederland-nu/klimatologie/geografische-overzichten | pictures with 600 x 650 pixels, named `minimum_YYYY-MM-DD`, `maximum_YYYY-MM-DD`, and `sunshine_YYYY-MM-DD` (`.jpg` or `.png`) for the dates listed in `experiments/weather_maps.py` | `data/weather/` |

Then create the sensor networks (`data/networks/*.pkl`):

```bash
python data_prep/cities.py      # 11 design cities, 22 test cities, additional cities
python data_prep/climate.py     # Freiburg, Novi Sad, Brussels region; needs the test cities
```

## Training

The networks are trained only with simulated maps, which do not contain real positions. The simulated maps need about 4 GB
in `data/simulated/`.

```bash
python unpin/make_training_maps.py 0      # first half of 7,000 sequences
python unpin/make_training_maps.py 1      # second half
python unpin/networks.py 3000 UNPIN:0 CenterNet:0 PCAUNet:0 HRNet:0 SwinUNet:0 SuperPoint:0 P2PNet:0 UTAE:0
python unpin/thresholds.py                # thresholds on further simulated sequences
```

`networks.py` takes the number of steps and a list of networks with their seeds, `name:seed`. Existing files are not
trained again.

## Experiments

Each script is called as `python experiments/<name>.py [worker] [workers] [parts]`, for example with the arguments `0 4`,
`1 4`, `2 4`, and `3 4` in four processes. Cases whose result file exists are left out, so an interrupted run can be
continued by the same command. The first script comes first, because others read its results.

| Order | Script | Content | Tables and figures |
| --- | --- | --- | --- |
| 1 | `main_comparison.py` | 162 sequences of 27 test networks, UNPIN and 17 other methods | Table I, Figs. 2 to 4, S-I, S-III, S-V to S-VII, S-XVI, S-XVII |
| 2 | `ablation.py` | parts of the method, fits from other detectors; needs 1 | Fig. 4, S-XVIII, S-XIX |
| 3 | `further_tests.py` | `scale` (needs 2), `close_sensors`, `more_cities`, `pixel_size` | text, S-VIII, S-IV, S-XXIII |
| 4 | `conditions.py` | number of maps, colors, sites, missing readings, blur, compression | Fig. 5, S-IX |
| 5 | `kernel_smoothing.py` | `main`, `colors`, `bandwidths`, `networks`, `starts` | Table I, Figs. 3 and 6, S-X, S-XI |
| 6 | `protections.py` | attack on protected maps with known protection | Table II, Fig. 8, S-XII, S-XIII |
| 7 | `correlation_attacker.py`, `trained_attacker.py` | attackers who also know how readings resemble each other | S-XIV |
| 8 | `true_site_errors.py` | `protections`, `operator` (needs 1) | S-XV, text |
| 9 | `gis_maps.py` | `gdal`, `gstat`: maps drawn by other software | Fig. 7, S-XX |
| 10 | `weather_service.py` | public maps of a weather service | Fig. 7, S-XXI, S-XXII |
| 11 | `longer_training.py`, `numerical_checks.py` | U-TAE with more steps, numerical examples | text |

`trained_attacker.py`, `weather_service.py`, `longer_training.py`, and `numerical_checks.py` run in one process.

### Splits and evaluation

| Part | Data | Defined in |
| --- | --- | --- |
| Training | 7,000 simulated sequences | `unpin/make_training_maps.py` |
| Thresholds | 160 further simulated sequences, of which the first half selects the threshold | `unpin/thresholds.py` |
| Design | 11 cities, used with simulated maps to choose all settings | `DESIGN` in `data_prep/cities.py` |
| Test | 22 cities and 5 networks of temperature or humidity, six sequences of 24 hourly maps each: 102 sequences with five common interpolators and 60 with three interpolators based on a triangulation | `TEST` in `data_prep/cities.py`, `data_prep/climate.py`, `unpin/testset.py` |
| Confirmation | the first ten additional cities with enough sensors, three sequences each | `EXTRA` in `data_prep/cities.py`, `more_cities` in `experiments/further_tests.py` |

A preliminary version of the fit had also been applied to the test networks, which is why the additional cities were tested.

- Recovered and true sites are matched one to one within 1.5 pixels, or within 0.5 pixel for the stricter score. The F1
  scores are averaged across the sequences.
- The position error is the median distance from a true site to the closest recovered one. It includes all true sites of the
  sequences, also those that were missed, and the distance is 99 pixels if a method does not return any site.
- Temperature and humidity in Freiburg and around Brussels come from the same stations. Therefore, the 27 test networks
  form 25 sets of stations, which are the units of the tests and of the resampling in the main comparison.
- Table I reports the kernel smoother for the 54 sequences with at least 24 maps.
- The color layer of the KNMI maps is displaced. `weather_service.py` searches the offset with the station list and uses the
  value of the study (`offset`), which differs from the result of this search by less than 0.1 km.

### Differences between runs

All random numbers have fixed seeds. Two things can still change single values. The search for added and removed sites
ends after 30 s (`tmax` in `unpin/attack.py`), so a slow or busy machine can return another fit for a difficult map; do
not start more processes than there are cores. In addition, the training of the networks, the variograms that PyKrige
fits to few sensors, the regression in `trained_attacker.py`, and the optimizer in `correlation_attacker.py` depend on
the rounding of the processor.

## Tables and figures

```bash
python analysis/tables.py             # all tables in results/tables, or only those that are named
python figures/examples.py            # example data for Figs. 1, 3, 6, 7, and 8
for f in figures/fig*.py; do python "$f"; done
```

The attack on own maps needs the center and the ends of the color interval of each pixel in legend units:

```python
import sys; sys.path.insert(0, "unpin")
import compare                        # X, lo, hi: T x 96 x 96 arrays, +-1e6 for the open ends of the legend
r = compare.unpin(X, lo, hi)
r["final"], r["sd"], r["ok"]          # sites (pixels), standard errors, result of the self-check
```

`protect.publish("decoys", R, S, V, M, interpolator, rng)` in `unpin/protect.py` returns the values of a protected release.

## Names in the code

| Name | Meaning |
| --- | --- |
| site | position of a sensor on the map, in pixels |
| sequence | maps of one network at successive times |
| proposals | sites that the network of UNPIN returns before the fit |
| `idw`, `krige_*`, `tps`, `nw` | inverse distance weighting, ordinary kriging, thin-plate spline, Gaussian kernel smoother |
| `lo`, `hi` | ends of the color interval of a pixel |
| edge mismatch (`mismatch`) | share of pixels outside their interval, relative to the share of pixels at color edges |
| decoys | substitute sites drawn at random around the sensors, with fitted readings |
| `near` | distance from each true site to the closest recovered one, in pixels |
