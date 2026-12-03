# Road Crack Detection

This CPU-only Python application segments cracks in original road photographs with Otsu thresholding, Canny edge reconstruction, morphological black-hat detection, and a combined classical OpenCV pipeline. It exports original-resolution masks and red overlays, compares detectors against pixel annotations, and runs reproducible experiments from the command line.

## Quick start: Jupyter Notebook

For the course demonstration, extract the complete submission ZIP and open a terminal inside the `road-crack-detection` folder. Install the project and notebook dependencies:

```powershell
python -m pip install -r requirements.txt notebook ipykernel
python -m notebook
```

Open `Road_Crack_Detection_Demonstration.ipynb`, select the Python kernel containing the installed dependencies, and run all cells in order. The notebook demonstrates data validation, preprocessing, all four detection methods, pixel-level evaluation, parameter selection, ablation, and failure analysis. It uses the supplied dataset and saved results; no GPU or external dataset download is required.

Keep `RUN_FULL_PARAMETER_SEARCH = False` for the standard demonstration. Set it to `True` to repeat the longer parameter search. Notebook-generated files are saved under `results/notebook_reproduction/`, leaving the submitted experimental results intact. Keep the `src/`, `experiments/`, dataset, and `results/` folders alongside the notebook.

## Install on Windows

Use Python 3.11 or later. Run the following in PowerShell from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

If PowerShell blocks virtual-environment activation, run the commands with `.\.venv\Scripts\python.exe` in place of `python`. The dependencies are OpenCV, NumPy, SciPy for MATLAB masks, Matplotlib for figures, pandas for metric tables, and pytest. The verified Windows run used Python 3.14.0, OpenCV wheel 5.0.0.93, NumPy 2.4.2, SciPy 1.17.0, Matplotlib 3.10.8, pandas 3.0.0, and pytest 9.2.0.

## Dataset

The project uses Limeng Cui's CrackForest Dataset (CFD), available for non-commercial research. The supplied copy is under `CrackForest-dataset-master/CrackForest-dataset-master`. For a fresh copy, download the source ZIP, extract it, and pass the extracted folder containing `image` to `--dataset`. [Official CrackForest repository](https://github.com/cuilimeng/CrackForest-dataset), [source ZIP](https://github.com/cuilimeng/CrackForest-dataset/archive/refs/heads/master.zip).

```text
CrackForest-dataset-master/
  image/          Original JPEG photographs
  groundTruth/    MATLAB segmentation annotations, named by image ID
  seg/            Alternate ASCII run-length annotations
```

The supplied copy contains 155 photographs and 118 annotated pairs at 480 × 320, of which 117 are usable for evaluation. The loader checks that MAT and SEG represent the same label map when both are supplied. It excludes `042`, whose annotation is documented as mismatched to its photograph, and records 37 additional unannotated photos. The foreground consists of MAT labels 2 and 4, ordinary and narrow cracks, or the corresponding SEG labels 1 and 3. Enclosed pavement is background. [CFD label definitions and mismatch](https://www.mdpi.com/1424-8220/20/9/2557#sec3dot1-sensors-20-02557).

The CLI reads the 155 loose JPEGs. The upstream `image.rar` is retained for provenance because its versions of `023.jpg`, `028.jpg`, and `039.jpg` have different decoded pixels from the loose files.

For a custom collection, use the file structure below. Pair files by stem. Use single-channel, lossless raster masks with values `0` for background and `1` or `255` for crack. Keep photographs in their original formats. Three or more distinct pairs are needed for development, validation, and test splits.

```text
data/
  raw/
    photo_001.jpg
  ground_truth/
    photo_001.png
```

## Run detection

```powershell
$cfd = 'CrackForest-dataset-master/CrackForest-dataset-master'
$photo = "$cfd/image/001.jpg"
$out = 'results/reproduced'

python main.py dataset --dataset $cfd --output $out
python main.py detect --image $photo --method otsu --output $out
python main.py detect --image $photo --method all --ground-truth "$cfd/groundTruth/001.mat" --output $out
python main.py detect --folder "$cfd/image" --method canny --output $out
```

| Method | How it segments | Example configuration keys |
| --- | --- | --- |
| `otsu` | Uses a global grayscale threshold and marks darker pixels | `offset` |
| `canny` | Finds edges, then reconstructs candidate regions from nearby, locally dark pixels | `low`, `high`, `blur_size`, `edge_radius`, `min_darkness` |
| `morphology` | Thresholds the black-hat response, closes small gaps, and filters small components | `kernel_size`, `min_response`, `close_size`, `min_area` |
| `combined` | Smooths the image, blends two black-hat scales, applies a local percentile threshold, closes small gaps, and removes small components | `filter_kind`, `filter_size`, `kernel_size`, `fine_kernel_size`, `threshold_mode`, `percentile`, `min_response`, `min_area`, `min_elongation` |

The combined defaults use a 5-pixel Gaussian filter, 9- and 27-pixel black-hat kernels, the 94th percentile after subtracting a 31-pixel local mean, a 3-pixel closing kernel, and a 96-pixel minimum component area. The black-hat response floor is 6. Optional elongation filtering can retain thin components. The validation study selected area-only cleanup for the default.

`detect` and `evaluate` accept `--config` followed by the path to a JSON file keyed by method. For example, save `{"combined": {"threshold_mode": "local", "denoise": false}}` in `config.json`, then run `python main.py detect --image $photo --method combined --config config.json --output $out`. An existing nonempty combined configuration using only pre-optimization options retains the historical fixed-threshold defaults. Include a new combined option such as `threshold_mode` to customize the optimized defaults. Both CLI commands accept `selected.json` from the parameter study. Raw Canny boundaries are exported under `edges/canny` and the Canny region mask is scored and exported under `masks/canny`. All exported segmentation masks use `uint8` with `0` for background and `255` for crack.

## Evaluate and run experiments

```powershell
$out = 'results/reproduced'
python main.py evaluate --method all --split development --output $out
python main.py experiments --output $out
python -m experiments --study parameters --output $out
python main.py evaluate --method all --split test --config results/experiments/parameter_analysis/metrics/selected.json --output $out
```

`--dataset` defaults to the local CFD copy or `data/`. `--output` defaults to `results/` and must be separate from the source dataset. Use distinct output directories to keep independent runs side by side. The `dataset` command saves sample pairs from the development split and an audit of image sizes, source fingerprints, and findings.

Seed `42` produces the original split of 71 development, 23 validation, and 23 test images. The parameter study evaluates the original combined detector, isolated multi-scale, adaptive threshold, and component shape changes, and joint settings on development and validation. Selection uses only validation scores. It ranks by micro F1, then macro F1, then configuration ID. For combined settings within 0.005 micro F1 of the leader, it prefers omitting shape filtering, the second kernel, local normalization, and CLAHE, in that order. Otsu remains the fixed baseline. The frozen settings were evaluated on the existing, previously examined test split. The ablation toggles one step at a time on those same images. The failure analysis saves ranked errors and visually reviewed examples when source files, settings, and error counts match.

Scores use exact pixel overlap. Micro scores use pooled confusion counts, and macro scores average per-image scores. Undefined precision, recall, F1, and IoU are reported as zero. Timing covers detector execution in milliseconds on one OpenCV thread. Disk I/O, metric calculation, and figure generation are excluded from timing.

## Submission results

`results/experiments/comparison/` is the authoritative optimized test run. `results/historical/` holds the pre-optimization Combined scores for the same 23 images. Use `--output results/reproduced` for a fresh run alongside the submission results.

| Combined test score | Historical | Current |
| --- | ---: | ---: |
| Micro precision | 35.63% | 60.52% |
| Micro recall | 39.21% | 43.00% |
| Micro F1 | 37.34% | 50.28% |
| Micro IoU | 22.95% | 33.58% |
| Macro F1 | 27.73% | 49.59% |

[Current comparison CSV](results/experiments/comparison/metrics/summary.csv), [historical Combined CSV](results/historical/combined_test_summary.csv), [image-integrity report](results/dataset/image_integrity.md).

| Location under `results/` | Contents |
| --- | --- |
| `dataset/` | Source audit, integrity report, split manifest, and sample pairs |
| `experiments/parameter_analysis/` | Development and validation optimization scores, selected parameters, and sensitivity chart |
| `experiments/comparison/` | Test score and timing tables, charts, and detector outputs |
| `experiments/ablation/` | Per-image and summary CSVs, deltas relative to the full pipeline, and ablation chart |
| `experiments/failure_analysis/` | Error rankings, example catalog, and figures with green true positives, red false positives, and blue false negatives |
| `historical/` | Pre-optimization combined detector metrics on the same test images |

The `detect` command writes masks, overlays, optional raw Canny edges, and an image comparison under the chosen output directory. The `evaluate` command writes those artifacts and per-image and summary CSVs under `evaluation/<split>/`. The submission omits two byte-identical exports for image `025`. The experiment command recreates the full export set.

Global thresholding is sensitive to illumination, and the local methods can respond to coarse texture or miss faint cracks. Approximating regions from Canny edges can produce fragmented masks. The included results are specific to the supplied CFD split and exact-overlap scoring, and runtimes vary by machine and OpenCV build. Unit tests with small arrays exercise edge cases, while the integration tests and experimental results use the original CFD photos.