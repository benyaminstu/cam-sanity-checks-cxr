# Sanity checks and image-independent baselines for class-activation maps in chest X-ray pneumonia classification

Code for the paper

> B. Mahtabi, E. Nasr-Esfahani, S. Yaraghi, S. Khosravi. *Sanity checks and image-independent baselines for class-activation maps in chest X-ray pneumonia classification.* (manuscript submitted)

Three CNNs (ResNet50, DenseNet121, EfficientNet-B0) are trained under one protocol on the RSNA Pneumonia Detection Challenge data. Their Grad-CAM, Grad-CAM++ and Score-CAM heatmaps are then tested with a model-randomization sanity check (output head, repeated random heads, cascading randomization), Insertion/Deletion faithfulness and localization against the radiologists' boxes, always next to image-independent baselines (Random, Center, Prior).

## Files

```
rsna_common.py                  data paths, DICOM reading, preprocessing, split, boxes
xai_core.py                     Grad-CAM, Grad-CAM++, Score-CAM, Insertion/Deletion, randomized head

rsna_01_prepare_data.py         DICOM -> 224x224 array, stratified 70/15/15 split (seed 42)
rsna_check_images.py            optional visual check of the converted images and boxes
rsna_02_train.py                two-phase transfer learning of the three networks, test metrics (Fig. 2)
rsna_03_compare_models.py       paired DeLong and bootstrap tests, ROC/PR curves (Fig. 3)
rsna_04_xai_eval.py             heatmaps, Insertion/Deletion, head-randomization sanity check
rsna_05_xai_stats.py            localization, baselines, statistics, qualitative figures (Figs. 8-10)
rsna_06_prior_times_gradcam.py  Prior x heatmap analysis
rsna_07_cascading_gradcam.py    cascading randomization of Grad-CAM
rsna_08_randomization_checks.py head-randomization test repeated with five random heads

make_pipeline_figure.py         Fig. 1 (study design)
make_paper_figures_300dpi.py    Figs. 4-7 from the embedded final numbers (numpy + matplotlib only)
export_roc_pr_300dpi.py         Fig. 3 at 300 dpi from the saved test predictions
export_qualitative_300dpi.py    Figs. 8-10 at 300 dpi from the saved heatmaps

results/                        outputs of the run reported in the paper (see below)
```

All scripts stay in one folder because they import `rsna_common.py`, `xai_core.py` and each other.

## Setup

```bash
python -m venv venv
venv\Scripts\activate           # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

The paper's run used TensorFlow 2.15 on a CPU.

## Data

The images are not included. Download the RSNA Pneumonia Detection Challenge data from
https://www.kaggle.com/c/rsna-pneumonia-detection-challenge (accept the competition rules first) and unzip it into
`rsna-pneumonia-detection-challenge/` next to the scripts. The folder name can be changed in `rsna_common.py`.

## Reproducing the paper

```bash
python rsna_01_prepare_data.py
python rsna_02_train.py                                   # add --smoke first for a 2-3 minute pipeline test
python rsna_02_train.py --models DenseNet121 EfficientNetB0 --continue-phase2 12
python rsna_03_compare_models.py
python rsna_04_xai_eval.py
python rsna_05_xai_stats.py
python rsna_06_prior_times_gradcam.py
python rsna_07_cascading_gradcam.py --n 300
python rsna_08_randomization_checks.py
```

The second training command continues the fine-tuning of DenseNet121 and EfficientNet-B0, whose best validation AUC
fell in the last epochs of phase 2 (Methods section of the paper). Every script uses seed 42 by default. Training takes
roughly 10-14 hours on a CPU and the XAI evaluation a few more hours. Outputs go to `outputs_rsna_train/` and
`outputs_rsna_xai/`.

## Results of the paper's run

`results/` holds the two output folders of the run reported in the paper, without the images and the model weights:

* `outputs_rsna_train/`: run settings (`<Model>_config.json`), test metrics, the per-image test predictions and the
  paired model comparison.
* `outputs_rsna_xai/`: the 300 evaluation images (RSNA patient IDs), the 7x7 heatmaps of all methods
  (`<Model>_heatmaps.npz`), the training-set box prior, the per-image sanity, faithfulness and cascading tables, and
  in `stats/` all summary tables, statistical tests and text reports.

Copy the two folders next to the scripts to rerun the later steps without training. `make_paper_figures_300dpi.py`
and `export_roc_pr_300dpi.py` then work at once; `rsna_05`, `rsna_06` and `export_qualitative_300dpi.py` also need
the converted images (the RSNA download and `rsna_01_prepare_data.py`), but no trained model.

## License

MIT (see `LICENSE`). The RSNA data keep their own terms of use.

## Contact

Shokufeh Yaraghi (corresponding author), sh.yaraghi@ashrafi.ac.ir
