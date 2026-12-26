# Training

Data preparation (proposal 3.5) and EfficientNet-V2 training (3.6.1), evaluated on the
held-out test split (3.8).

## Run on Google Colab (recommended)

Open [`train_colab.ipynb`](https://colab.research.google.com/github/rwiie/SkinIQ/blob/main/training/train_colab.ipynb)
in Colab, set **Runtime → T4 GPU**, then **Run all**. It mounts your Drive, unzips the two
datasets, runs `prepare_data.py`, trains both models and saves results to
`My Drive/SkinIQ/models/<task>/`.

## Skin type v2 experiment

The first skin type model reached only 31.6% test accuracy (chance is 25%): it memorised the
training images by epoch 6 while validation accuracy stayed at 30–35%. The skin condition model,
trained with the same code, reached 93.1%. Open
[`train_skin_type_v2.ipynb`](https://colab.research.google.com/github/rwiie/SkinIQ/blob/main/training/train_skin_type_v2.ipynb)
to retrain skin type with anti-overfitting settings (EfficientNet-V2-B0, lower learning rate,
3 frozen-backbone epochs, strong augmentation, dropout and stochastic depth). It saves to
`models/skin_type_v2/` and writes a v1 vs v2 comparison table and chart.

Result: 29.8% test accuracy (v1: 31.6%). See **Results** below for the decision.

## Multi-label skin concern model (current approach)

The single-label condition model picks one condition per image and has no "clear skin"
option, so it can't report several concerns on one face and labels healthy skin as some
condition. The multi-label model fixes both: **EfficientNet-V2 with six independent sigmoid
outputs, trained with binary cross-entropy**, so a face can have any number of concerns,
including none. **YuNet** face detection splits a face into forehead, nose, cheeks and chin.

Data: the two Kaggle datasets plus the Roboflow *Skin Problem Detection* dataset (CC BY 4.0),
whose bounding boxes are converted to six image-level labels by `prepare_roboflow.py`
(report: `data_report_roboflow.md`). Images are resized to 224 × 224 and ImageNet-normalised.

| Step | Notebook / script | Output |
|---|---|---|
| 1. Label photos (all six concerns) | [`annotate_colab.ipynb`](https://colab.research.google.com/github/rwiie/SkinIQ/blob/main/training/annotate_colab.ipynb), rules in [`docs/annotation_guidelines.md`](../docs/annotation_guidelines.md) | `My Drive/SkinIQ/labels/multilabel_labels.csv` |
| 2. Train + evaluate per concern | [`train_multilabel_colab.ipynb`](https://colab.research.google.com/github/rwiie/SkinIQ/blob/main/training/train_multilabel_colab.ipynb) → `train_multilabel.py` | `models/skin_concerns/` |
| 3. Whole image vs face regions | `evaluate_regions.py` (run by the same notebook): every copy of a test photo scored and averaged per photo, as in step 2 | `region_evaluation_photo_level.csv` (earlier one-image-per-photo run: `region_evaluation.csv`). For v2, run section 6 of the notebook, which uses the labels v2 was scored with (`data/labels/v2_labels_ai_assisted.csv`) |

- **Annotation:** one label set per original photo (6,079 photos; copies share labels), in the
  priority order of `data/labels/annotation_queue.csv` (8,094 photos): a stratified 300-photo
  test sample (100 each from full faces, close-ups and Roboflow), a 200-photo validation sample,
  then training photos. Minimum: the 500 test + validation photos (≈1 hour). Training labels
  are optional but help, especially clear full faces (the strongest "no concern" examples).
- **v3 batch:** 216 more full-face training selfies labelled by Claude (`data/labels/review_batch_v3.txt`),
  raising the fully-labelled training files from 680 (265 photos) to 1,067 (406 photos). v3 was
  trained with `train_multilabel_colab.ipynb` (saved to `models/skin_concerns_v3/`, compared with v2).
  Afterwards the author relabelled all 1,099 Claude-labelled photos in `annotate_colab.ipynb` section 2b.
- **v2 with test-time augmentation (what the app ran until v2_author replaced it, below).** The v2 weights are unchanged; the app averages
  each photo with its mirror image and uses thresholds re-tuned on the validation photos
  (then `TTA_THRESHOLDS` in `skiniq/vision/weights.py`). On the same 237 test photos: macro F1 0.661 → **0.688**,
  micro F1 0.677 → 0.707, exact match 35.9% → 40.5%, clear-skin false alarms 17.2% → 10.3%
  (`results/skin_concerns_v2_tta/`). Adding 90% crops as well gave no further gain (0.685).
- **v3 result and decision: the app keeps v2.** On the same 237 test photos v3 tied v2 on macro F1
  (0.661) and mean ROC-AUC (0.850 vs 0.851); it cut clear-skin false alarms (17.2% → 6.9%) and improved
  acne (F1 0.77 → 0.82), but lowered hyperpigmentation (0.58 → 0.54) and enlarged pores (0.70 → 0.64).
  With no gain in overall detection, v2 stays in the app; v3 is reported as an experiment
  (`results/skin_concerns_v3/`).
- **v2 vs v4 on the same answer key.** v2 was trained and first scored on Claude's labels; v4 on the
  author's relabelled labels. `evaluate_multilabel.py` scored v2 against the author's labels (same 248
  test photos as v4, thresholds re-tuned on the author's validation photos):

  | | v2 | v4 |
  |---|---:|---:|
  | Macro F1 | 0.592 (0.593 with mirror averaging) | **0.627** |
  | Mean ROC-AUC | 0.786 | 0.790 |
  | Macro precision / recall | **0.685** / 0.573 | 0.602 / **0.689** |
  | Exact match | 16.9% | 16.1% |
  | Clear-skin false alarms (15 photos) | **33%** | 47% |

  Ranking ability is the same (ROC-AUC 0.79); v4's higher F1 comes almost all from hyperpigmentation
  (F1 0.43 → 0.67), which the author marks far more often (139 of 248 test photos). Results:
  `results/v2_on_author_labels/`.
- **v2_author: v2's exact photos and settings, the author's labels** (`experiments_colab.ipynb` section 5,
  `data/labels/v2_photos_author_labels.csv`). Only the labels change. On v2's 237 test photos, scored with the
  author's labels and thresholds tuned on the same 198 validation photos:

  | | v2 (Claude's labels) | v2_author (author's labels) |
  |---|---:|---:|
  | Macro F1 | 0.594 | **0.625** |
  | Mean ROC-AUC | 0.788 | 0.792 |
  | Macro precision / recall | 0.690 / 0.579 | **0.705 / 0.592** |
  | Exact match | 16.9% | **20.7%** |
  | Hamming loss | 0.266 | **0.244** |
  | Clear-skin false alarms (16 photos) | **31%** | 56% |

  Training on the author's labels raises macro F1 by 0.03, almost all from hyperpigmentation (F1 0.42 → 0.64);
  ranking ability (ROC-AUC) is unchanged. Results: `results/skin_concerns_v2_author/`,
  `results/v2_photos_author_labels/` (v2's scores).
- **v2_author with test-time augmentation (what the app ran until v2_author_soft replaced it, below).** The app ran v2_author's weights, averaging
  each photo with its mirror image, with thresholds re-tuned on the validation photos with the author's labels
  (then `TTA_THRESHOLDS` in `skiniq/vision/weights.py`). On the same 237 test photos (author's labels):

  | | v2 | v2 + mirror | v2_author | v2_author + mirror |
  |---|---:|---:|---:|---:|
  | Macro F1 | 0.594 | 0.594 | 0.624 | **0.645** |
  | Micro F1 | 0.595 | 0.598 | 0.640 | **0.652** |
  | Exact match | 16.9% | 16.5% | 20.3% | **20.7%** |
  | Hamming loss | 0.266 | 0.267 | 0.245 | **0.242** |
  | Clear-skin false alarms (16 photos) | **31%** | 38% | 56% | 50% |

  Mirror averaging helps v2_author (+0.02) but not v2 on these labels. The trade-off: more concerns are
  caught, but half of the clear-skin test photos still get a false alarm; the hyperpigmentation and
  wrinkles thresholds are 0.05. Results: `results/v2_photos_author_labels/comparison.csv` and
  `per_concern.csv`. Note: in that run the rows labelled v4 are identical to v2's, so the file loaded
  as v4 was a copy of v2's weights; use the v2 vs v4 table above for v4.
- **Wrinkle recheck.** The author rechecked every photo labelled with wrinkles (`annotate_colab.ipynb` section 2c)
  against the annotation guideline: lines that stay when the face is relaxed count, a crease that appears only
  while smiling or squinting does not. 363 photos were rechecked: wrinkles were removed from 163 and added to
  none (359 → 196), clear-skin photos rose from 106 to 148, and three other labels changed (acne +1,
  blackheads −1, enlarged pores −1). Labels: `data/labels/v2_photos_author_rechecked.csv` (v2's 702 photos;
  699 usable: 264 training, 198 validation, 237 test).
- **Hyperparameter experiments on the rechecked labels** (`retrain_experiments_colab.ipynb`). The baseline is
  v2_author's settings retrained on the rechecked labels; each run changes one setting, chosen by validation
  mean ROC-AUC. Single image (no mirror), same 237 test photos with the rechecked labels:

  | Experiment | Run | Val mean ROC-AUC | Test macro F1 | Test mean ROC-AUC | Clear-skin false alarms (22) |
  |---|---|---:|---:|---:|---:|
  | Baseline | 224, lr 2e-4, unknown weight 0.1 | 0.774 | 0.629 | 0.801 | 50% |
  | A. Image size | 288 | 0.767 | 0.591 | 0.784 | 50% |
  | | 320 | 0.767 | 0.630 | 0.797 | 45% |
  | B. Learning rate | **1e-4 (selected)** | **0.784** | 0.631 | 0.794 | 55% |
  | | 3e-4 | 0.770 | 0.619 | 0.780 | 27% |
  | C. Unknown-label weight | 0.0 | 0.762 | 0.581 | 0.740 | 18% |
  | | 0.3 | 0.763 | 0.595 | 0.785 | 68% |

  Image size and unknown-label weight keep their baseline values; learning rate 1e-4 wins on validation, by a
  small margin (+0.01), and is level with the baseline on test. Since only one setting changed, the selected
  run is the final model. Results: `results/author_recheck_experiments/experiment_results.csv`.
- **v2_author_recheck (tested; the app stays on v2_author).** The learning-rate-1e-4 run, scored with and without mirror
  averaging and with a threshold rule that caps clear-skin false alarms on validation
  (`results/author_recheck_experiments/final_model_comparison.csv`, `final_model_per_concern.csv`):

  | Mirror averaging, thresholds | Val macro F1 | Test macro F1 | Test precision / recall | Clear-skin false alarms (22) |
  |---|---:|---:|---:|---:|
  | Single image, best F1 | 0.631 | 0.631 | 0.661 / 0.626 | 50% |
  | **Mirror, best F1 (the app)** | 0.629 | **0.637** | 0.656 / **0.647** | 50% |
  | Mirror, false alarms ≤ 30% | 0.572 | 0.549 | 0.715 / 0.501 | 5% |
  | Mirror, false alarms ≤ 20% | 0.573 | 0.544 | 0.717 / 0.497 | 0% |
  | Mirror, false alarms ≤ 10% | 0.553 | 0.528 | 0.730 / 0.486 | 0% |

  Mirror averaging makes no clear difference on validation (macro F1 −0.002) and a small one on test (+0.006);
  the app keeps it. Capping false alarms removes them almost entirely but costs about 0.09 macro F1 on test,
  mostly by missing hyperpigmentation (recall 0.59 → 0.18 at ≤ 20%), so best-F1 thresholds are the better
  choice for this model. These scores use the rechecked answer key, so they are not
  directly comparable with v2_author's 0.645 above, which was scored on the labels before the recheck.
- **v2_author_soft (what the app runs).** v2_author retrained with one change: on acne close-ups, the unknown
  redness and hyperpigmentation labels get a soft "maybe" target (redness 0.4, hyperpigmentation 0.7, how often
  the author's labels show them on photos with acne) instead of a weak "no" (`--soft-unknown`, weight still 0.1).
  Same 237 test photos with the author's labels (before the recheck), best-F1 thresholds from validation:

  | Model, set-up | Val mean ROC-AUC | Test macro F1 | Precision / recall | Test mean ROC-AUC | Clear-skin false alarms (16) |
  |---|---:|---:|---:|---:|---:|
  | v2_author, mirror (the app before) | 0.771 | 0.645 | 0.698 / 0.628 | 0.792 | 50% |
  | **v2_author_soft, single image (the app)** | **0.788** | **0.654** | 0.637 / **0.682** | 0.804 | **44%** |
  | v2_author_soft, mirror | 0.786 | 0.650 | 0.660 / 0.663 | 0.806 | 44% |

  Redness ranks better (ROC-AUC 0.79 → 0.87; F1 0.59 → 0.64, recall 0.43 → 0.59). Hyperpigmentation finds more
  (recall 0.59 → 0.74, F1 0.64 → 0.70) but does not rank better (ROC-AUC 0.70 → 0.68). Enlarged pores F1 drops
  (0.63 → 0.59). Validation prefers the single image (macro F1 0.646 vs 0.641), so the app runs without mirror
  averaging (`skiniq/vision/weights.py`, `USE_TTA`, `APP_THRESHOLDS`). Results:
  `results/skin_concerns_v2_author_soft/`, `results/v2_author_soft_comparison/`.
- **Unlabelled close-ups and Roboflow images still train the model:** their folder concern or
  boxed concerns are known positives; their other concerns are weak negatives (loss weight 0.1).
  Unlabelled full faces are skipped.
- **Thresholds:** one per concern, chosen on validation photos to maximise F1.
- **Metrics (test photos only, copies averaged per photo):** per concern precision, recall,
  F1, ROC-AUC and PR-AUC; overall macro/micro F1, exact match, Hamming loss, and the
  false-alarm rate on clear-skin photos.

## Training experiments (`experiments_colab.ipynb`)

Three one-factor experiments around the v2 settings, all on the author's relabelled labels:
data augmentation (mild / **strong**), learning rate (1e-4 / **2e-4** / 3e-4) and dropout
(0.2 / **0.3** / 0.4). The baseline (bold values) is the v4 run; 5 new runs. The best value of each
setting is chosen by validation mean ROC-AUC; test results are reported for every run
(`models/experiments/experiment_results.csv`).

## Run locally (GPU)

```bash
python training/prepare_data.py
python training/train.py --task skin_type
python training/train.py --task skin_condition
```

## Settings

| Setting | Value | Why |
|---|---|---|
| Model | `tf_efficientnetv2_s.in21k_ft_in1k` (20.2M params) | EfficientNet-V2-S, ImageNet-21k pretrained; fits a free T4 |
| Input size | 300 × 300 | EfficientNet-V2-S training resolution |
| Split | 70 / 15 / 15 by original photo | No near-copies across splits; counts in `data_report.md` |
| Augmentation (train only) | random crop 70–100%, flip, ±10° rotation, mild brightness/contrast, blur (20%), Gaussian noise (30%) | Mild, because the images already carry Roboflow rotations and mosaics; no hue change, since colour carries redness and pigmentation |
| Class imbalance | inverse-frequency class weights | combination, hyperpigmentation and redness are under 9% each |
| Optimiser | AdamW, lr 3e-4, weight decay 0.05, 1 warm-up epoch then cosine decay | |
| Loss | cross-entropy, label smoothing 0.1 | noisy labels |
| Epochs | up to 20, early stop after 5 without validation macro-F1 gain | |
| Model selection | best validation macro-F1 | accuracy alone hides weak minority classes |

## Results

Result files from each Colab run (everything except `model.pt`) are copied to
[`results/`](results/) for the report. Model weights stay in Drive (`My Drive/SkinIQ/models/`).

| Run | Model | Test accuracy | Macro F1 |
|---|---|---:|---:|
| `skin_condition` | EfficientNet-V2-S | 93.1% | 93.2% |
| `skin_type` v1 | EfficientNet-V2-S | 31.6% | 29.5% |
| `skin_type` v2 | EfficientNet-V2-B0, anti-overfitting settings | 29.8% | 28.3% |

**Decision: skin type comes from the questionnaire** (`skiniq/questionnaire.py`,
`SKIN_TYPE_IMAGE_WEIGHT = 0.0` in `skiniq/config.py`). v2 halved the gap between validation
and training loss (1.14 → 0.60), so overfitting was reduced, but validation macro-F1 still
plateaued at about 0.33, the same as v1 (see `results/skin_type_v2/comparison_v1_v2.png`).
Two different set-ups reaching the same ceiling points to the data, not the training: with
these labels, skin type cannot be predicted from photos much better than chance (25%). The
CNN is used for the six skin conditions.

## Outputs (`models/<task>/`, not committed)

| File | Contents |
|---|---|
| `model.pt` | best checkpoint, class labels, model name, image size |
| `metrics.json` | test accuracy, macro/weighted precision, recall, F1, per-class scores |
| `history.csv` | train/val loss, val accuracy and macro-F1 per epoch |
| `confusion_matrix.csv` / `.png` | test confusion matrix (counts and row %) |
| `training_curves.png` | loss and validation curves (written by the notebook) |

The app loads a checkpoint with `skiniq.vision.model.SkinClassifier.load(path)`.
