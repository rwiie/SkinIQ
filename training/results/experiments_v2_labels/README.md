# Training experiments on v2's labels (AI-assisted)

Run with `training/experiments_colab.ipynb` on `data/labels/v2_labels_ai_assisted.csv`
(237 test photos, 29 of them clear skin). The baseline is the v2 model itself
(strong augmentation, learning rate 2e-4, dropout 0.3). Each experiment changes one
setting; ✓ marks the run with the highest validation mean ROC-AUC in that experiment.
Each setting was trained once (one seed).
