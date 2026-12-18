# Model Evaluation and Comparison Report

Evaluated on the untouched patient-disjoint test split (816 real NIH ChestX-ray14 images). Per-class thresholds were optimized strictly on the validation split (816 images) using `f1`.

## Macro Comparison Summary

| model       |   parameters_m |   best_epoch |   best_val_loss |   val_macro_roc_auc |   train_seconds |   macro_roc_auc |   macro_pr_auc |   macro_precision_tuned |   macro_recall_tuned |   macro_sensitivity_tuned |   macro_specificity_tuned |   macro_f1_tuned |   macro_f1_default_0.5 |   macro_sensitivity_default_0.5 |   macro_specificity_default_0.5 |
|:------------|---------------:|-------------:|----------------:|--------------------:|----------------:|----------------:|---------------:|------------------------:|---------------------:|--------------------------:|--------------------------:|-----------------:|-----------------------:|--------------------------------:|--------------------------------:|
| densenet121 |           6.97 |            4 |          0.9106 |              0.7268 |          1624.3 |          0.7124 |         0.136  |                  0.1356 |               0.2803 |                    0.2803 |                    0.8882 |           0.166  |                 0.1675 |                          0.4158 |                          0.8283 |
| custom_cnn  |           2.35 |            4 |          0.9302 |              0.6607 |           585.8 |          0.6733 |         0.0919 |                  0.0794 |               0.2787 |                    0.2787 |                    0.8363 |           0.1108 |                 0.1146 |                          0.3463 |                          0.8088 |
| resnet50    |          23.54 |            3 |          0.9385 |              0.6686 |          3124   |          0.6378 |         0.0945 |                  0.0812 |               0.3557 |                    0.3557 |                    0.7721 |           0.1195 |                 0.1035 |                          0.3051 |                          0.8137 |

**Top-performing model by Test Macro ROC-AUC:** `densenet121`

## Per-Class ROC-AUC Across Models

| Disease            |   custom_cnn ROC-AUC |   custom_cnn F1 |   resnet50 ROC-AUC |   resnet50 F1 |   densenet121 ROC-AUC |   densenet121 F1 |
|:-------------------|---------------------:|----------------:|-------------------:|--------------:|----------------------:|-----------------:|
| Atelectasis        |               0.652  |          0.1538 |             0.6836 |        0.2273 |                0.7111 |           0.2713 |
| Cardiomegaly       |               0.8414 |          0.2642 |             0.7296 |        0.14   |                0.9297 |           0.5476 |
| Effusion           |               0.7648 |          0.281  |             0.7678 |        0.3357 |                0.8392 |           0.3814 |
| Infiltration       |               0.6186 |          0.3313 |             0.606  |        0.318  |                0.6225 |           0.3204 |
| Mass               |               0.4422 |          0.0227 |             0.5438 |        0      |                0.5677 |           0.0396 |
| Nodule             |               0.5814 |          0.0488 |             0.5389 |        0.0727 |                0.5843 |           0.0732 |
| Pneumonia          |               0.5924 |          0.0455 |             0.6095 |        0.0299 |                0.6233 |           0.0345 |
| Pneumothorax       |               0.7786 |          0.1355 |             0.7008 |        0.1149 |                0.7684 |           0.1364 |
| Consolidation      |               0.7529 |          0.1519 |             0.8084 |        0.1949 |                0.8267 |           0.15   |
| Edema              |               0.771  |          0      |             0.7292 |        0      |                0.7828 |           0.1026 |
| Emphysema          |               0.6051 |          0      |             0.5651 |        0.0536 |                0.6994 |           0.0769 |
| Fibrosis           |               0.6251 |          0.0683 |             0.6756 |        0.119  |                0.8042 |           0.1905 |
| Pleural_Thickening |               0.4781 |          0.048  |             0.5867 |        0.0671 |                0.6951 |           0      |
| Hernia             |               0.9227 |          0      |             0.3842 |        0      |                0.5191 |           0      |
