# ASL-Hand-Sign-Classification-A-E-with-CNNs
End-to-end PyTorch CNN that classifies 5 ASL hand signs (A–E). Trained from scratch, improved with controlled ablation experiments (BatchNorm, augmentation, dropout, L2), tested on an external group's data (71.6% acc, Macro AUC 0.948), with a live webcam demo.
# ASL-Hand-Sign-Classification-A-E

Classifying ASL hand signs A–E with PyTorch: an AlexNet-style CNN trained from scratch, three transfer-learning models (ResNet50, EfficientNet-B0, DenseNet121), three ensembles (averaging, voting, stacking), and a webcam demo. All models are tested on 148 photos taken by another group: best ensemble 97.97%, CNN from scratch 71.62%.

## Read a Hand Sign: CNNs and Ensembles on ASL A–E

Five-class image classification (letters A–E) on 1,193 photos (500×500 RGB) that our group of five collected ourselves. Models are trained and validated on our photos, then evaluated once on a test set from a different group (6 people, 148 images) to measure cross-group generalization.

| Model | Training | Test accuracy | Macro / Micro AUC |
|---|---|---|---|
| AlexNet-style CNN (from scratch, my model) | 1,010 images, 4 people | 71.62% (106/148) | 0.948 / 0.945 |
| ResNet50 (frozen backbone + MLP head) | 955 images | 85.14% (126/148) | 0.9745 / 0.9766 |
| EfficientNet-B0 (frozen backbone) | 955 images | 87.84% (130/148) | 0.9792 / 0.9789 |
| DenseNet121 (fully fine-tuned) | 955 images | 95.95% (142/148) | 0.9987 / 0.9980 |
| Ensemble – majority voting | — | 97.30% (144/148) | 0.9931 / 0.9939 |
| Ensemble – stacking (Random Forest) | — | 97.30% (144/148) | 0.9985 / 0.9980 |
| **Ensemble – probability averaging** | — | **97.97% (145/148)** | 0.9968 / 0.9966 |

## Highlights

- **Transfer learning vs from scratch:** pretrained DenseNet121 beats my 5.87M-parameter CNN by 24 percentage points on the same test set.
- **Fine-tuning matters:** DenseNet121 reaches 95.95% fully fine-tuned vs 85.81% with a frozen backbone.
- **Ensembles help weak models most:** averaging adds only 3 correct images over DenseNet121, but 10–13 points over EfficientNet-B0 and ResNet50.
- **Validation is optimistic:** DenseNet121 scores 99.58% on validation vs 95.95% on test; stacking scores 100% on a 72-image holdout vs 97.30% on test.
- **Regularization study (CNN):** baseline, dropout, weight decay, BatchNorm and augmentation compared one factor at a time; BatchNorm gave the biggest gain.
- **Training sanity checks:** initial loss ≈ ln 5, overfit-one-batch test, and an LR range test (suggested 0.175; three values tested by hand).
- **Speed:** copying data to local disk and reducing image size 224 → 128 cut training from 160 s per epoch, enabling dozens of experiments.
- **Data leakage check:** found one duplicate image between our data and the test set (1 image = 0.68 points).
- **Webcam demo:** live prediction with probability bars; verified to reproduce the final test accuracy (106/148).
- Built in Google Colab.

## My contribution

Collected and labeled my part of the dataset, built and evaluated the AlexNet-style CNN and webcam demo, and wrote the group report. Teammates trained the transfer-learning models and integrated the ensembles.
