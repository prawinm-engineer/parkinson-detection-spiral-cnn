# Parkinson’s spiral drawings · Image classification

This project classifies hand-drawn spirals using two approaches. A logistic regression model measures ink density across a grid, while a convolutional neural network learns features directly from the drawing.

![Examples of the two dataset labels from the experiment notebook](team/assets/sample_images.png)

**72 training images · 30 test images · 22 correct predictions**  
The included logistic regression model scored **73.3%** on the supplied test partition. This is an image classification exercise. Scores have no clinical interpretation.

## Try the saved model

Use Python 3.12 in a virtual environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python predict.py drawing.png
```

Replace `drawing.png` with a cropped drawing on a light background. The command prints a dataset label and the model score for the `parkinson` class. The cutoff is 0.5. The model assigns a label even to unrelated images.

## Reproduce the experiment

```bash
python fetch_data.py
python train_model.py
python -m unittest -v
```

The download script verifies both [source archives](https://github.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing/tree/ebbc67fae790eaf5bb85791f7b66818bfb0af618/dataset) against SHA-256 digests. You can also place the original `train_set.npz` and `test_set.npz` under `data/` before running the script.

Training writes model parameters and metrics to `outputs/`. Prediction prefers a locally trained baseline and otherwise loads [the bundled weights](models/baseline.npz). The [reference metrics](models/baseline.json) remain unchanged.

```mermaid
flowchart TD
    A[Drawing] --> B[128 × 128 grayscale]
    B --> C[Mean ink in 16 × 16 grid]
    B --> D[Convolutional features]
    C --> E[Logistic regression]
    D --> F[Global pooling and sigmoid]
    E --> G[Class score]
    F --> G
```

## Where the baseline makes mistakes

| Actual label | Predicted healthy | Predicted parkinson |
| --- | ---: | ---: |
| healthy | 11 | 4 |
| parkinson | 4 | 11 |

Each grid cell holds the average darkness of an 8 × 8 pixel block. This representation retains coarse shape and location. Moving a drawing on the page can change its score. With only 30 test images, a single changed prediction shifts accuracy by 3.3 percentage points.

The loader rejects exact cross-split duplicates after resizing. The archives contain images and labels without participant identifiers, so participant independence remains unverified.

## Train the CNN

```bash
python -m pip install -r requirements-cnn.txt
python train_model.py --cnn
python predict.py drawing.png --cnn
```

The CNN reserves 20% of the training partition for stratified validation. It uses rotation augmentation, three convolutional layers, global average pooling and early stopping. The test partition is evaluated after training. Check `outputs/cnn.json` for that run’s metrics. CNN weights are not bundled.

## CNN experiments

The [experiment notes](team/README.md) cover the training workflow and results. These notebooks used the test partition for validation during training. Their learning curves and the independently evaluated baseline answer different questions.

[Main notebook](team/notebooks/parkinsons_detection_main.ipynb) · [Kaggle notebook](team/notebooks/parkinsons_detection_kaggle.ipynb) · [Presentation](team/docs/Parkinson_Screening.pptx) · [Pipeline](team/assets/pipeline.jpg)

| Training data | Learning curves |
| --- | --- |
| ![Class counts](team/assets/train_class_distribution.png) | ![Training curves](team/assets/training_accuracy_loss.png) |
| **CNN confusion matrix** | **CNN predictions** |
| ![CNN confusion matrix](team/assets/confusion_matrix.png) | ![CNN predictions](team/assets/prediction_examples.png) |

Dataset and reference architecture by [Yuvnish017](https://github.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing). This repository does not distribute the training archives.

[License](LICENSE) · [Notebook license](team/LICENSE)

---

**[Prawin M](https://github.com/prawinm-engineer)** · Project co-developer and repository maintainer  
Biomedical Engineering · PSG College of Technology
