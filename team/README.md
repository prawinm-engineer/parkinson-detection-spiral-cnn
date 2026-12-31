# Spiral classification experiments

[Project overview](../README.md) · [Main notebook](notebooks/parkinsons_detection_main.ipynb) · [Kaggle notebook](notebooks/parkinsons_detection_kaggle.ipynb) · [Project presentation](docs/Parkinson_Screening.pptx)

The notebooks document the image preparation, CNN training and evaluation workflow for the healthy and Parkinson’s drawing labels.

![Spiral classification workflow](assets/pipeline.jpg)

## Run the notebooks

From the repository root, use a separate Python environment for the notebook dependencies.

```bash
cd team
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/parkinsons_detection_main.ipynb
```

Review the dataset paths before running the cells. The main notebook assumes a Colab workspace under `/content`. The [Kaggle notebook](notebooks/parkinsons_detection_kaggle.ipynb) uses a relative dataset directory.

## Reading the results

The training loop used the test partition for validation. The curves show how the model behaved during training. They cannot establish performance on an independent set of participants.

| Learning curves | Confusion matrix |
| --- | --- |
| ![Accuracy and loss](assets/training_accuracy_loss.png) | ![Classification counts](assets/confusion_matrix.png) |

[Dataset and reference architecture](https://github.com/Yuvnish017/Parkinsons_Disease_Detection_using_Parkinsons_Spiral_Drawing) · [MIT License](LICENSE)
