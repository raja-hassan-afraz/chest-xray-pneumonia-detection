# Chest X-ray Pneumonia Detection

A small PyTorch project that classifies chest X-rays as normal or pneumonia. It compares a small CNN trained from scratch with a pretrained ResNet-18, and uses Grad-CAM to check where the model is looking.

This is a learning project. It is not intended for clinical use.

## Results

Test set of 624 images (390 pneumonia, 234 normal), trained for 8 epochs on a Colab T4 GPU:

| Model | AUC | Sensitivity | Specificity | Accuracy |
| --- | --- | --- | --- | --- |
| Small CNN | 0.928 | 96.2% | 58.5% | 82.1% |
| ResNet-18 | **0.980** | **99.7%** | **75.6%** | **90.7%** |

ResNet-18 missed 1 of the 390 pneumonia cases, but called 57 of the 234 healthy children ill. The small CNN missed 15 and raised 97 false alarms. These come from one training run, so another run may differ slightly. The full output is in [`results.json`](results.json).

### Where the model looks

![Grad-CAM maps for correct and wrong predictions](grad_cam.png)

Top row: pneumonia cases the model got right. Bottom row: healthy children it called ill. Red marks the areas that pushed it towards "pneumonia".

The red area often covers the centre of the chest, including the heart and spine, and not only the lungs. In one mistake (bottom row, fourth image) it sits on the corner near the "R" marker. So the model may partly rely on things other than signs of pneumonia.

## Data

[PneumoniaMNIST](https://medmnist.com/), part of MedMNIST v2 (CC BY 4.0): 5,856 pediatric chest X-rays at 128 × 128 pixels.

| Split | Images |
| --- | --- |
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |

The notebook downloads the data itself.

## Method

1. **Preparation.** Small rotations and shifts on the training images. No left-right flips, because they would put the heart on the wrong side.
2. **Training.** The loss is weighted because there are more pneumonia images than normal ones. The best epoch is chosen by validation AUC.
3. **Testing.** The test set is used only at the end. Sensitivity and specificity are reported as well as accuracy, because a missed pneumonia and a false alarm are different mistakes.
4. **Checking.** Grad-CAM maps are drawn for correct and wrong predictions.

## Run it

[Open the notebook in Google Colab](https://colab.research.google.com/github/raja-hassan-afraz/chest-xray-pneumonia-detection/blob/main/chest_xray_pneumonia.ipynb), choose a GPU under *Runtime > Change runtime type*, and run all cells.

Or run it locally:

```bash
pip install -r requirements.txt
jupyter notebook chest_xray_pneumonia.ipynb
```

## Limits

- About one in four healthy children was called ill, which is too many for real use.
- All images are of children, so the model may not work on adults.
- The images are small, so fine detail is lost.
- The data comes from one source, and there is no test on another hospital's images.

## Who did what

- **Training and testing:** Raja Hassan Afraz, on Google Colab
- **Code and README:** written with Claude, an AI assistant

## References

- Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018.
