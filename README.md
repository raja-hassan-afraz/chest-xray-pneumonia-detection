# Chest X-ray Pneumonia Detection

A small PyTorch project that classifies chest X-rays as normal or pneumonia. It compares a small CNN trained from scratch with a pretrained ResNet-18, and uses Grad-CAM to check where the model is looking.

This is a learning project. It is not intended for clinical use.

## Results

**Not trained on the real data yet.** The notebook writes the numbers below to `results.json`.

| Model | AUC | Sensitivity | Specificity | Accuracy |
| --- | --- | --- | --- | --- |
| Small CNN | pending | pending | pending | pending |
| ResNet-18 | pending | pending | pending | pending |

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

- All images are of children, so the model may not work on adults.
- The images are small, so fine detail is lost.
- The data comes from one source, and there is no test on another hospital's images.

## Use of AI

The code and the first version of this README were written with Claude, an AI assistant.

## References

- Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018.
