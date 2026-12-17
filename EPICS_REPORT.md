
  

## Abstract

  

Manual inspection of ceramic tiles can be repetitive, and visible defects may be missed or classified inconsistently. This project develops **SmartTile AI**, an academic prototype that screens a tile photograph as either normal or defective. The system uses transfer learning with an EfficientNet-B0 image classifier and provides a Streamlit dashboard for uploading an image, viewing the predicted class and model probability estimates, and optionally inspecting a Grad-CAM visualization.

  

The model was trained and evaluated using the original images in the public *ceramics-defects-detection* dataset. The prepared data contains 1,054 training images, 226 validation images, and 320 held-out test images. The saved training history reaches 100% training accuracy, and the evaluation report records 100% accuracy on the test split (320/320 correct). These perfect scores must be interpreted cautiously: 1,600 images from a limited number of physical samples provide limited diversity for assessing generalization, and the project uses image-level splits without verified sample IDs. The prototype is for educational demonstration and is not a certified industrial inspection system.

  

## 1. Introduction

  

Quality inspection is an important part of ceramic tile production. Visible flaws can affect product quality and may lead to rework or rejection. Manual visual checks require sustained attention and can vary between inspectors.

  

SmartTile AI explores whether an image-classification model can assist an inspector by flagging a tile image as **normal** or **defective**. The intended use is a simple demonstration: a person uploads an image and receives a screening result for further human review. The system does not replace an inspector or make a production-line decision.

  

## 2. Problem Statement

  

Manual visual inspection of ceramic tile images can be repetitive and inconsistent. A small, accessible computer-vision prototype could demonstrate how image classification may support preliminary screening. The project investigates a binary classifier and an image-upload dashboard using an existing public dataset.

  

## 3. Aim and Objectives

  

### Aim

 
To develop and evaluate an explainable image-classification prototype for binary normal/defective ceramic tile screening.

  

### Objectives

  

1. Prepare reproducible training, validation, and test splits from the dataset's original images.

2. Train a transfer-learning image classifier for normal-versus-defective recognition.

3. Evaluate the classifier using accuracy, precision, recall, F1-score, and a confusion matrix.

4. Provide an optional Grad-CAM visualization as a coarse indication of image regions influencing a prediction.

5. Build a simple dashboard for image upload and presentation of the screening result.

  

## 4. Scope

  

The project's scope is deliberately limited to **binary image classification**:

  

- The input is one still image in JPG, PNG, or WEBP format.

- The output is a normal/defective class prediction and model-generated probability estimates.

- Grad-CAM can be shown as an approximate visualization of influential image regions.

- The model does **not** locate or segment a defect precisely.

- The model does **not** identify defect subtypes such as cracks, deformations, or glaze defects; the dataset does not provide those separate labels.

- No factory deployment, live camera integration, or certified quality-control decision is claimed.

  

## 5. Dataset

  

The project uses the public **ceramics-defects-detection** dataset, Version 1, hosted on Mendeley Data. The dataset description reports 1,600 RGB images at 4096 × 3072 pixels: 800 normal and 800 defective images. It also notes that the images were collected from a limited number of physical samples.

  

The original dataset's `Treino` and `Teste` folders were used. The augmented `amostra_processada` data was excluded. The supplied test set was retained as the held-out test set; a validation set was split from the training folder.

  


| Split | Defective (`defeituosas`) | Normal (`normais`) | Total |
|---|---:|---:|---:|
| Training | 527 | 527 | 1,054 |
| Validation | 113 | 113 | 226 |
| Held-out test | 160 | 160 | 320 |
| **Total used** | **800** | **800** | **1,600** |

  

### Dataset image

 

![alt text](image.png)

  

## 6. Methodology

  

### 6.1 Data preparation

  

Images were organized by class and split into train, validation, and test folders. The supplied `Teste` folder was used unchanged as the test set. The validation data was separated from `Treino` using a fixed random seed and stratified class-wise splitting.

  

Training images are resized to 224 × 224 pixels. Training-time augmentation includes random horizontal and vertical flips, small rotations, and modest brightness, contrast, and saturation changes. Evaluation images are resized and normalized without random augmentation.

  

### 6.2 Model

  

The completed run recorded in the project uses **EfficientNet-B0** with a two-class output layer. The project also contains an implementation option for MobileNetV3-Small, but a comparative MobileNetV3-Small result is not present in the saved reports and is therefore not reported here.

  

The model is trained with cross-entropy loss and the AdamW optimizer. The configured training procedure uses a learning rate of 0.0001, a batch size of 16, a maximum of 15 epochs, a learning-rate scheduler, and early stopping.

  

### 6.3 Dashboard

  

The Streamlit dashboard allows a user to upload a tile image and view:

  

- The predicted screening result (defect detected / no defect detected).

- The predicted-class confidence and estimated defect probability.

- Class probabilities.

- An optional Grad-CAM overlay.

  

The displayed probabilities are model outputs and have not been calibrated. They should not be interpreted as guaranteed probabilities of defect.

  

### 6.4 Tools and technologies

  

| Area | Technology |
|---|---|
| Programming language | Python |
| Deep-learning framework | PyTorch and torchvision |
| Image handling | Pillow |
| Data and metrics | NumPy, pandas, scikit-learn |
| Dashboard | Streamlit |
| Explainability visualization | Grad-CAM |

  

## 7. System Design and Implementation

  

The workflow is:

  

1. Read labelled original tile images.

2. Prepare train, validation, and held-out test folders.

3. Train the image classifier using the training split and monitor validation performance.

4. Evaluate the selected checkpoint on the held-out test split.

5. Load the trained checkpoint in the dashboard.

6. Preprocess an uploaded image, produce a prediction, and optionally generate Grad-CAM.

  

### Architecture / workflow figure

  

> **[Insert Figure 2: Project workflow or system architecture diagram.]**

  

### Dashboard screenshot

  

> **[Insert Figure 3: SmartTile AI dashboard before an image is uploaded.]**

  

### Example inference screenshot

  

> **[Insert Figure 4: Dashboard showing an uploaded sample, its prediction, and model probabilities.]**

  

### Grad-CAM screenshot

  

> **[Insert Figure 5: Example Grad-CAM overlay. Briefly describe whether the highlighted area appears relevant; do not treat it as a defect mask.]**

  

## 8. Experimental Results

  

### 8.1 Training summary

  

The saved training summary reports that EfficientNet-B0 selected epoch 15 as its best validation checkpoint.

  

| Measure | Recorded value |
|---|---:|
| Model | EfficientNet-B0 |
| Best epoch | 15 |
| Training accuracy at epoch 15 | 100.00% |
| Validation accuracy at epoch 15 | 100.00% |
| Best validation loss | 0.00001025 |
| Test loss | 0.00002785 |
| Test accuracy | 100.00% |

  

### 8.2 Held-out test metrics

  

The saved classification report contains the following results on 320 test images:

  

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Defective (`defeituosas`) | 1.00 | 1.00 | 1.00 | 160 |
| Normal (`normais`) | 1.00 | 1.00 | 1.00 | 160 |
| **Overall accuracy** |  |  | **1.00** | **320** |
| Macro average | 1.00 | 1.00 | 1.00 | 320 |
| Weighted average | 1.00 | 1.00 | 1.00 | 320 |

  

### Confusion matrix

  

The class order is `defeituosas`, then `normais`; rows are actual labels and columns are predicted labels.

  

| Actual \ Predicted | Defective | Normal |
|---|---:|---:|
| Defective | 160 | 0 |
| Normal | 0 | 160 |

  

> **[Insert Figure 6: `reports/confusion_matrix.png`.]**

  

## 9. Discussion

  

The saved training history reaches 100% training accuracy, and the saved test report shows perfect classification on the 320-image held-out test split. These results apply only to this particular dataset and split; they do not establish that the model will achieve perfect performance on new tiles, cameras, lighting conditions, or production lines. The training accuracy is accumulated while the model weights are updated batch by batch and training augmentation is applied; it is not a separate, fixed-input evaluation of the final checkpoint on the entire training set.

The dataset contains 1,600 images in total, which is a modest amount for training and reliably evaluating a deep-learning vision model across real-world variation. More importantly, its images come from a limited number of physical samples. An audit found no byte-identical image files across the prepared splits, but a coarse perceptual-hash comparison (32 × 32 grayscale resize, low-frequency DCT hash, nearest same-class training image, Hamming distance at most four) found very close same-class train/test image pairs for 157 of 160 normal test images and 98 of 160 defective test images. This comparison indicates strong visual similarity, not verified duplicate identity; repeated views or similar backgrounds are plausible and need sample-level investigation.

The capture patterns also differ by class in the supplied files: normal images use a consistent capture-date filename prefix, while defective images include several filename patterns and image dimensions. The model could therefore learn capture-session, background, or framing cues in addition to the defect itself. These observations make similarity or acquisition bias a plausible explanation for the perfect test score, but do not prove which cues the model used. A follow-up should collect more varied images, inspect image groups and capture metadata, and keep all views of a physical tile or capture session in one split where possible. The test score should not be described as proof of perfect performance in practical use.

  

The dashboard's confidence values are not calibrated and may be high even when a new image differs from the training data. Grad-CAM gives a coarse visual explanation, not a precise localization of a defect. Human review remains necessary.

  

### Your observations

  

## 10. Societal and Environmental Impact

### Potential societal benefits

An image-based screening aid could help make preliminary inspection more consistent and draw attention to tiles that may need closer human review. A simple dashboard also makes the project accessible for demonstration and learning about computer vision. If such a tool were validated and used appropriately, it might support inspectors by prioritizing images for review; it should not be used to replace workers or make consequential quality decisions without human oversight.

### Potential environmental benefits

Finding defects earlier could, in principle, help a manufacturer investigate process problems and route some affected tiles to suitable rework or recycling instead of disposal. This project does not measure changes in waste, energy use, emissions, or material recovery. Any environmental benefit depends on real production practices and whether flagged tiles can actually be recovered.

### Risks and responsible use

The reported perfect test result does not guarantee reliable predictions in other settings. A false negative could allow a defective tile to pass inspection, while a false positive could lead to unnecessary rejection or rework. Images may differ by lighting, camera, tile design, or production process. Therefore, the prototype should be treated as a decision-support demonstration, with human review, further independent testing, and clear communication of its limitations before any practical deployment.

## 11. Limitations

  

1.  **Limited dataset size and diversity (main limitation):** the dataset contains 1,600 images, but the publisher reports that they come from a limited number of physical samples. This is not enough diversity to establish robust performance across the many tile types, defect appearances, cameras, and environments encountered in practice. The 100% training accuracy and 100% test accuracy may reflect the limited and potentially similar examples rather than broad generalization. The training accuracy is an online metric collected during batch updates, not a separately recomputed final-checkpoint score.

2.  **Binary labels only:** the dataset does not support training or evaluation of separate defect-type classes.

3.  **Similarity and acquisition bias:** no byte-identical images were found across splits, but a coarse perceptual-hash audit found many very similar same-class pairs. Filename/date and image-dimension patterns also vary by class. This raises a risk that performance depends partly on repeated views or capture conditions rather than only on tile defects; it does not establish that this is the cause of the 100% result.

4.  **Image-level split:** the split does not group images by physical tile or capture session, so related images could occur across splits and inflate the measured test accuracy.

5.  **Uncalibrated probabilities:** displayed confidence values are not calibrated measures of real-world certainty.

6.  **Coarse explanations:** Grad-CAM is not a pixel-level defect mask or proof that the model uses the correct visual cues.

7.  **No external validation:** the reported result does not establish performance on other factories, tile types, imaging devices, or lighting.

8.  **Prototype status:** the system is for an academic project and is not certified for industrial quality control.

  

## 12. Conclusion

  

SmartTile AI demonstrates an end-to-end workflow for binary ceramic tile screening: preparing labelled images, fine-tuning a transfer-learning classifier, evaluating it on a held-out test set, and presenting predictions through a Streamlit dashboard. The saved EfficientNet-B0 training history and test report both show 100% accuracy. However, the dataset's modest size and limited physical-sample diversity, together with the image-level split, mean these scores do not establish reliable real-world performance. Further testing with a larger, more diverse, sample-grouped dataset is needed. The system is best presented as an educational screening prototype that supports, but does not replace, human inspection. Potential waste-reduction benefits remain hypothetical and were not measured in this project.
  

## 13. References

  

1. Nascimento, L. A. do, Paulo, O., Paz, G. M. da, & Silva, M. R. M. da (2025). *ceramics-defects-detection* (Version 1). Mendeley Data. https://doi.org/10.17632/47x6jdbr5j.1

2. Mendeley Data dataset page: https://data.mendeley.com/datasets/47x6jdbr5j/1

  

## Reproduction Commands

  

Run these commands from the project directory in PowerShell, after installing the dependencies:

  

```powershell

python scripts\prepare_data.py --source "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Treino"  --test-source  "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Teste"  --clean

python scripts\train.py

python scripts\evaluate.py

streamlit run app.py

```