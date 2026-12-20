# Satellite Image Classification using CNN and Transfer Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.10%25-brightgreen)
![Tests](https://img.shields.io/badge/Tests-8%20Passed-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-EuroSAT-blue)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-green)

## 1. Project Overview

An end-to-end deep learning project for satellite image classification using Convolutional Neural Networks (CNNs), transfer learning, and explainable artificial intelligence.

The project uses a pretrained ResNet18 architecture to classify satellite images into 10 land-use and land-cover categories from the EuroSAT RGB dataset.

The complete workflow includes dataset preparation, image preprocessing, data augmentation, model training, fine-tuning, performance evaluation, explainable predictions, automated testing, and an interactive Streamlit application.

The final model achieved **98.10% test accuracy and a macro F1-score of 0.9804** after training on an NVIDIA Tesla T4 GPU using Google Colab.

## 2. Project Objectives

- Develop an end-to-end computer vision classification pipeline.
- Apply transfer learning using ImageNet-pretrained CNN architectures.
- Implement two-stage model training and fine-tuning.
- Evaluate classification performance using multiple evaluation metrics.
- Provide visual explanations using Gradient-weighted Class Activation Mapping (Grad-CAM).
- Build an interactive application for satellite image classification.
- Support reproducible experiments and automated software testing.

## 3. Key Features

- ResNet18-based satellite image classification.
- ImageNet-pretrained model weights.
- Two-stage transfer learning and fine-tuning.
- Automated EuroSAT dataset preparation.
- Stratified training, validation, and testing splits.
- Image preprocessing and data augmentation.
- AdamW optimization.
- OneCycleLR learning rate scheduling.
- Label smoothing.
- Early stopping and best-model checkpointing.
- CPU and GPU training support.
- Class-wise precision, recall, and F1-score.
- Confusion matrix and training curve visualization.
- Top-5 class predictions with confidence scores.
- Grad-CAM-based visual explanations.
- Interactive Streamlit application.
- Custom image upload and example image selection.
- Eight passing automated tests.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | CNN, ResNet18, Transfer Learning |
| Data Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Explainable AI | Grad-CAM |
| Application | Streamlit |
| Testing | Pytest |
| GPU Computing | CUDA, NVIDIA Tesla T4 |
| Training Environment | Google Colab |
| Development Environment | VS Code |
| Version Control | Git, GitHub |

## 5. Dataset

The project uses the EuroSAT RGB dataset, a satellite image classification dataset based on Sentinel-2 satellite imagery.

### Dataset Characteristics

| Property | Value |
|---|---|
| Dataset | EuroSAT RGB |
| Total Images | 27,000 |
| Number of Classes | 10 |
| Original Image Size | 64 × 64 pixels |
| Model Input Size | 128 × 128 pixels |
| Image Channels | RGB |
| Training Images | 18,900 |
| Validation Images | 4,050 |
| Testing Images | 4,050 |

### Dataset Distribution

| Dataset Split | Images | Percentage |
|---|---:|---:|
| Training | 18,900 | 70% |
| Validation | 4,050 | 15% |
| Testing | 4,050 | 15% |
| Total | 27,000 | 100% |

### Classification Categories

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

The dataset is downloaded and prepared automatically using the provided dataset preparation script.

Original dataset: https://github.com/phelber/eurosat

## 6. System Architecture

```mermaid
flowchart TD
    A[EuroSAT RGB Dataset] --> B[Dataset Preparation]
    B --> C[Train Validation Test Split]
    C --> D[Image Preprocessing]
    D --> E[Training Data Augmentation]
    E --> F[Pretrained ResNet18]
    F --> G[Stage 1: Classification Head Training]
    G --> H[Stage 2: Full Model Fine-Tuning]
    H --> I[Best Model Checkpoint]
    I --> J[Test Set Evaluation]
    J --> K[Performance Reports]
    I --> L[Streamlit Application]
    L --> M[Top-5 Predictions]
    L --> N[Grad-CAM Explanation]
```

## 7. Model Architecture

The final model uses ResNet18, a residual convolutional neural network pretrained on ImageNet.

Transfer learning allows the model to reuse previously learned visual representations and adapt them to satellite image classification.

| Model Property | Configuration |
|---|---|
| Architecture | ResNet18 |
| Pretrained Weights | ImageNet |
| Input Dimensions | 128 × 128 × 3 |
| Feature Vector | 512 |
| Output Classes | 10 |
| Classification Head Parameters | 5,130 |
| Total Model Parameters | 11,181,642 |
| Checkpoint Size | Approximately 44.8 MB |

The codebase supports alternative CNN architectures, including ResNet50, EfficientNet-B0, and MobileNetV3-Large.

The reported full-dataset experimental results in this README correspond exclusively to ResNet18.

## 8. Data Preprocessing and Augmentation

The image preprocessing pipeline prepares satellite images for CNN training and inference.

The pipeline includes:

- Image resizing.
- Image cropping.
- RGB image processing.
- Conversion to PyTorch tensors.
- ImageNet-based normalization.
- Random training image transformations.
- Horizontal and optional vertical flipping.

Training augmentation is applied to improve generalization. Validation and testing use evaluation transformations without random training augmentation.

## 9. Training Methodology

The model is trained using a two-stage transfer learning strategy.

### Stage 1: Classification Head Training

The pretrained backbone parameters are frozen, and the classification head is trained to recognize the 10 EuroSAT categories.

| Parameter | Value |
|---|---|
| Epochs | 2 |
| Learning Rate | 0.001 |
| Trainable Parameters | 5,130 |
| Final Training Accuracy | 82.83% |
| Final Validation Accuracy | 89.21% |

### Stage 2: Full Model Fine-Tuning

The backbone parameters are unfrozen, allowing the entire network to adapt to the satellite image dataset.

| Parameter | Value |
|---|---|
| Epochs | 4 |
| Learning Rate | 0.0001 |
| Trainable Parameters | 11,181,642 |
| Final Training Accuracy | 97.26% |
| Final Validation Accuracy | 98.20% |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Learning Rate Scheduler | OneCycleLR |
| Loss Function | Cross-Entropy Loss |
| Label Smoothing | 0.1 |
| Batch Size | 32 |
| Image Size | 128 × 128 |
| Total Epochs | 6 |
| DataLoader Workers | 2 |
| Vertical Flip | Enabled |
| Training Device | CUDA |
| GPU | NVIDIA Tesla T4 |
| Training Platform | Google Colab |
| Reported Training Duration | 4.2 minutes |

## 10. Experimental Results

Two experiments were performed: a small CPU-based sanity run and a full-dataset GPU training experiment.

### Experiment Comparison

| Metric | CPU Experiment | Full GPU Experiment |
|---|---:|---:|
| Training Images | 500 | 18,900 |
| Validation Images | 500 | 4,050 |
| Testing Images | 500 | 4,050 |
| Epochs | 2 | 6 |
| Test Accuracy | 76.80% | **98.10%** |
| Macro F1-score | 0.7602 | **0.9804** |
| Hardware | Laptop CPU | NVIDIA Tesla T4 |

The full experiment achieved a 21.30 percentage-point higher test accuracy than the small CPU experiment.

The experiments differ in dataset size, training duration, and hardware. Therefore, the improvement cannot be attributed solely to GPU acceleration.

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **98.10%** |
| Macro F1-score | **0.9804** |
| Best Validation Accuracy | **98.20%** |
| Final Training Accuracy | 97.26% |
| Final Training Loss | 0.6048 |
| Final Validation Loss | 0.5701 |
| Test Dataset Size | 4,050 |
| Reported Training Duration | 4.2 minutes |

### Epoch-wise Training Performance

| Epoch | Stage | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
|---|---|---:|---:|---:|---:|
| 1 | Head Training | 65.13% | 88.91% | 1.3462 | 0.8488 |
| 2 | Head Training | 82.83% | 89.21% | 0.9653 | 0.8339 |
| 3 | Fine-Tuning | 89.49% | 96.02% | 0.8152 | 0.6545 |
| 4 | Fine-Tuning | 94.65% | 97.38% | 0.6774 | 0.5938 |
| 5 | Fine-Tuning | 96.46% | 98.10% | 0.6262 | 0.5698 |
| 6 | Fine-Tuning | 97.26% | 98.20% | 0.6048 | 0.5701 |

## 11. Class-wise Evaluation

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| AnnualCrop | 0.9930 | 0.9467 | 0.9693 | 450 |
| Forest | 0.9889 | 0.9889 | 0.9889 | 450 |
| HerbaceousVegetation | 0.9586 | 0.9778 | 0.9681 | 450 |
| Highway | 0.9892 | 0.9760 | 0.9826 | 375 |
| Industrial | 0.9973 | 0.9893 | 0.9933 | 375 |
| Pasture | 0.9574 | 0.9733 | 0.9653 | 300 |
| PermanentCrop | 0.9554 | 0.9707 | 0.9630 | 375 |
| Residential | 0.9978 | 0.9933 | 0.9955 | 450 |
| River | 0.9738 | 0.9920 | 0.9828 | 375 |
| SeaLake | 0.9912 | 1.0000 | 0.9956 | 450 |

### Key Findings

- All ten categories achieved F1-scores above 96%.
- SeaLake achieved the highest F1-score of 99.56%.
- SeaLake achieved 100% recall on the test dataset.
- Residential and Industrial achieved F1-scores above 99%.
- PermanentCrop achieved the lowest F1-score of 96.30%.
- AnnualCrop achieved the lowest recall of 94.67%.
- Agricultural and vegetation categories offer opportunities for further improvement.

## 12. Performance Visualization

### Confusion Matrix

The confusion matrix provides a detailed representation of correct and incorrect predictions across the ten land-use categories.

![Confusion Matrix](reports/confusion_matrix.png)

### Training and Validation Curves

The training curves illustrate the development of model accuracy and loss during the two-stage training process.

![Training Curves](reports/training_curves.png)

The training and validation losses decreased substantially throughout training. Validation accuracy continued to improve, although validation loss increased slightly during the final epoch.

The complete numerical evaluation results are available in:

[Model Evaluation Metrics](reports/metrics.json)

## 13. Explainable AI with Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize image regions that contribute to the model's classification decisions.

The application generates a heatmap using gradients and convolutional feature maps from the CNN.

Grad-CAM provides:

- Visual explanations of model predictions.
- Identification of influential image regions.
- Qualitative analysis of model behavior.
- Support for investigating incorrect classifications.

Grad-CAM is an explanatory visualization technique and does not guarantee that the model's reasoning is correct.

## 14. Interactive Streamlit Application

The project includes a locally executable Streamlit application for satellite image classification.

### Application Features

- Select predefined satellite image examples.
- Upload custom satellite images.
- Display the predicted land-use category.
- Display the top-five predicted categories.
- Visualize prediction confidence scores.
- Generate Grad-CAM heatmaps.
- Display model architecture and evaluation metrics.

The application uses the trained ResNet18 checkpoint for inference.

## 15. Project Structure

```text
image-classifier-cnn/
│
├── assets/
│   └── examples/
│
├── models/
│   └── model.pt
│
├── reports/
│   ├── confusion_matrix.png
│   ├── metrics.json
│   └── training_curves.png
│
├── src/
│   └── imgcls/
│       ├── __init__.py
│       ├── data.py
│       ├── gradcam.py
│       ├── model.py
│       ├── prepare_data.py
│       └── train.py
│
├── tests/
│   └── test_imgcls.py
│
├── app.py
├── Makefile
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

The dataset, virtual environment, backup files, and experimental training directories are excluded from version control.

Example images and model checkpoints are subject to applicable redistribution permissions.

## 16. Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python version.
- Git.
- Internet connection for downloading dependencies and the dataset.
- CUDA-compatible GPU for accelerated training (optional).

### Step 1: Clone the Repository

```bash
git clone https://github.com/rohanparmar27/image-classifier-cnn.git
cd image-classifier-cnn
```

### Step 2: Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

A dependency snapshot is also provided in `requirements-lock.txt`.

The appropriate PyTorch installation may vary depending on the operating system and CUDA configuration.

### Step 4: Configure Python Path

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

Linux or macOS:

```bash
export PYTHONPATH=src
```

## 17. Dataset Preparation

Download and prepare the EuroSAT dataset:

```bash
python -m imgcls.prepare_data --dataset eurosat
```

The dataset preparation script creates the training, validation, and testing splits under:

```text
data/eurosat/
```

The dataset is not included directly in the repository.

## 18. Reproduce Model Training

### Full GPU Training

The following command reproduces the configuration used for the reported full-dataset experiment:

```bash
python -m imgcls.train --data-dir data/eurosat --arch resnet18 --img-size 128 --batch-size 32 --workers 2 --head-epochs 2 --finetune-epochs 4 --vertical-flip --device cuda --out-dir runs/full_gpu
```

This experiment requires a CUDA-compatible GPU.

### Quick CPU Training

For machines with limited computing resources:

```bash
python -m imgcls.train --data-dir data/eurosat --arch resnet18 --img-size 128 --batch-size 8 --workers 0 --limit-per-class 50 --head-epochs 1 --finetune-epochs 1 --device cpu --vertical-flip --out-dir runs/quick_cpu
```

For low-memory Windows systems, the following environment variables may help reduce excessive CPU thread usage:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
```

### Training Outputs

Each experiment generates:

```text
runs/full_gpu/
├── models/
│   └── model.pt
└── reports/
    ├── confusion_matrix.png
    ├── metrics.json
    └── training_curves.png
```

Separate output directories prevent experimental training runs from overwriting the final application checkpoint.

Exact numerical results may vary depending on hardware, software versions, and computational nondeterminism.

## 19. Run the Streamlit Application

The application expects a compatible trained checkpoint at `models/model.pt` and evaluation metrics at `reports/metrics.json`.

If the checkpoint is not distributed with the repository, train the model locally or using Google Colab and copy the generated checkpoint and reports into their corresponding directories.

Windows PowerShell:

```powershell
Copy-Item runs/full_gpu/models/model.pt models/model.pt -Force
Copy-Item runs/full_gpu/reports/* reports/ -Force
```

Start the application:

```bash
streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

Select an example satellite image or upload an image to generate a prediction and visual explanation.

Only load model checkpoints from trusted sources.

## 20. Automated Testing

The project includes automated tests implemented using Pytest.

The test suite covers components related to:

- CNN model construction.
- Alternative model classification heads.
- Image preprocessing and transformations.
- Training pipeline execution.
- Model checkpoint loading.
- Streamlit application functionality.

Run the tests:

```bash
python -m pytest -q
```

### Latest Local Test Result

```text
........ [100%]
8 passed in 28.44s
```

All eight automated tests passed during the final local testing session on December 20, 2026.

## 21. Potential Applications

Satellite image classification can support applications in:

- Agricultural land monitoring.
- Environmental monitoring.
- Urban development analysis.
- Land-use and land-cover mapping.
- Forest monitoring.
- Water body identification.
- Infrastructure analysis.
- Remote sensing research.

These are potential application areas. The current project is a research and portfolio prototype rather than a production-ready remote sensing system.

## 22. Limitations

- The model is trained exclusively on the EuroSAT RGB dataset.
- Multispectral satellite bands are not used.
- Performance on satellite imagery from other sensors or geographic regions has not been evaluated.
- Geographic separation between training and testing images has not been independently established.
- Duplicate-image and spatial leakage analysis has not been performed.
- Prediction confidence scores have not been formally calibrated.
- Only ResNet18 has been evaluated through the reported full-dataset training experiment.
- Grad-CAM explanations provide qualitative visual interpretations rather than guaranteed causal explanations.
- The Streamlit application has been tested locally and is not presented as a production cloud deployment.

## 23. Future Improvements

- Compare ResNet18 with ResNet50, EfficientNet-B0, and MobileNetV3-Large.
- Evaluate additional satellite imagery datasets.
- Incorporate multispectral Sentinel-2 imagery.
- Perform geographically independent dataset splitting.
- Investigate duplicate images and potential data leakage.
- Implement confidence calibration.
- Perform systematic hyperparameter optimization.
- Add experiment tracking using MLflow.
- Export the trained model to ONNX.
- Containerize the application using Docker.
- Implement continuous integration and deployment.
- Deploy the application to a cloud platform.

These improvements are proposed future work and are not claimed as completed features.

## 24. Development and Reproducibility

This project was developed with the assistance of AI-based coding tools.

My practical contributions include:

- Configuring the local Python development environment.
- Preparing and downloading the EuroSAT dataset.
- Executing CPU-based training experiments.
- Configuring GPU training using Google Colab.
- Training and fine-tuning the ResNet18 model on the complete dataset.
- Reproducing and evaluating model performance.
- Integrating the GPU-trained checkpoint into the local Streamlit application.
- Testing the ten predefined image categories.
- Executing automated software tests.
- Troubleshooting environment, memory, encoding, and application issues.
- Preparing project documentation and version control configuration.

The experimental results reported in this README were generated during my own training and evaluation runs.

## 25. References and Acknowledgements

### EuroSAT Dataset

Helber, P., Bischke, B., Dengel, A., and Borth, D. (2019).

*EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.*

IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing.

- Repository: https://github.com/phelber/eurosat
- Paper: https://arxiv.org/abs/1709.00029

### ResNet

He, K., Zhang, X., Ren, S., and Sun, J. (2016).

*Deep Residual Learning for Image Recognition.*

- Paper: https://arxiv.org/abs/1512.03385

### Grad-CAM

Selvaraju, R. R., et al. (2017).

*Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.*

- Paper: https://arxiv.org/abs/1610.02391

### Frameworks and Tools

- PyTorch: https://pytorch.org/
- Torchvision: https://github.com/pytorch/vision
- Streamlit: https://streamlit.io/
- Google Colab: https://colab.research.google.com/
- Pytest: https://docs.pytest.org/

## 26. Licensing and Third-Party Resources

This project is intended for educational, research, and professional portfolio purposes.

EuroSAT imagery, ImageNet-pretrained weights, third-party libraries, and other external resources remain subject to their respective licenses and usage conditions.

Dataset attribution does not automatically grant redistribution rights. Users should consult the original dataset and pretrained model providers for applicable terms.

No additional license or redistribution rights are asserted over third-party materials.

## 27. Author

**Rohankumar Rajendralal Parmar**

Computer Science | Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision

- GitHub: https://github.com/rohanparmar27
- Portfolio: https://rohanparmar27.github.io/

---

Developed as an end-to-end machine learning portfolio project demonstrating transfer learning, computer vision, explainable AI, GPU-based training, model evaluation, and interactive inference.