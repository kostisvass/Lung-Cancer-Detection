## Lung Cancer Detection (Histopathology Images)

This project builds a **Convolutional Neural Network (CNN)** with TensorFlow/Keras to classify **lung histopathology images** into three categories:

- **lung_aca**: Adenocarcinoma
- **lung_scc**: Squamous cell carcinoma
- **lung_n**: Normal lung tissue

The main implementation lives in the notebook `Lung-Cancer-Detection.ipynb`.

### 1. Project Overview

- **Goal**: Detect lung cancer from microscopic images by training a CNN on labeled histopathology tiles.
- **Input**: Color images (RGB) of lung tissue.
- **Output**: Predicted class (`lung_aca`, `lung_scc`, or `lung_n`) with associated probabilities.
- **Methods**:
  - Image loading and preprocessing with `PIL` and `OpenCV`.
  - Train/validation split using `scikit-learn`.
  - CNN model built with `tensorflow.keras` (stacked Conv2D, BatchNormalization, MaxPooling, Dense, Dropout).
  - Evaluation with metrics such as accuracy and confusion matrix.

### 2. Dataset

The code expects the **lung and colon histopathological image dataset** (often distributed as `lung_colon_image_set.zip`) containing a folder structure similar to:

- `lung_image_sets/`
  - `lung_aca/`
  - `lung_n/`
  - `lung_scc/`

Steps:

1. Download the dataset (from Kaggle – search for *"Lung and Colon Cancer Histopathological Images"*).
2. Place the ZIP file somewhere on your machine.
3. In the notebook, update the `data_path` variable to point to the ZIP file location on your system.
4. Run the extraction cell so that the `lung_image_sets/` folder is created in the working directory.

> **Note**: The dataset itself is not committed to this repository due to size and licensing.

### 3. Environment Setup

You can use either Anaconda or a plain Python environment (Python 3.9+ recommended).

**Create and activate a virtual environment (example with conda):**

```bash
conda create -n lung-cancer-detection python=3.9
conda activate lung-cancer-detection
```

**Install dependencies:**

```bash
pip install numpy pandas matplotlib pillow opencv-python scikit-learn tensorflow keras
```

If you are using Jupyter from this environment, also install:

```bash
pip install notebook
```

### 4. Running the Notebook

1. Start Jupyter:

   ```bash
   jupyter notebook
   ```

2. Open `Projects/Lung-Cancer-Detection.ipynb`.
3. Make sure `data_path` in the notebook points to your downloaded `lung_colon_image_set.zip`.
4. Run all cells in order:
   - Imports and environment checks.
   - Dataset extraction and loading.
   - Image preprocessing and train/test split.
   - CNN model definition, compilation, and training.
   - Evaluation and visualization of results.
   - Optional: feature extraction with the penultimate layer for dimensionality reduction/visualization.

### 5. Model Architecture (High Level)

- **Convolutional blocks**: Multiple `Conv2D` layers with ReLU activation, followed by `BatchNormalization` and `MaxPooling2D`, progressively downsampling the spatial dimensions.
- **Flattening**: `Flatten` layer to convert feature maps into a vector.
- **Dense layers**:
  - Dense layer (e.g. 128 units, ReLU) with `Dropout` for regularization.
  - Output Dense layer with 3 units and `softmax` activation for multi-class probabilities.

This structure is well-suited for learning discriminative features from small image patches.

### 6. Results and Evaluation

The notebook includes:

- Training/validation loss and accuracy curves.
- Predictions on test images.
- Confusion matrix and classification metrics (using `sklearn.metrics`).

Exact numbers will depend on:

- Random train/test split.
- Number of epochs.
- Hardware and other training hyperparameters.

### 7. Reproducibility Notes

- Set random seeds (NumPy, TensorFlow) if you need deterministic behavior.
- Training a CNN on this dataset can be GPU-intensive; for faster runs, consider:
  - Reducing image resolution.
  - Training for fewer epochs initially.
  - Using a smaller subset of the dataset when experimenting.

### 8. Repository Structure

Key files and directories:

- `Lung-Cancer-Detection.ipynb` – main notebook with the full pipeline.
- `lung_image_sets/` – directory created after extracting the dataset (not included in repo).

You can adapt this project into a Python package or script if you prefer a non-notebook workflow.

### 9. License and Attribution

- Please check the original dataset source (Kaggle) for **dataset license and citation requirements**.
- The code in this repository can be used and modified for educational and research purposes. If you use it in a publication, consider citing the original dataset and this repository.

