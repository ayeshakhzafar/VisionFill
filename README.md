# 🖼️ VisionFill: PixelRNN Image Completion & Reconstruction System

An advanced deep learning computer vision pipeline engineered to reconstruct and complete occluded regions within image datasets using a spatial autoregressive framework. The system processes occluded indoor bedroom images and optimizes pixel dependencies to reconstruct missing features relative to ground truth labels, backed by an interactive **Streamlit web dashboard interface**.

---

## 🛠️ Project Architecture & Requirements

- **Model Objective:** Auto-regressive PixelRNN model for generative image completion.
- **Dataset Knowledge Base:** [Kaggle: Bedroom Occluded Images (mug2971)](https://kaggle.com)
- **Deep Learning Framework:** TensorFlow & Keras Functional API structures.
- **Optimization Strategy:** Combined Structural Similarity Index (SSIM) + L1 Absolute Pixel Deviation Loss pipelines.
- **Graphical Application Layer:** Streamlit Web Application Interface (`app_pixelrnn.py`).

---

## ✨ System Features Implemented

### 1. Model Development & Spatial Auto-Regressors
- Implemented deep image tensor masks to dynamically separate occluded image pixels from valid baseline features.
- Leveraged recurrent context-tracking layers to generate missing image regions sequentially based on local visual history data.

### 2. Experimental Techniques & Optimization
- Developed and evaluated four distinct iterations of the network topology (`v1` through `v4`) to enhance structural similarity.
- Configured a weighted composite loss optimization function (`ssim_l1_loss`) to eradicate pixel blurring artifacts and maximize structural recovery.

### 3. Usability Evaluation Interface (Streamlit UI)
- Built a secure, single-page application dashboard enabling users to instantly upload occluded test images.
- Displays a wide, multi-column workspace rendering:
  - **The Occluded Input Tensor (RGB)**
  - **The Reconstructed Model Prediction Output**
  - **The Original Ground Truth Reference (If matches local datasets)**

---

## 📊 Iterative Model Evolution & Evaluation Results

Performance is continuously evaluated based on visual comparison of generated outputs across successive optimization cycles:

### 📈 Model Optimization History (Training Curves)
<p align="center">
  <img src="genAi2/training_history.png" width="24%" alt="v1 Training History" />
  <img src="genAi2/training_history_v2.png" width="24%" alt="v2 Training History" />
  <img src="genAi2/training_history_v3.png" width="24%" alt="v3 Training History" />
  <img src="genAi2/training_history_v4.png" width="24%" alt="v4 Training History" />
</p>

### 🖼️ Structural Reconstruction Visual Outputs (Predictions)
<p align="center">
  <img src="genAi2/predictions.png" width="24%" alt="v1 Inference" />
  <img src="genAi2/predictions_v2.png" width="24%" alt="v2 Inference" />
  <img src="genAi2/predictions_v3.png" width="24%" alt="v3 Inference" />
  <img src="genAi2/predictions_v4.png" width="24%" alt="v4 Inference" />
</p>

---

## 🚀 Local Deployment Setup

1. **Clone the Project Workspace:**
   ```bash
   git clone https://github.com
   cd VisionFill
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute the Application Server:**
   ```bash
   streamlit run app_pixelrnn.py
   ```
