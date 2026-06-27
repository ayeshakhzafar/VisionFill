import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import os

# =========================================================================
# ⚠️ CRITICAL CHANGE: Paths are now LOCAL and RELATIVE ⚠️
# The paths assume the folders are next to app.py (e.g., ./models)
# =========================================================================
# Note: You can remove the unused DRIVE_PATH entirely, but keeping it as a comment is good for context.
# DRIVE_PATH = "/content/drive/MyDrive/genAi2" 
MODEL_PATH = "models/pixelrnn_unet_v3.h5"  # <-- Looks for: ./models/pixelrnn_unet.h5
ORIGINAL_IMAGES_DIR = "data/original"   # <-- Looks for: ./data/original
# =========================================================================

# --- 1. Utility Functions (Required to load the custom Keras model) ---

def create_mask(image_array):
    mask = (np.mean(image_array, axis=2, keepdims=True) < 0.01).astype(np.float32)
    return mask

def ssim_l1_loss(alpha=0.85, filter_size=7):
    def _loss(y_true, y_pred):
        ssim = tf.image.ssim(y_true, y_pred, max_val=1.0, filter_size=filter_size)
        ssim_loss = 1.0 - ssim
        l1 = tf.reduce_mean(tf.abs(y_true - y_pred), axis=[1, 2, 3])
        return tf.reduce_mean(alpha * ssim_loss + (1.0 - alpha) * l1)
    return _loss
def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)
def ssim_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0, filter_size=7))


# --- 2. Model Loading ---
@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}. Check your local file structure.")
        st.stop()
    
    custom_objects = {
        'ssim_l1_loss': ssim_l1_loss(alpha=0.90, filter_size=7),
        'psnr_metric': psnr_metric,
        'ssim_metric': ssim_metric
    }
    
    try:
        # Load the model from the local path
        model = keras.models.load_model(
            MODEL_PATH, 
            custom_objects=custom_objects, 
            compile=False
        )
        st.sidebar.success("Model loaded successfully!")
        return model
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        st.stop()


# --- 3. Main Prediction Function ---
def predict_image(model, occluded_image_pil):
    IMG_SIZE = model.input_shape[1:3]
    occluded_resized = occluded_image_pil.convert("RGB").resize(IMG_SIZE)
    occluded_array = np.asarray(occluded_resized, dtype=np.float32) / 255.0
    mask = create_mask(occluded_array)
    input_tensor = np.concatenate([occluded_array, mask], axis=2)
    input_batch = np.expand_dims(input_tensor, axis=0)
    
    prediction_batch = model.predict(input_batch, verbose=0)
    reconstructed_array = prediction_batch[0]
    reconstructed_pil = Image.fromarray((reconstructed_array * 255).astype(np.uint8))
    
    return reconstructed_pil, occluded_array


# --- 4. Streamlit UI Layout ---
def app():
    st.set_page_config(layout="wide")
    st.title("🖼️ Generative AI Image Completion (PixelRNN-Unet)")
    st.markdown("Upload an occluded bedroom image, and the trained model will reconstruct the missing part.")
    
    model = load_trained_model()

    # The file uploader widget
    uploaded_file = st.file_uploader("Choose an Occluded Image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        occluded_image_pil = Image.open(uploaded_file)
        uploaded_filename = uploaded_file.name
        
        st.sidebar.subheader("Image File Details")
        st.sidebar.write(f"Uploaded: **{uploaded_filename}**")

        with st.spinner('Model is reconstructing the image...'):
            reconstructed_image_pil, occluded_array = predict_image(model, occluded_image_pil)
        
        # Logic to find original image for comparison
        original_image_path = None
        base_filename = uploaded_filename.replace("occluded_", "")
        candidate_jpg = os.path.join(ORIGINAL_IMAGES_DIR, base_filename)
        candidate_png = os.path.join(ORIGINAL_IMAGES_DIR, base_filename.replace(".jpg", ".png"))
        
        if os.path.exists(candidate_jpg):
            original_image_path = candidate_jpg
        elif os.path.exists(candidate_png):
            original_image_path = candidate_png

        # Display results
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("1. Occluded Input (RGB)")
            occluded_display = Image.fromarray((occluded_array[..., :3] * 255).astype(np.uint8))
            st.image(occluded_display, caption='Input to Model (64x64)', use_column_width=True)

        with col2:
            st.subheader("2. Reconstructed Output")
            st.image(reconstructed_image_pil, caption='Model Prediction (64x64)', use_column_width=True)

        with col3:
            st.subheader("3. Original (Ground Truth)")
            if original_image_path:
                original_image_pil = Image.open(original_image_path).resize(occluded_display.size)
                st.image(original_image_pil, caption='Original (64x64)', use_column_width=True)
            else:
                st.warning(f"Original image not found for comparison: {base_filename}")

if __name__ == '__main__':
    app()