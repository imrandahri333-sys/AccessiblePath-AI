
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/AccessiblePath_AI_4Class_v2.keras"

CLASS_NAMES = [
    "blocked_path",
    "broken_path",
    "clear_path",
    "waterlogged_path"
]

model = tf.keras.models.load_model(MODEL_PATH)

def predict_path(image):
    if image is None:
        return {}

    image = image.convert("RGB").resize((224, 224))
    array = np.array(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    predictions = model.predict(array, verbose=0)[0]

    return {
        CLASS_NAMES[i]: float(predictions[i])
        for i in range(4)
    }

demo = gr.Interface(
    fn=predict_path,
    inputs=gr.Image(type="pil", label="Upload Path Image"),
    outputs=gr.Label(num_top_classes=4, label="Detection Results"),
    title="AccessiblePath AI",
    description="AI-powered four-class path condition detection."
)

demo.launch()
