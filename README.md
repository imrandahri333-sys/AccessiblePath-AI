# AccessiblePath AI

## 🌐 Live Demo

🚀 Try the application here:

[**Open AccessiblePath AI Web Application**](https://accessiblepath-ai.streamlit.app/)
# AccessiblePath AI — Web Application

A responsive Streamlit web application for four-class path-condition image classification using the project's trained MobileNetV2 model.

## Features

- Upload JPG, JPEG, or PNG images
- Predicts `blocked_path`, `broken_path`, `clear_path`, or `waterlogged_path`
- Displays the top prediction and confidence score
- Shows confidence scores for all four classes
- Preserves the original model preprocessing: RGB, 224×224, MobileNetV2 `preprocess_input`
- Automatically downloads the trained model from the public GitHub repository on first launch if it is not present locally

## Model

The app uses:

`models/AccessiblePath_AI_4Class_v2.keras`

Public model source:

https://github.com/imrandahri333-sys/AccessiblePath-AI/blob/main/models/AccessiblePath_AI_4Class_v2.keras

The model file is not duplicated in this application ZIP. On first launch, `app.py` downloads it automatically from the public repository. Internet access is therefore required for the first launch.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

The app will open at the local URL shown in the terminal, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Extract this ZIP.
2. Create a new GitHub repository for the web application.
3. Upload `app.py`, `requirements.txt`, `README.md`, and the other included configuration files.
4. Open https://share.streamlit.io/
5. Connect GitHub and select the new repository.
6. Set the main file path to `app.py`.
7. Deploy.

The deployment environment must be able to access the public model URL on GitHub to download the model the first time.

## Project classes

| Model label | Display label |
|---|---|
| `blocked_path` | Blocked Path |
| `broken_path` | Broken Path |
| `clear_path` | Clear Path |
| `waterlogged_path` | Waterlogged Path |

## Important note

This is an academic AI screening tool. Model confidence is not a calibrated probability or a guarantee of correctness. Predictions should not be treated as certified accessibility or safety assessments. Validate the model with diverse real-world images before operational use.
