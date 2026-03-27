# ai-image-classifier

A beginner Python project: a Streamlit web app that classifies images using a pre-trained MobileNetV2 model trained on ImageNet — no API key required.

## Features

- Upload an image (JPG or PNG)
- Classifies it using MobileNetV2 (pre-trained on ImageNet, 1000 categories)
- Displays the top 3 predictions with confidence scores
- Clean, simple web UI via Streamlit

## Requirements

- Python 3.9+
- [uv](https://github.com/astral-sh/uv) package manager
- No API key needed — uses a locally-downloaded pre-trained model

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/lukethebuilder/ai-image-classifier.git
   cd ai-image-classifier
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

## Usage

```bash
streamlit run main.py
```

Your browser will open automatically. Upload a JPG or PNG image and click **Classify Image** to see the top 3 predictions.

## Credits

- Tutorial: [3 Python AI Projects for Beginners - Full Tutorial](https://www.youtube.com/watch?v=XZdY15sHUa8) — this is project 3 from the video
- Assisted by [Claude Code](https://claude.ai/code)
