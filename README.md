# adk-painter-critic

Assignment 3 for AI Engineering course @unioulu

Multi-agent drawing system built with Google's Agent Development Kit (ADK).
This repository currently contains the project environment and shared model
configuration only. Drawing agents are not implemented yet.

## Requirements

- Python 3.11 or newer
- A Lehmus API key in `LEHMUS_API_KEY`

Pinned packages:

- `google-adk==2.14.1`
- `litellm==1.109.1`
- `Pillow==13.0.0`
- `python-dotenv==1.2.4`

## Project structure

```text
main.py          # Entry point (stub)
agents.py        # Painter / critic agents (stub)
canvas.py        # Pillow canvas helpers (stub)
config.py        # Shared LiteLlm model configuration
requirements.txt # Pinned dependencies
.env.example     # Environment variable template
outputs/         # Generated images and artifacts
```

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `LEHMUS_API_KEY` to your key. Do not commit `.env`.

## Model configuration

Both agents will use an OpenAI-compatible model through ADK's `LiteLlm`
integration (`google.adk.models.lite_llm.LiteLlm`):

- Model: `openai/jwwqblcgkizlhxjjbkcp`
- API base: `https://api.lehmus-ai.oulu.fi/v1`
- API key: loaded from `LEHMUS_API_KEY`

Create the shared model with:

```python
from config import create_model

model = create_model()
```

## Verify the environment

```powershell
python --version
pip show google-adk litellm Pillow python-dotenv
python -c "import google.adk; from google.adk.models.lite_llm import LiteLlm; print(google.adk.__version__); print(LiteLlm)"
python main.py
```

## Notes

- API keys must stay in environment variables / `.env`.
- Generated files should go under `outputs/`.
