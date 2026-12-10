# adk-painter-critic

Assignment 3 for AI Engineering course @unioulu

A multi-agent drawing system built with Google ADK 2.14.1. A **Painter** draws on
a persistent 200x200 canvas with tools, and a **Critic** visually evaluates the
PNG and returns structured feedback. Rounds continue until the Critic calls
`exit_loop` or 30 rounds complete.

## Drawing subject

> Create a stylized mountain landscape at sunset. Include a warm sunset sky, a
> visible sun, layered mountain silhouettes, a calm lake reflecting the sunset,
> and pine trees in the foreground. Use a harmonious color palette, clear
> composition, and a sense of depth.

## Design decisions

- **Pattern:** Evaluator-Optimizer via ADK `LoopAgent` with ordered sub-agents
  `[painter, critic]`. ADK owns the turn loop; `main.py` starts the root agent
  once through `Runner.run_async` and only consumes the event stream for logging
  and snapshots.
- **Why LoopAgent:** One round is naturally Painter then Critic, with Critic-owned
  termination through the built-in `exit_loop` tool and `max_iterations=30`.
- **Model:** Both agents use Lehmus Gemma 4 31B through ADK `LiteLlm`
  (`openai/jwwqblcgkizlhxjjbkcp`, OpenAI-compatible base URL).
- **Multimodal canvas:** A `before_model_callback` attaches the live canvas as
  `google.genai.types.Part(inline_data=Blob(..., mime_type="image/png"))` before
  every model call, including after drawing tools.
- **Tools:** Six Pillow-backed tools (`draw_rectangle`, `draw_ellipse`,
  `draw_polygon`, `draw_line`, `draw_gradient`, `draw_brush_stroke`) so the Painter
  can make visible multi-pixel progress each turn.
- **State:** Critic feedback is stored in session state (`critic_feedback`) via
  `output_key` / `output_schema` and injected into the Painter's next-round
  instructions.

## Requirements

- Python 3.11+
- University network or VPN for Lehmus AI
- `LEHMUS_API_KEY` in a local `.env` (never commit the real key)

Pinned packages in `requirements.txt`:

- `google-adk==2.14.1`
- `litellm==1.109.1`
- `Pillow==13.0.0`
- `python-dotenv==1.2.4`

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `LEHMUS_API_KEY`.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
python main.py --max-rounds 3
```

Each run writes a timestamped folder under `outputs/`:

- `round_001.png`, `round_002.png`, ...
- `final_canvas.png`
- `conversation_log.txt`

## Project structure

```text
main.py          # Runner orchestration, logging, CLI
agents.py        # Painter, Critic, LoopAgent, multimodal callbacks
canvas.py        # Persistent 200x200 canvas + drawing tools
config.py        # LiteLlm / env configuration
requirements.txt
.env.example
outputs/
```

## Observations on painter output

From a successful 1-round smoke test (`outputs/run_20261210_230823`):

- The Painter established the full subject block-in: sunset sky gradient, sun,
  layered mountain silhouettes, lake band, and foreground pine shapes.
- The Critic visually scored the result at 6/10 and asked for stronger lake
  reflection colors, a sun highlight in the water, more organic pine silhouettes,
  and softer atmospheric mountain depth.
- That feedback is stored in session state for the next Painter turn. A later
  multi-round run (VPN/university network required) is needed to show visible
  iterative improvement across `round_001.png` / `round_002.png`.
