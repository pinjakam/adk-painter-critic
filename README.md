# adk-painter-critic

Assignment 3 — AI Engineering @ University of Oulu

A multi-agent drawing system built with **Google ADK 2.14.1**. A **Painter** agent draws on a persistent 200×200 RGB canvas using Pillow tools, and a **Critic** agent visually evaluates the rendered PNG and returns structured feedback. Rounds continue until the Critic stops the loop or 30 rounds complete.

## Drawing subject

Exact subject prompt used by both agents:

> Create a stylized mountain landscape at sunset. Include a warm sunset sky, a visible sun, layered mountain silhouettes, a calm lake reflecting the sunset, and pine trees in the foreground. Use a harmonious color palette, clear composition, and a sense of depth.

## System architecture

```text
main.py
  └─ Runner.run_async(root_agent)     # single invocation
       └─ LoopAgent (max_iterations=30)
            ├─ Painter (LlmAgent + 6 drawing tools)
            │    before_agent: increment round
            │    before_model: attach live PNG + tool-budget wrap-up
            │    before_tool: enforce max 8 tools / turn
            │    after_agent: save round_NNN.png
            └─ Critic (LlmAgent + exit_loop)
                 before_model: attach live PNG
                 output_schema → session state critic_feedback
                 after_agent: escalate when decision=stop
```

Shared pieces:

- `config.py` — `LiteLlm` model for Lehmus (`openai/jwwqblcgkizlhxjjbkcp`)
- `canvas.py` — persistent Pillow canvas + drawing tools
- `agents.py` — Painter, Critic, LoopAgent, multimodal callbacks
- `outputs/run_*/` — round PNGs + `conversation_log.txt`

## Evaluator-Optimizer design pattern

The system uses the **Evaluator-Optimizer** pattern:

1. **Optimizer (Painter)** proposes / updates the artwork.
2. **Evaluator (Critic)** judges the result and either requests changes or stops.

This fits the assignment because each round is naturally “draw → review”, feedback must flow back into the next drawing turn, and termination should be owned by the evaluator. ADK’s `LoopAgent([painter, critic])` implements that cycle without a manual Python turn loop.

## Agent roles

### Painter

- Digital artist on a 200×200 canvas (origin at top-left, coords 0–199).
- Sees the live canvas image every model call.
- Calls drawing tools to create or refine the scene.
- On later rounds, reads Critic feedback from session state and applies it.
- Does **not** decide when the overall process ends.
- Limited to **8 tool calls per turn**, then forced to summarize (prevents endless micro-edits).

### Critic

- Art critic with **no drawing tools**.
- Sees the PNG produced in the current Painter turn.
- Returns structured JSON: strengths, problems, actionable improvements, quality score (1–10), decision (`continue` / `stop`).
- May call ADK’s built-in `exit_loop` tool.
- If `decision="stop"` is returned without `exit_loop`, an `after_agent_callback` escalates the `LoopAgent` so the run still ends.

## Drawing tools

Implemented in `canvas.py` (all mutate the same persistent image):

| Tool | Purpose |
|---|---|
| `draw_rectangle` | Filled/outline rectangles for blocks of color |
| `draw_ellipse` | Circles/ellipses (sun, highlights) |
| `draw_polygon` | Mountains, trees, irregular silhouettes |
| `draw_line` | Horizon lines, ripples, thin details |
| `draw_gradient` | Vertical/horizontal fills for sky and lake |
| `draw_brush_stroke` | Connected multi-point strokes |

Why these six: they cover large atmospheric fills, geometric subject shapes, and fine linear detail while staying simple enough for reliable LLM tool calling. Gradients and polygons especially enable visible multi-pixel progress on a small canvas.

## Multimodal image input

Both agents receive the **actual canvas PNG**, not a path or text description:

1. `get_canvas_png_bytes()` encodes the live Pillow image.
2. A `before_model_callback` builds `google.genai.types.Part(inline_data=Blob(data=..., mime_type="image/png"))`.
3. The part is inserted into the `LlmRequest` via ADK’s `_insert_transient_user_content` (works after tool calls too).
4. ADK `LiteLlm` converts that into LiteLLM/OpenAI vision content (`image_url` data URI).

Diagnostic lines in the log record MIME type, byte size, and fingerprint without dumping raw bytes or API keys.

## Round orchestration with LoopAgent

- `main.py` builds the agent tree and starts **one** `Runner.run_async(...)` call.
- `LoopAgent` runs sub-agents in order: Painter, then Critic.
- Event streaming in `main.py` is only for logging/snapshots — it does **not** drive turns.
- Painter `before_agent` increments `round_number` once per Painter turn.
- Painter `after_agent` saves `round_001.png`, `round_002.png`, …

## Feedback transfer via session state

- Critic uses `output_key="critic_feedback"` and `output_schema=CriticFeedback`.
- Validated feedback is stored in ADK session state.
- Painter’s instruction provider reads `critic_feedback` and injects it into revision-round instructions.
- Round 1 has no feedback yet → composition-first instructions.

## Termination

Stops when either happens first:

1. Critic decides to stop (`exit_loop` and/or `decision="stop"` → escalate), or
2. `LoopAgent.max_iterations` reaches **30**.

CLI: `--max-rounds N` (1–30, default 30).

## Requirements

- Python **3.11+**
- Pinned packages in `requirements.txt`:

```text
google-adk==2.14.1
litellm==1.109.1
Pillow==13.0.0
python-dotenv==1.2.4
```

## University network / VPN

The Lehmus AI API (`https://api.lehmus-ai.oulu.fi/v1`) is available only from the **University of Oulu network or via the university VPN**. Outside that network you typically get `403 RBAC: access denied` or connection errors.

## Configure `LEHMUS_API_KEY`

1. Copy the example env file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
copy .env.example .env
```

2. Edit `.env` and set:

```text
LEHMUS_API_KEY=your_key_here
```

3. Never commit `.env`. The key is loaded via `python-dotenv` in `config.py`.

## Installation and execution

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
# edit .env → set LEHMUS_API_KEY
python main.py
python main.py --max-rounds 5
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# edit .env → set LEHMUS_API_KEY
python main.py
python main.py --max-rounds 5
```

Verify packages:

```bash
python -c "import google.adk; print(google.adk.__version__)"  # 2.14.1
pip show google-adk litellm
```

## Generated outputs

Each run creates `outputs/run_YYYYMMDD_HHMMSS/`:

| File | Meaning |
|---|---|
| `round_001.png` … | Canvas after each Painter turn (exactly 200×200 RGB) |
| `final_canvas.png` | Final canvas snapshot |
| `conversation_log.txt` | Round numbers, tool calls/results, Painter summaries, Critic JSON, scores, stop decisions, multimodal diagnostics |

Graded submission artifacts from the successful Critic-stopped run are kept at:

`final_image`

## Representative images (successful run)

Round 1 — sky + sun only; lake/mountains mostly missing after out-of-bounds tool args:

![Round 1](outputs/run_20261211_164805/round_001.png)

Round 2 — lake, layered mountains, and pines added after Critic feedback:

![Round 2](outputs/run_20261211_164805/round_002.png)

Round 3 — tiered pine detail + lake ripple lines; Critic stopped (score 9):

![Round 3](outputs/run_20261211_164805/round_003.png)

## Observations from the successful run (`run_20261211_164805`)

Based only on that run’s log and images (3 rounds; Critic stopped).

### What went well

- Multimodal pipeline worked: both agents received live `image/png` parts each model call.
- Painter used multiple tools (`draw_gradient`, `draw_ellipse`, `draw_polygon`, `draw_line`).
- Critic feedback was concrete and visual (missing lake/mountains; later tree/ripple detail).
- Painter applied that feedback across rounds (score path **3 → 8 → 9**).
- Critic `decision="stop"` ended the `LoopAgent` after round 3 via the escalate safety net (log shows `escalate=True`; the model did not call `exit_loop` in this run).
- All saved PNGs are valid **200×200 RGB**.
- Note: the run log’s final “Termination reason” line still says `exit_loop` (older wording); the escalate lines above it are the accurate stop path.

### What went wrong

- Round 1 lost most of the composition because several tool calls used coordinate **200** (invalid; max is 199), leaving a white lower half.
- Trees remain geometric/aliased; lake “reflection” is stylized (gradient + lines), not a mirrored mountain silhouette.
- On an earlier 30-round run before the stop fix, the Critic often said `stop` without ending the loop, wasting identical later rounds. That is fixed in the current code.

### How the drawing changed

| Round | Critic score | Visual change |
|---|---|---|
| 1 | 3 / continue | Purple→orange sky + yellow sun; incomplete foreground |
| 2 | 8 / continue | Added lake gradient, mountain layers, multiple pines |
| 3 | 9 / stop | Tiered pine triangles + horizontal lake ripple lines |

### How the Painter responded to feedback

- After round 1 (“add lake/mountains/trees within 0–199”), round 2 filled the lower canvas and mountain band.
- After round 2 (“tiered pines + lake ripples”), round 3 added overlapping tree polygons and thin dark lines on the water.
- Then Critic stopped; no further rounds.

## Known limitations and future improvements

- 200×200 + primitive tools → flat, aliased “vector” look.
- Models may still propose invalid coordinates; stronger arg clamping UX could help.
- Critic may overrate a stylized image; human taste still differs.
- `exit_loop` is not always called by the model; escalate-on-`decision=stop` compensates.
- Long runs without VPN/network stability can hang or fail with connection/`403` errors.
- Possible improvements: richer brushes/textures, stricter coordinate sanitization before draw, earlier stop when score plateaus, and optional timeout around Lehmus calls.

## Project structure

```text
main.py              # Runner, logging, CLI
agents.py            # Painter, Critic, LoopAgent, callbacks
canvas.py            # 200x200 canvas + 6 tools
config.py            # LiteLlm / dotenv
requirements.txt
.env.example
README.md
outputs/
  run_20261211_164805/   # graded successful run (images + log)
```
