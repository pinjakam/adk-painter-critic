"""Painter and Critic agents using ADK's Evaluator-Optimizer pattern.

The Painter improves a shared 200x200 canvas with drawing tools. The Critic
visually evaluates the rendered image and either requests further revisions or
stops the loop via exit_loop. Both agents receive the live canvas as multimodal
PNG input via an ADK before_model_callback.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.agents import LoopAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import exit_loop
from google.genai import types
from pydantic import BaseModel
from pydantic import Field

from canvas import draw_brush_stroke
from canvas import draw_ellipse
from canvas import draw_gradient
from canvas import draw_line
from canvas import draw_polygon
from canvas import draw_rectangle
from canvas import get_canvas_png_bytes
from canvas import initialize_canvas
from canvas import save_canvas
from config import create_model

logger = logging.getLogger(__name__)

# Optional sink used by main.py to mirror safe multimodal diagnostics into the
# conversation log. Never receives raw image bytes or API keys.
_diagnostics_sink: Callable[[str], None] | None = None


def set_diagnostics_sink(sink: Callable[[str], None] | None) -> None:
    """Register or clear the diagnostics sink used during a run."""
    global _diagnostics_sink
    _diagnostics_sink = sink


def _emit_diagnostics(message: str) -> None:
    """Send a safe diagnostic line to the sink and logger."""
    if _diagnostics_sink is not None:
        _diagnostics_sink(message)
    logger.info(message)


def _count_inline_images(llm_request: LlmRequest) -> int:
    """Count image/png (and other image/*) inline_data parts in a request."""
    count = 0
    for content in llm_request.contents or []:
        for part in content.parts or []:
            blob = part.inline_data
            if blob is None or not blob.mime_type:
                continue
            if str(blob.mime_type).lower().startswith("image/"):
                count += 1
    return count


def _safe_image_fingerprint(png_bytes: bytes) -> str:
    """Return a short hash for comparing canvas revisions without logging bytes."""
    return hashlib.sha256(png_bytes).hexdigest()[:12]

DRAWING_SUBJECT = (
    "Create a stylized mountain landscape at sunset. Include a warm sunset sky, "
    "a visible sun, layered mountain silhouettes, a calm lake reflecting the "
    "sunset, and pine trees in the foreground. Use a harmonious color palette, "
    "clear composition, and a sense of depth."
)

CRITIC_FEEDBACK_KEY = "critic_feedback"
ROUND_NUMBER_KEY = "round_number"
OUTPUT_DIR_KEY = "output_dir"
LAST_SNAPSHOT_KEY = "last_snapshot_path"
MAX_DRAWING_ITERATIONS = 30

PAINTER_TOOLS = [
    draw_rectangle,
    draw_ellipse,
    draw_polygon,
    draw_line,
    draw_gradient,
    draw_brush_stroke,
]


class CriticFeedback(BaseModel):
    """Structured visual critique stored in ADK session state for the Painter."""

    strengths: list[str] = Field(
        description="What already works well in the current artwork."
    )
    problems: list[str] = Field(
        description="The most important visual problems that still need fixing."
    )
    actionable_improvements: list[str] = Field(
        description=(
            "Specific next drawing actions for the Painter, including approximate "
            "coordinates, shapes, and colors when useful."
        )
    )
    quality_score: int = Field(
        ge=1,
        le=10,
        description="Overall visual quality score from 1 (poor) to 10 (excellent).",
    )
    decision: Literal["continue", "stop"] = Field(
        description=(
            "Use 'continue' if meaningful improvements remain. Use 'stop' when the "
            "artwork is sufficiently complete."
        )
    )


def _format_critic_feedback(feedback: object) -> str:
    """Render Critic feedback from session state as readable text."""
    if feedback is None:
        return ""
    if isinstance(feedback, str):
        return feedback
    if isinstance(feedback, BaseModel):
        feedback = feedback.model_dump()
    if isinstance(feedback, dict):
        return json.dumps(feedback, indent=2, ensure_ascii=True)
    return str(feedback)


def _build_canvas_image_part() -> types.Part:
    """Create a genai Part that carries the current canvas PNG bytes."""
    return types.Part(
        inline_data=types.Blob(
            data=get_canvas_png_bytes(),
            mime_type="image/png",
        )
    )


def attach_canvas_image_before_model(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Attach the latest canvas PNG to the model request before every LLM call.

    This callback runs for the initial turn and again after tool execution, so
    the Painter always sees the updated pixels. LiteLLM converts the inline
    image/png Blob into multimodal image_url content.
    """
    initialize_canvas()
    png_bytes = get_canvas_png_bytes()
    mime_type = "image/png"
    byte_size = len(png_bytes)
    fingerprint = _safe_image_fingerprint(png_bytes)
    images_before = _count_inline_images(llm_request)

    image_part = types.Part(
        inline_data=types.Blob(data=png_bytes, mime_type=mime_type)
    )
    image_content = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=(
                    "Current 200x200 RGB canvas image (image/png). "
                    "Base your next actions on these actual pixels."
                )
            ),
            image_part,
        ],
    )
    # Insert at the current-turn boundary so the image arrives after any
    # function responses when the model continues a tool-calling turn.
    llm_request._insert_transient_user_content([image_content])

    images_after = _count_inline_images(llm_request)
    attached_now = images_after - images_before
    agent_name = callback_context.agent_name
    round_number = callback_context.state.get(ROUND_NUMBER_KEY, "?")
    callback_context.state["last_attached_image_fingerprint"] = fingerprint
    callback_context.state["last_attached_image_bytes"] = byte_size
    callback_context.state["last_attached_image_mime"] = mime_type
    _emit_diagnostics(
        "[multimodal] "
        f"agent={agent_name} round={round_number} "
        f"mime={mime_type} bytes={byte_size} "
        f"fingerprint={fingerprint} "
        f"images_before={images_before} attached_now={attached_now} "
        f"images_after={images_after}"
    )
    return None


def increment_round_before_painter(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Increment the drawing round once per Painter turn (not per model/tool call)."""
    current = callback_context.state.get(ROUND_NUMBER_KEY, 0)
    try:
        current_int = int(current)
    except (TypeError, ValueError):
        current_int = 0
    callback_context.state[ROUND_NUMBER_KEY] = current_int + 1
    return None


def save_round_snapshot_after_painter(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Save round_NNN.png after the Painter finishes and before the Critic runs."""
    round_number = callback_context.state.get(ROUND_NUMBER_KEY, 0)
    try:
        round_int = int(round_number)
    except (TypeError, ValueError):
        round_int = 0

    output_dir = callback_context.state.get(OUTPUT_DIR_KEY)
    if not output_dir or round_int < 1:
        return None

    snapshot_path = Path(str(output_dir)) / f"round_{round_int:03d}.png"
    result = save_canvas(str(snapshot_path))
    callback_context.state[LAST_SNAPSHOT_KEY] = snapshot_path.as_posix()
    callback_context.state["last_snapshot_result"] = result
    return None


def painter_instruction(ctx: ReadonlyContext) -> str:
    """Build dynamic Painter instructions from session state."""
    feedback = ctx.state.get(CRITIC_FEEDBACK_KEY)
    round_number = ctx.state.get(ROUND_NUMBER_KEY, 1)
    shared = f"""
You are a digital artist working on a persistent 200x200 pixel RGB canvas.

Current round: {round_number}

Coordinate system:
- Origin (0, 0) is the top-left corner.
- X increases to the right.
- Y increases downward.
- Valid coordinates are integers from 0 to 199 inclusive.

Drawing subject:
{DRAWING_SUBJECT}

Available tools: draw_rectangle, draw_ellipse, draw_polygon, draw_line,
draw_gradient, and draw_brush_stroke.

Rules:
- Inspect the provided canvas image before drawing.
- Make meaningful progress with multiple tool calls in this turn when useful.
- Preserve successful elements already on the canvas.
- Avoid unnecessarily redrawing or wiping the entire canvas.
- Prefer targeted additions and refinements over starting over.
- You do NOT decide when the overall drawing process ends. Keep improving when
  asked; never attempt to terminate the multi-agent loop yourself.
- End your turn with a concise summary of the changes you made.
""".strip()

    if not feedback:
        return (
            shared
            + """

This is the first painting round.
Establish the main composition and major visual elements first: sky/background,
sun, layered mountains, lake, and foreground pine trees. Block in large shapes
and a harmonious sunset palette before fine details.
"""
        )

    formatted = _format_critic_feedback(feedback)
    return (
        shared
        + f"""

This is a revision round.
The Critic's latest feedback is:
{formatted}

Revision rules (critical):
- The canvas already contains a composition. Improve it surgically.
- Do NOT redraw the whole sky, lake, sun, or mountain range unless the Critic
  explicitly says that region must be replaced.
- Do NOT cover successful layered mountains with one large filled polygon.
- Prefer small local edits: add thin distant peaks behind existing mountains,
  add detail to trees, add a small reflection highlight, or tweak a limited area.
- If you must change a region, redraw only that region and keep neighboring
  successful pixels intact.
- Treat Critic strengths as things to protect, not things to redo.

Apply the highest-priority improvements only, then summarize what you changed.
"""
    )


def critic_instruction(ctx: ReadonlyContext) -> str:
    """Build Critic instructions for visual evaluation."""
    round_number = ctx.state.get(ROUND_NUMBER_KEY, 1)
    return f"""
You are an art critic evaluating a digital painting on a 200x200 pixel canvas.

Current round: {round_number}

Drawing subject:
{DRAWING_SUBJECT}

Evaluate the provided canvas IMAGE visually. Do not rely on the Painter's textual
summary as evidence of what is actually present. The image you receive is the
canvas produced during the current Painter turn.

Score and critique these aspects:
- Subject accuracy (sunset sky, sun, layered mountains, reflective lake, pines)
- Composition and clarity
- Color harmony
- Sense of depth
- Details and overall visual quality

Return structured feedback with:
- strengths
- problems
- actionable_improvements
- quality_score (1-10)
- decision ("continue" or "stop")

Feedback guidelines:
- Be specific. Mention approximate coordinates, shapes, and colors when useful.
- Prioritize the few most important improvements. Do not overwhelm the Painter.
- Choose decision="continue" when meaningful visual improvements remain.
- Choose decision="stop" only when the artwork is sufficiently complete and further
  changes are unlikely to improve it meaningfully.
- When you decide to stop, you MUST call the exit_loop tool. That tool is the only
  way to terminate the drawing loop before the maximum round limit.
- You have no drawing tools and must never attempt to draw.
""".strip()


def create_painter_agent() -> LlmAgent:
    """Create the Painter LlmAgent with drawing tools and live canvas input."""
    return LlmAgent(
        name="painter",
        model=create_model(),
        description="Digital painter that draws on the shared 200x200 canvas.",
        instruction=painter_instruction,
        tools=PAINTER_TOOLS,
        before_agent_callback=increment_round_before_painter,
        before_model_callback=attach_canvas_image_before_model,
        after_agent_callback=save_round_snapshot_after_painter,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


def create_critic_agent() -> LlmAgent:
    """Create the Critic LlmAgent with structured feedback and exit_loop control."""
    return LlmAgent(
        name="critic",
        model=create_model(),
        description="Art critic that visually evaluates the shared canvas.",
        instruction=critic_instruction,
        tools=[exit_loop],
        output_key=CRITIC_FEEDBACK_KEY,
        output_schema=CriticFeedback,
        before_model_callback=attach_canvas_image_before_model,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


def create_drawing_loop_agent(
    painter: LlmAgent,
    critic: LlmAgent,
    max_iterations: int = MAX_DRAWING_ITERATIONS,
) -> LoopAgent:
    """Create the Evaluator-Optimizer loop: Painter then Critic."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if max_iterations > MAX_DRAWING_ITERATIONS:
        raise ValueError(
            f"max_iterations must not exceed {MAX_DRAWING_ITERATIONS}."
        )

    return LoopAgent(
        name="drawing_evaluator_optimizer",
        description=(
            "Evaluator-Optimizer loop where the Painter draws and the Critic "
            "reviews until exit_loop is called or the iteration limit is reached."
        ),
        sub_agents=[painter, critic],
        max_iterations=max_iterations,
    )


def build_root_agent(max_iterations: int = MAX_DRAWING_ITERATIONS) -> LoopAgent:
    """Build a fresh Painter/Critic LoopAgent tree for one application run."""
    painter = create_painter_agent()
    critic = create_critic_agent()
    return create_drawing_loop_agent(
        painter, critic, max_iterations=max_iterations
    )


# Default module-level agent tree for ADK tooling (max 30 rounds).
root_agent = build_root_agent()
painter_agent = root_agent.sub_agents[0]
critic_agent = root_agent.sub_agents[1]
