"""Run the Painter-Critic Evaluator-Optimizer drawing loop with Google ADK."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from google.adk.agents.run_config import RunConfig
from google.adk.events.event import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from PIL import Image

from agents import CRITIC_FEEDBACK_KEY
from agents import DRAWING_SUBJECT
from agents import LAST_SNAPSHOT_KEY
from agents import MAX_DRAWING_ITERATIONS
from agents import OUTPUT_DIR_KEY
from agents import PAINTER_MAX_TOOLS_PER_TURN
from agents import ROUND_NUMBER_KEY
from agents import build_root_agent
from agents import set_diagnostics_sink
from canvas import reset_canvas
from canvas import save_canvas
from config import API_KEY_ENV

APP_NAME = "adk_painter_critic"
USER_ID = "local_user"
OUTPUTS_ROOT = Path(__file__).resolve().parent / "outputs"


class ConversationLogger:
    """Write a readable conversation log to disk and mirror progress to stdout."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("w", encoding="utf-8")

    def close(self) -> None:
        self._handle.close()

    def section(self, title: str) -> None:
        line = f"\n{'=' * 72}\n{title}\n{'=' * 72}"
        self._write(line)

    def info(self, message: str, *, also_print: bool = True) -> None:
        safe = self._redact_secrets(message)
        self._write(safe)
        if also_print:
            print(safe, flush=True)

    def _write(self, message: str) -> None:
        self._handle.write(message.rstrip() + "\n")
        self._handle.flush()

    @staticmethod
    def _redact_secrets(message: str) -> str:
        """Best-effort redaction so API keys never land in logs."""
        import os
        import re

        redacted = message
        env_key = os.getenv(API_KEY_ENV)
        if env_key:
            redacted = redacted.replace(env_key, "[REDACTED_API_KEY]")
        # Catch accidental cm_api_... style tokens without depending on env.
        redacted = re.sub(r"cm_api_[A-Za-z0-9]+", "[REDACTED_API_KEY]", redacted)
        return redacted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the drawing run."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the ADK Painter-Critic multi-agent drawing system. "
            f"Default maximum rounds is {MAX_DRAWING_ITERATIONS}."
        )
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=MAX_DRAWING_ITERATIONS,
        help=(
            "Maximum Painter-Critic rounds for this run "
            f"(1-{MAX_DRAWING_ITERATIONS}; default {MAX_DRAWING_ITERATIONS})."
        ),
    )
    args = parser.parse_args(argv)
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1.")
    if args.max_rounds > MAX_DRAWING_ITERATIONS:
        parser.error(
            f"--max-rounds must not exceed {MAX_DRAWING_ITERATIONS}."
        )
    return args


def create_run_directory() -> Path:
    """Create a unique timestamped directory for one application run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_ROOT / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def extract_text(event: Event) -> str:
    """Extract plain text from an ADK event, if any."""
    if not event.content or not event.content.parts:
        return ""
    chunks: list[str] = []
    for part in event.content.parts:
        if part.text:
            chunks.append(part.text)
    return "\n".join(chunks).strip()


def format_json(value: Any) -> str:
    """Pretty-print JSON-serializable values for the log."""
    try:
        return json.dumps(value, indent=2, ensure_ascii=True, default=str)
    except TypeError:
        return str(value)


def verify_snapshot(path: Path) -> str:
    """Return a short verification message for a saved round PNG."""
    if not path.exists():
        return f"MISSING snapshot: {path.name}"
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
    if width != 200 or height != 200:
        return f"INVALID size for {path.name}: {width}x{height} (expected 200x200)"
    return f"Saved {path.name} ({width}x{height}, mode={mode})"


def log_event(
    event: Event,
    logger: ConversationLogger,
    *,
    current_round: int | None,
) -> bool:
    """Log one ADK event. Returns True if the Critic stopped the loop."""
    exited = False
    round_label = f"round {current_round}" if current_round else "round ?"
    author = event.author or "unknown"

    if event.error_message or event.error_code:
        logger.info(
            f"[{round_label}] ERROR from {author}: "
            f"code={event.error_code!r} message={event.error_message!r}"
        )

    for call in event.get_function_calls():
        args = call.args if isinstance(call.args, dict) else {}
        logger.info(
            f"[{round_label}] {author} tool call: {call.name}\n"
            f"args:\n{format_json(args)}"
        )
        if author == "critic" and call.name == "exit_loop":
            exited = True
            logger.info(
                f"[{round_label}] Critic requested loop termination via exit_loop."
            )

    for response in event.get_function_responses():
        payload = response.response
        logger.info(
            f"[{round_label}] {author} tool result: {response.name}\n"
            f"result:\n{format_json(payload)}"
        )
        if author == "critic" and response.name == "exit_loop":
            exited = True

    if event.actions and event.actions.escalate:
        exited = True
        logger.info(
            f"[{round_label}] Escalate flag set by {author} "
            "(loop will terminate)."
        )

    text = extract_text(event)
    if text and event.is_final_response():
        if author == "painter":
            logger.section(f"Painter summary ({round_label})")
            logger.info(text)
        elif author == "critic":
            logger.section(f"Critic feedback ({round_label})")
            logger.info(text)
            try:
                feedback = json.loads(text)
            except json.JSONDecodeError:
                feedback = None
            if isinstance(feedback, dict):
                score = feedback.get("quality_score")
                decision = feedback.get("decision")
                logger.info(
                    f"[{round_label}] Critic quality_score={score}, "
                    f"decision={decision}"
                )
        else:
            logger.info(f"[{round_label}] {author}:\n{text}")

    return exited


async def run_drawing_session(max_rounds: int) -> Path:
    """Execute one ADK LoopAgent run and return the output directory."""
    run_dir = create_run_directory()
    log_path = run_dir / "conversation_log.txt"
    logger = ConversationLogger(log_path)

    termination_reason = (
        f"Completed {max_rounds} rounds without Critic exit_loop."
    )
    critic_exited = False
    observed_round = 0

    try:
        logger.section("ADK Painter-Critic run")
        logger.info(f"Output directory: {run_dir}")
        logger.info(f"Max rounds: {max_rounds}")
        logger.info(f"Drawing subject:\n{DRAWING_SUBJECT}")

        reset_canvas()
        logger.info("Canvas reset to blank 200x200 RGB.")
        set_diagnostics_sink(logger.info)

        root_agent = build_root_agent(max_iterations=max_rounds)
        session_service = InMemorySessionService()
        session = await session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            state={
                OUTPUT_DIR_KEY: run_dir.as_posix(),
                ROUND_NUMBER_KEY: 0,
            },
        )

        runner = Runner(
            app_name=APP_NAME,
            agent=root_agent,
            session_service=session_service,
        )

        user_message = types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Start the Evaluator-Optimizer drawing process for this "
                        f"subject:\n{DRAWING_SUBJECT}\n\n"
                        "Painter draws first; Critic reviews after each Painter "
                        "turn. Continue until the Critic stops (exit_loop / "
                        f"decision=stop) or the maximum of {max_rounds} rounds "
                        "is reached."
                    )
                )
            ],
        )

        logger.section("Starting root LoopAgent (single Runner invocation)")
        logger.info(
            "Orchestration is owned by ADK LoopAgent. "
            "This process only consumes the event stream for logging."
        )

        logged_snapshots: set[int] = set()

        # Safety bound for the whole run: a few LLM calls per round
        # (Painter tool loop + wrap-up + Critic), not unbounded.
        max_llm_calls = max(12, max_rounds * (PAINTER_MAX_TOOLS_PER_TURN // 2 + 3))
        run_config = RunConfig(max_llm_calls=max_llm_calls)
        logger.info(
            f"RunConfig max_llm_calls={max_llm_calls} "
            f"(painter tools/turn <= {PAINTER_MAX_TOOLS_PER_TURN})"
        )

        # Single ADK runner invocation: LoopAgent owns Painter->Critic rounds.
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=user_message,
            run_config=run_config,
        ):
            live_session = await session_service.get_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=session.id,
            )
            snapshot_path_from_state = None
            if live_session is not None:
                state_round = live_session.state.get(ROUND_NUMBER_KEY)
                try:
                    if state_round is not None:
                        observed_round = int(state_round)
                except (TypeError, ValueError):
                    pass
                snapshot_path_from_state = live_session.state.get(LAST_SNAPSHOT_KEY)

            if log_event(event, logger, current_round=observed_round or None):
                critic_exited = True
                termination_reason = (
                    f"Critic stopped the loop after round {observed_round} "
                    "(exit_loop and/or escalate on decision=stop)."
                )

            painter_finished = bool(
                event.author == "painter"
                and event.actions
                and event.actions.end_of_agent
            )
            if (
                observed_round > 0
                and observed_round not in logged_snapshots
                and (painter_finished or snapshot_path_from_state)
            ):
                snapshot = run_dir / f"round_{observed_round:03d}.png"
                if snapshot.exists() or painter_finished:
                    logger.info(
                        f"[round {observed_round}] {verify_snapshot(snapshot)}"
                    )
                    logged_snapshots.add(observed_round)

        final_session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session.id,
        )
        final_round = observed_round
        final_feedback = None
        if final_session is not None:
            try:
                final_round = int(
                    final_session.state.get(ROUND_NUMBER_KEY, final_round)
                )
            except (TypeError, ValueError):
                pass
            final_feedback = final_session.state.get(CRITIC_FEEDBACK_KEY)

        if critic_exited:
            termination_reason = (
                f"Critic stopped the loop after round {final_round} "
                "(exit_loop and/or escalate on decision=stop)."
            )
        elif final_round >= max_rounds:
            termination_reason = (
                f"Reached configured maximum of {max_rounds} rounds."
            )
        else:
            termination_reason = (
                f"Loop ended after round {final_round} "
                f"(max_rounds={max_rounds}, critic_stopped={critic_exited})."
            )

        final_image = run_dir / "final_canvas.png"
        save_canvas(str(final_image))
        logger.info(verify_snapshot(final_image))

        logger.section("Run complete")
        logger.info(f"Rounds completed: {final_round}")
        logger.info(f"Termination reason: {termination_reason}")
        if final_feedback is not None:
            logger.info(
                "Final critic feedback:\n"
                f"{format_json(final_feedback)}"
            )

        snapshots = sorted(run_dir.glob("round_*.png"))
        logger.info(f"Round snapshots saved: {len(snapshots)}")
        for snapshot in snapshots:
            logger.info(verify_snapshot(snapshot), also_print=False)

        await runner.close()

    except Exception as exc:  # noqa: BLE001 - keep a durable failure log
        termination_reason = f"Aborted due to error: {exc}"
        logger.section("Fatal error")
        logger.info(termination_reason)
        raise
    finally:
        set_diagnostics_sink(None)
        logger.section("End of log")
        logger.info(f"Termination reason: {termination_reason}")
        logger.close()

    return run_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    print(
        f"Starting Painter-Critic run (max_rounds={args.max_rounds})...",
        flush=True,
    )
    run_dir = asyncio.run(run_drawing_session(max_rounds=args.max_rounds))
    print(f"Done. Results written to: {run_dir}", flush=True)
    print(f"Conversation log: {run_dir / 'conversation_log.txt'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
