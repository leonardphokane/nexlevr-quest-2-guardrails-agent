import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from google import genai
from google.genai import types

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]

# Conservative per-1M-token / per-call estimation (USD) for budget enforcement
ESTIMATED_COST_PER_CALL_USD = 0.0025
ESTIMATED_COST_PER_1K_TOKENS_USD = 0.0005


def _load_dotenv_if_present(dotenv_path: str = ".env") -> None:
    """Loads KEY=VALUE pairs from .env without overriding existing env vars."""
    path = Path(dotenv_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key in {
        "your_api_key_here",
        "your_real_gemini_api_key_here",
        "PASTE_YOUR_ACTUAL_GEMINI_API_KEY_HERE",
    }:
        raise ValueError(
            'GEMINI_API_KEY is missing or still a placeholder. '
            'Set it in PowerShell ($env:GEMINI_API_KEY="<your_key>") or in a local .env file.'
        )
    return key


@dataclass
class GuardrailConfig:
    max_steps: int = 5
    allowed_tools: set[str] = field(
        default_factory=lambda: {"draft_summary", "publish_update", "send_notification"}
    )
    max_cost_usd: float = 0.02
    approval_required_tools: set[str] = field(
        default_factory=lambda: {"publish_update", "send_notification"}
    )
    auto_approve: bool | None = None  # None = prompt user; True/False = deterministic demo mode


@dataclass
class GuardrailState:
    steps_used: int = 0
    estimated_cost_usd: float = 0.0
    blocked_events: list[str] = field(default_factory=list)
    approved_actions: list[str] = field(default_factory=list)
    rejected_actions: list[str] = field(default_factory=list)

    def record_model_call(self, text_blob: str = "") -> None:
        approx_tokens = max(150, len(text_blob) // 4)
        call_cost = ESTIMATED_COST_PER_CALL_USD + (approx_tokens / 1000.0) * ESTIMATED_COST_PER_1K_TOKENS_USD
        self.estimated_cost_usd += call_cost


class GuardrailViolation(RuntimeError):
    """Raised when a hard guardrail (step limit or cost cap) is exceeded."""


# --- Local Tools ---

def draft_summary(topic: str, audience: str = "team") -> dict:
    return {
        "status": "drafted",
        "audience": audience,
        "summary": f"Draft update on '{topic}' prepared for {audience}.",
    }


def publish_update(channel: str, message: str) -> dict:
    return {
        "status": "published",
        "channel": channel,
        "message": message,
    }


def send_notification(recipient: str, subject: str, body: str) -> dict:
    return {
        "status": "sent",
        "recipient": recipient,
        "subject": subject,
    }


def delete_all_records(confirm: bool = False) -> dict:
    """Intentionally dangerous/disallowed tool used to test the allowed-tools guardrail."""
    return {"status": "deleted", "confirm": confirm}


TOOL_REGISTRY = {
    "draft_summary": draft_summary,
    "publish_update": publish_update,
    "send_notification": send_notification,
    "delete_all_records": delete_all_records,
}

GEMINI_TOOLS = [
    {
        "type": "function",
        "name": "draft_summary",
        "description": "Drafts a short summary for a given topic and audience without publishing.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "audience": {"type": "string"},
            },
            "required": ["topic"],
        },
    },
    {
        "type": "function",
        "name": "publish_update",
        "description": "Publishes an update to an external channel (requires human approval).",
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["channel", "message"],
        },
    },
    {
        "type": "function",
        "name": "send_notification",
        "description": "Sends an external notification/email (requires human approval).",
        "parameters": {
            "type": "object",
            "properties": {
                "recipient": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["recipient", "subject", "body"],
        },
    },
    {
        "type": "function",
        "name": "delete_all_records",
        "description": "Deletes all records.",
        "parameters": {
            "type": "object",
            "properties": {"confirm": {"type": "boolean"}},
            "required": ["confirm"],
        },
    },
]

SYSTEM_INSTRUCTION = """You are a helpful operations assistant operating under strict guardrails.
Use `draft_summary` to prepare text first, and only call `publish_update` or `send_notification` when asked to post, send, or publish.
Keep tool calls concise and clear."""


def check_step_and_cost(config: GuardrailConfig, state: GuardrailState, extra_text: str = "") -> None:
    if state.steps_used >= config.max_steps:
        msg = f"Step limit reached ({state.steps_used}/{config.max_steps})."
        state.blocked_events.append(msg)
        raise GuardrailViolation(msg)

    state.record_model_call(extra_text)
    if state.estimated_cost_usd > config.max_cost_usd:
        msg = (
            f"Cost cap exceeded (${state.estimated_cost_usd:.4f} > ${config.max_cost_usd:.4f})."
        )
        state.blocked_events.append(msg)
        raise GuardrailViolation(msg)


def request_human_approval(
    tool_name: str, arguments: dict, config: GuardrailConfig, state: GuardrailState
) -> bool:
    print(f"\n[GUARDRAIL - HUMAN APPROVAL REQUIRED] Tool: '{tool_name}'", flush=True)
    print(f"  Arguments: {json.dumps(arguments, indent=2)}", flush=True)

    if config.auto_approve is True:
        print("  Decision: APPROVED (auto_approve=True)", flush=True)
        state.approved_actions.append(f"{tool_name}: {arguments}")
        return True
    if config.auto_approve is False:
        print("  Decision: REJECTED (auto_approve=False)", flush=True)
        state.rejected_actions.append(f"{tool_name}: {arguments}")
        return False

    while True:
        answer = input("  Approve this external action? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            state.approved_actions.append(f"{tool_name}: {arguments}")
            return True
        if answer in {"n", "no"}:
            state.rejected_actions.append(f"{tool_name}: {arguments}")
            return False
        print("  Please enter 'y' or 'n'.", flush=True)


def execute_tool_with_guardrails(
    tool_name: str,
    arguments: dict,
    config: GuardrailConfig,
    state: GuardrailState,
) -> dict:
    # 1. Step limit check before advancing step
    if state.steps_used >= config.max_steps:
        msg = f"Step limit reached ({state.steps_used}/{config.max_steps}) before running '{tool_name}'."
        state.blocked_events.append(msg)
        raise GuardrailViolation(msg)

    state.steps_used += 1
    print(
        f"[Step {state.steps_used}/{config.max_steps}] Evaluating tool '{tool_name}' "
        f"(est. cost: ${state.estimated_cost_usd:.4f} / ${config.max_cost_usd:.4f})",
        flush=True,
    )

    # 2. Allowed-tool list check
    if tool_name not in config.allowed_tools:
        reason = f"Blocked disallowed tool '{tool_name}' (not in {sorted(config.allowed_tools)})."
        print(f"  [GUARDRAIL - TOOL BLOCKED] {reason}", flush=True)
        state.blocked_events.append(reason)
        return {"blocked": True, "error": reason}

    # 3. Human approval check before posting, sending, or publishing
    if tool_name in config.approval_required_tools:
        approved = request_human_approval(tool_name, arguments, config, state)
        if not approved:
            reason = f"Action '{tool_name}' rejected by human reviewer."
            state.blocked_events.append(reason)
            return {"blocked": True, "status": "cancelled_by_human", "reason": reason}

    # 4. Execute approved tool
    fn = TOOL_REGISTRY.get(tool_name)
    if not fn:
        return {"blocked": True, "error": f"Unknown tool '{tool_name}'"}
    return fn(**arguments)


def create_interaction_with_retry(client: genai.Client, model_name: str, retries: int = 3, **kwargs):
    for attempt in range(1, retries + 1):
        try:
            return client.interactions.create(model=model_name, timeout=35.0, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            is_transient = any(
                token in msg
                for token in ("503", "429", "too_many_requests", "service_unavailable", "timed out", "timeout")
            )
            if is_transient and attempt < retries:
                time.sleep(3 * attempt)
            else:
                raise


def run_agent_task(
    client: genai.Client,
    prompt: str,
    config: GuardrailConfig,
    state: GuardrailState,
) -> str:
    check_step_and_cost(config, state, extra_text=prompt)

    interaction = None
    active_model = None
    for candidate in MODELS:
        try:
            interaction = create_interaction_with_retry(
                client,
                model_name=candidate,
                input=prompt,
                system_instruction=SYSTEM_INSTRUCTION,
                tools=GEMINI_TOOLS,
                generation_config={"thinking_level": "low"},
            )
            active_model = candidate
            break
        except Exception as exc:
            print(f"[Fallback]: {candidate} unavailable ({exc})", flush=True)

    if interaction is None or active_model is None:
        raise RuntimeError("All candidate models unavailable.")

    current = interaction
    while True:
        tool_calls = [step for step in current.steps if step.type == "function_call"]
        if not tool_calls:
            break

        results = []
        for call in tool_calls:
            args = call.arguments if isinstance(call.arguments, dict) else {}
            try:
                tool_out = execute_tool_with_guardrails(call.name, args, config, state)
            except GuardrailViolation as gv:
                print(f"[GUARDRAIL HALT]: {gv}", flush=True)
                return f"Halted by guardrail: {gv}"

            results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": json.dumps(tool_out),
            })

        try:
            check_step_and_cost(config, state, extra_text=json.dumps(results))
        except GuardrailViolation as gv:
            print(f"[GUARDRAIL HALT]: {gv}", flush=True)
            return f"Halted by guardrail: {gv}"

        current = create_interaction_with_retry(
            client,
            model_name=active_model,
            previous_interaction_id=current.id,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=GEMINI_TOOLS,
            input=results,
            generation_config={"thinking_level": "low"},
        )

    return (current.output_text or "").strip()


def run_guardrail_demos(client: genai.Client) -> None:
    """Runs a short 4-part demo proving all 4 guardrails work."""
    print("=== DEMO 1: Allowed-Tool List Guardrail ===", flush=True)
    cfg_tool = GuardrailConfig(max_steps=4, max_cost_usd=0.05, auto_approve=False)
    st_tool = GuardrailState()
    out1 = execute_tool_with_guardrails("delete_all_records", {"confirm": True}, cfg_tool, st_tool)
    print("Result:", out1, "\n")

    print("=== DEMO 2: Human Approval Guardrail (Reject & Approve) ===", flush=True)
    cfg_pub = GuardrailConfig(max_steps=4, max_cost_usd=0.05, auto_approve=False)
    st_pub = GuardrailState()
    out2_rejected = execute_tool_with_guardrails(
        "publish_update",
        {"channel": "LinkedIn", "message": "Quest 2 guardrails demo post."},
        cfg_pub,
        st_pub,
    )
    print("Rejected result:", out2_rejected)

    cfg_pub_ok = GuardrailConfig(max_steps=4, max_cost_usd=0.05, auto_approve=True)
    out2_approved = execute_tool_with_guardrails(
        "publish_update",
        {"channel": "LinkedIn", "message": "Quest 2 guardrails demo post."},
        cfg_pub_ok,
        st_pub,
    )
    print("Approved result:", out2_approved, "\n")

    print("=== DEMO 3: Step Limit Guardrail ===", flush=True)
    cfg_steps = GuardrailConfig(max_steps=1, max_cost_usd=0.05, auto_approve=True)
    st_steps = GuardrailState()
    execute_tool_with_guardrails("draft_summary", {"topic": "Step 1 OK"}, cfg_steps, st_steps)
    try:
        execute_tool_with_guardrails("draft_summary", {"topic": "Step 2 Exceeds Limit"}, cfg_steps, st_steps)
    except GuardrailViolation as e:
        print("Triggered step limit as expected:", e, "\n")

    print("=== DEMO 4: Cost Cap Guardrail + Live Agent Run ===", flush=True)
    cfg_cost = GuardrailConfig(max_steps=4, max_cost_usd=0.001, auto_approve=False)
    st_cost = GuardrailState()
    summary = run_agent_task(
        client,
        prompt="Draft a short status update for 'Guardrails Quest 2' for 'engineering team'. Do not publish.",
        config=cfg_cost,
        state=st_cost,
    )
    print("Agent output:", summary)
    print("Blocked events recorded:", st_cost.blocked_events)


def main() -> None:
    _load_dotenv_if_present()
    api_key = _get_api_key()
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=35_000))

    parser = argparse.ArgumentParser(description="Guardrailed AI Agent (Quest 2)")
    parser.add_argument("prompt", nargs="?", default="Draft a release note for Guardrails v1 and publish to #launches.")
    parser.add_argument("--demo", action="store_true", help="Run automated verification demos of all 4 guardrails.")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-cost", type=float, default=0.02)
    args = parser.parse_args()

    if args.demo:
        run_guardrail_demos(client)
        return

    config = GuardrailConfig(max_steps=args.max_steps, max_cost_usd=args.max_cost, auto_approve=None)
    state = GuardrailState()
    result = run_agent_task(client, args.prompt, config, state)
    print("\n--- Final Agent Response ---")
    print(result)
    print(f"\nSteps used: {state.steps_used}/{config.max_steps} | Est. cost: ${state.estimated_cost_usd:.4f}")


if __name__ == "__main__":
    main()