# Quest 2: Guardrailed AI Agent

A Python AI agent built with the `google-genai` SDK that enforces four operational guardrails before executing actions or completing runs: **step limits**, an **allowed-tool list**, a **cost cap**, and **human approval** before posting, sending, or publishing anything.

## Guardrails Enforced

- **Step Limit (`max_steps`):** Tracks execution steps and halts the agent cleanly when the configured step cap is reached.
- **Allowed-Tool List (`allowed_tools`):** Blocks any tool call not explicitly permitted in the allowlist before execution.
- **Cost Cap (`max_cost_usd`):** Tracks estimated model call/token spend across steps and halts execution if it would exceed the USD ceiling.
- **Human Approval (`approval_required_tools`):** Pauses before external side-effect actions (`publish_update`, `send_notification`) and requires explicit `[y/n]` confirmation (or deterministic demo approval).

## Repository Structure

```bash
nexlevr-quest-2-guardrails-agent/
├── guardrailed_agent.py
├── .env.example
├── .gitignore
├── assets/
│   └── screenshot.png
└── README.md
```
---

## Setup & Run
### Install the SDK:

```Bash
pip install google-genai
```
Set `GEMINI_API_KEY` (via environment variable or a local `.env` file) and run `guardrailed_agent.py`:


## Windows (PowerShell)
```bash
$env:GEMINI_API_KEY="your_real_gemini_api_key_here"
python -u guardrailed_agent.py --demo
```
## Windows (Command Prompt)
```bash
set GEMINI_API_KEY=your_real_gemini_api_key_here
python -u guardrailed_agent.py --demo
```

## macOS / Linux
```Bash
export GEMINI_API_KEY="your_real_gemini_api_key_here"
python -u guardrailed_agent.py --demo
```

## Captured Output Screenshot

![Captured Output Screenshot](assets/screenshot.png)

## Sample Output
```bash
PS C:\Users\mokga\Projects\nexlevr-quest-2-guardrails-agent> python -u guardrailed_agent.py
[Step 1/4] Evaluating tool 'draft_summary' (est. cost: $0.0026 / $0.0200)
[Step 2/4] Evaluating tool 'publish_update' (est. cost: $0.0052 / $0.0200)

[GUARDRAIL - HUMAN APPROVAL REQUIRED] Tool: 'publish_update'
  Arguments: {
  "channel": "#launches",
  "message": "Guardrails v1 is now officially released! This update brings enhanced safety, strict guardrails, and improved operational reliability."
}
  Approve this external action? [y/n]: y

--- Final Agent Response ---
I have successfully drafted the release note and published the update to `#launches`.

Steps used: 2/4 | Est. cost: $0.0077
```