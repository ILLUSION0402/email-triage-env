"""
Baseline Inference Script for Email Triage OpenEnv
Uses OpenAI-compatible client to run an LLM agent against all 3 tasks.
Reads credentials from environment variables.
Emits structured [START], [STEP], [END] logs to stdout.
"""

import os
import sys
import json
import time
import traceback

import requests

# ─── Config from environment ─────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
ENV_URL      = os.environ.get("ENV_URL", "http://localhost:7860")

# ─── Lazy client initialisation ──────────────────────────────────────────────
_client = None

def _get_client():
    """Create the OpenAI client on first use so import-time errors are caught."""
    global _client
    if _client is None:
        from openai import OpenAI          # import here so missing-package is caught
        api_key = HF_TOKEN or os.environ.get("OPENAI_API_KEY", "dummy")
        _client = OpenAI(base_url=API_BASE_URL, api_key=api_key)
    return _client

# ─── Default fallback action ─────────────────────────────────────────────────
FALLBACK_ACTION = {
    "priority": "medium",
    "department": "support",
    "summary": "Automated fallback — unable to process this email.",
    "needs_response": True,
}

SYSTEM_PROMPT = """You are an expert email triage assistant for a B2B SaaS company.

Your job is to triage each incoming email by:
1. Assigning a priority: "low", "medium", "high", or "critical"
2. Routing to the correct department: "sales", "support", "billing", "engineering", "hr", or "spam"
3. Writing a 1-2 sentence summary of the required action
4. Deciding if the email needs a reply (true/false)

Priority guidelines:
- critical: Production outages, legal/compliance issues, large revenue at risk, immediate deadlines
- high: Overdue payments, renewal risks, bugs affecting many users, time-sensitive requests
- medium: Feature requests, non-blocking bugs, general inquiries, moderate urgency
- low: FYI emails, newsletters, social invites, no action needed

Always respond with valid JSON only, in this exact format:
{
  "priority": "...",
  "department": "...",
  "summary": "...",
  "needs_response": true/false
}"""

# ─── Helpers ──────────────────────────────────────────────────────────────────

def call_env(endpoint: str, method: str = "GET", data: dict = None) -> dict:
    """Call the environment API with retries."""
    url = f"{ENV_URL}{endpoint}"
    last_err = None
    for attempt in range(3):
        try:
            if method == "POST":
                resp = requests.post(url, json=data, timeout=30)
            else:
                resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            print(json.dumps({
                "type": "STEP",
                "warning": f"env call failed (attempt {attempt+1}/3): {exc}"
            }), flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Environment unreachable after 3 attempts: {last_err}")


def call_llm(email_prompt: str) -> dict:
    """Call the LLM and return a parsed action dict; falls back on any error."""
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": email_prompt},
            ],
            max_tokens=300,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        clean = raw.replace("```json", "").replace("```", "").strip()
        action = json.loads(clean)

        # Validate required keys
        for key in ("priority", "department", "summary", "needs_response"):
            if key not in action:
                action[key] = FALLBACK_ACTION[key]
        return action

    except json.JSONDecodeError:
        print(json.dumps({"type": "STEP", "warning": "LLM returned non-JSON, using fallback"}), flush=True)
        return dict(FALLBACK_ACTION)
    except Exception as exc:
        print(json.dumps({"type": "STEP", "warning": f"LLM call error: {exc}"}), flush=True)
        return dict(FALLBACK_ACTION)


# ─── Task runner ──────────────────────────────────────────────────────────────

def run_task(task_id: int) -> dict:
    """Run a single task to completion, handling errors at every step."""
    try:
        obs = call_env(f"/reset?task_id={task_id}", method="POST")
    except RuntimeError as exc:
        print(json.dumps({"type": "STEP", "task_id": task_id, "error": str(exc)}), flush=True)
        return {"task_id": task_id, "rewards": [], "avg_reward": 0.0}

    done = False
    task_rewards = []
    step_num = 0

    while not done:
        step_num += 1

        # Build the prompt from the observation
        try:
            email_prompt = (
                f"Subject: {obs.get('subject', 'N/A')}\n"
                f"From: {obs.get('sender', 'N/A')}\n"
                f"Time: {obs.get('timestamp', 'N/A')}\n\n"
                f"{obs.get('body', '')}\n\n"
                f"Instructions: {obs.get('instructions', '')}"
            )
        except Exception:
            email_prompt = str(obs)

        # Get action from LLM (never throws)
        action = call_llm(email_prompt)

        # Step environment
        try:
            result = call_env("/step", method="POST", data=action)
            reward = result.get("reward", {}).get("score", 0.0)
            done = result.get("done", True)
            obs = result.get("observation", {})
        except RuntimeError as exc:
            print(json.dumps({"type": "STEP", "task_id": task_id, "error": str(exc)}), flush=True)
            break

        task_rewards.append(reward)

        # ── [STEP] log ───────────────────────────────────────────────────
        print(json.dumps({
            "type": "STEP",
            "task_id": task_id,
            "step": step_num,
            "email_id": obs.get("email_id", ""),
            "action": action,
            "reward": reward,
            "breakdown": result.get("reward", {}).get("breakdown", {}),
            "feedback": result.get("reward", {}).get("feedback", ""),
            "done": done,
        }), flush=True)

        time.sleep(0.5)  # avoid rate limits

    avg_reward = sum(task_rewards) / len(task_rewards) if task_rewards else 0.0
    return {"task_id": task_id, "rewards": task_rewards, "avg_reward": round(avg_reward, 4)}


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    try:
        # Validate that the environment is reachable before starting
        print(json.dumps({
            "type": "START",
            "model": MODEL_NAME,
            "env_url": ENV_URL,
            "tasks": [1, 2, 3],
        }), flush=True)

        all_results = []

        for task_id in [1, 2, 3]:
            print(json.dumps({
                "type": "STEP", "task_id": task_id,
                "step": 0, "status": "starting_task",
            }), flush=True)
            result = run_task(task_id)
            all_results.append(result)

        overall_avg = (
            sum(r["avg_reward"] for r in all_results) / len(all_results)
            if all_results else 0.0
        )

        print(json.dumps({
            "type": "END",
            "results": all_results,
            "overall_avg_reward": round(overall_avg, 4),
            "task_scores": {str(r["task_id"]): r["avg_reward"] for r in all_results},
        }), flush=True)

    except Exception:
        # Catch-all: print traceback as a structured log and exit cleanly
        print(json.dumps({
            "type": "END",
            "error": traceback.format_exc(),
            "results": [],
            "overall_avg_reward": 0.0,
        }), flush=True)


if __name__ == "__main__":
    main()
