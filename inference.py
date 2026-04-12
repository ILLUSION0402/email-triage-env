"""
Baseline Inference Script for Email Triage OpenEnv
Uses OpenAI-compatible client to run an LLM agent against all 3 tasks.
Reads credentials from environment variables.
Emits structured [START], [STEP], [END] logs to stdout.
"""

import os
import json
import time
import requests
from openai import OpenAI

# ─── Config from environment ─────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
ENV_URL      = os.environ.get("ENV_URL", "http://localhost:7860")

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

def call_env(endpoint: str, method: str = "GET", data: dict = None) -> dict:
    url = f"{ENV_URL}{endpoint}"
    try:
        if method == "POST":
            resp = requests.post(url, json=data, timeout=30)
        else:
            resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        print(json.dumps({"type": "ERROR", "stage": "call_env", "error": str(e)}), flush=True)
        raise

def run_task(task_id: int, client: OpenAI) -> dict:
    # Reset environment for this task
    obs = call_env(f"/reset?task_id={task_id}", method="POST")
    done = False
    task_rewards = []
    step_num = 0

    while not done:
        step_num += 1
        email_prompt = f"""Subject: {obs['subject']}
From: {obs['sender']}
Time: {obs['timestamp']}

{obs['body']}

Instructions: {obs['instructions']}"""

        # Call LLM
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": email_prompt}
                ],
                max_tokens=300,
                temperature=0.0
            )
            raw = response.choices[0].message.content.strip()
        except Exception as e:
            print(json.dumps({"type": "ERROR", "stage": "llm_call", "error": str(e)}), flush=True)
            raw = ""

        # Parse action
        try:
            clean = raw.replace("```json", "").replace("```", "").strip()
            action = json.loads(clean)
        except (json.JSONDecodeError, Exception):
            action = {
                "priority": "medium",
                "department": "support",
                "summary": "Could not parse response.",
                "needs_response": True
            }

        # Step environment
        try:
            result = call_env("/step", method="POST", data=action)
        except Exception as e:
            print(json.dumps({"type": "ERROR", "stage": "env_step", "error": str(e)}), flush=True)
            break

        reward = result["reward"]["score"]
        done = result["done"]
        obs = result["observation"]

        task_rewards.append(reward)

        print(json.dumps({
            "type": "STEP",
            "task_id": task_id,
            "step": step_num,
            "email_id": result["observation"].get("email_id", ""),
            "action": action,
            "reward": reward,
            "breakdown": result["reward"]["breakdown"],
            "feedback": result["reward"]["feedback"],
            "done": done
        }), flush=True)

        time.sleep(0.5)

    avg_reward = sum(task_rewards) / len(task_rewards) if task_rewards else 0.0
    return {"task_id": task_id, "rewards": task_rewards, "avg_reward": round(avg_reward, 4)}

def main():
    # ── Create client safely inside main ──────────────────────────────────
    try:
        client = OpenAI(
            base_url=API_BASE_URL,
            api_key=HF_TOKEN if HF_TOKEN else "dummy"
        )
    except Exception as e:
        print(json.dumps({"type": "ERROR", "stage": "client_init", "error": str(e)}), flush=True)
        raise

    print(json.dumps({
        "type": "START",
        "model": MODEL_NAME,
        "env_url": ENV_URL,
        "tasks": [1, 2, 3]
    }), flush=True)

    all_results = []

    for task_id in [1, 2, 3]:
        try:
            print(json.dumps({"type": "STEP", "task_id": task_id, "step": 0, "status": "starting_task"}), flush=True)
            result = run_task(task_id, client)
            all_results.append(result)
        except Exception as e:
            print(json.dumps({"type": "ERROR", "task_id": task_id, "error": str(e)}), flush=True)
            all_results.append({"task_id": task_id, "rewards": [], "avg_reward": 0.0})

    overall_avg = sum(r["avg_reward"] for r in all_results) / len(all_results)

    print(json.dumps({
        "type": "END",
        "results": all_results,
        "overall_avg_reward": round(overall_avg, 4),
        "task_scores": {str(r["task_id"]): r["avg_reward"] for r in all_results}
    }), flush=True)

if __name__ == "__main__":
    main()
