"""
Baseline Inference Script for Email Triage OpenEnv
Uses ONLY Python stdlib - no external dependencies whatsoever.
Makes LLM calls via urllib + raw HTTP (OpenAI-compatible API).
"""

import os
import json
import time
import urllib.request
import urllib.error

# ─── Config ──────────────────────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
ENV_URL      = os.environ.get("ENV_URL", "http://localhost:7860")

SYSTEM_PROMPT = """You are an expert email triage assistant for a B2B SaaS company.
Triage each email by assigning priority, routing department, summary, and response decision.

Priority: low | medium | high | critical
Department: sales | support | billing | engineering | hr | spam

- critical: Production outages, legal/compliance, large revenue at risk, immediate deadlines
- high: Overdue payments, renewal risks, bugs affecting many users
- medium: Feature requests, non-blocking bugs, general inquiries
- low: Newsletters, social invites, no action needed

Respond with valid JSON only, no markdown:
{
  "priority": "...",
  "department": "...",
  "summary": "...",
  "needs_response": true
}"""

def http_post(url, data, headers=None):
    body = json.dumps(data).encode("utf-8")
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=body, headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

def http_get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def call_llm(messages):
    url = f"{API_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 300,
        "temperature": 0.0
    }
    try:
        result = http_post(url, payload, headers)
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(json.dumps({"type": "ERROR", "stage": "llm_call", "error": str(e)}), flush=True)
        return ""

def call_env(endpoint, method="GET", data=None):
    url = f"{ENV_URL}{endpoint}"
    try:
        if method == "POST":
            return http_post(url, data or {})
        else:
            return http_get(url)
    except urllib.error.URLError as e:
        print(json.dumps({"type": "ERROR", "stage": "call_env", "url": url, "error": str(e)}), flush=True)
        raise

def run_task(task_id):
    obs = call_env(f"/reset?task_id={task_id}", method="POST")
    done = False
    task_rewards = []
    step_num = 0

    while not done:
        step_num += 1
        email_prompt = (
            f"Subject: {obs['subject']}\n"
            f"From: {obs['sender']}\n"
            f"Time: {obs['timestamp']}\n\n"
            f"{obs['body']}\n\n"
            f"Instructions: {obs['instructions']}"
        )

        raw = call_llm([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": email_prompt}
        ])

        try:
            action = json.loads(raw.replace("```json", "").replace("```", "").strip())
        except Exception:
            action = {
                "priority": "medium",
                "department": "support",
                "summary": "Could not parse LLM response.",
                "needs_response": True
            }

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
            result = run_task(task_id)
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
