"""
Baseline Inference Script for Email Triage OpenEnv
Pure stdlib only. Emits [START], [STEP], [END] structured stdout blocks.
"""

import os
import json
import time
import urllib.request
import urllib.error

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
ENV_URL      = os.environ.get("ENV_URL", "http://localhost:7860")

SYSTEM_PROMPT = """You are an expert email triage assistant for a B2B SaaS company.
Triage each email by assigning priority, routing department, summary, and response decision.

Priority: low | medium | high | critical
Department: sales | support | billing | engineering | hr | spam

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

def call_llm(messages):
    url = f"{API_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {"model": MODEL_NAME, "messages": messages, "max_tokens": 300, "temperature": 0.0}
    try:
        result = http_post(url, payload, headers)
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[STEP] error=llm_call details={e}", flush=True)
        return ""

def call_env(endpoint, method="GET", data=None):
    url = f"{ENV_URL}{endpoint}"
    try:
        if method == "POST":
            return http_post(url, data or {})
        else:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[STEP] error=call_env details={e}", flush=True)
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
            action = {"priority": "medium", "department": "support", "summary": "Could not parse response.", "needs_response": True}

        try:
            result = call_env("/step", method="POST", data=action)
        except Exception as e:
            print(f"[STEP] task={task_id} step={step_num} error=env_step details={e}", flush=True)
            break

        reward = result["reward"]["score"]
        done = result["done"]
        obs = result["observation"]
        task_rewards.append(reward)

        # Required [STEP] format
        print(f"[STEP] task={task_id} step={step_num} reward={reward}", flush=True)
        time.sleep(0.5)

    avg_reward = sum(task_rewards) / len(task_rewards) if task_rewards else 0.0
    return {"task_id": task_id, "rewards": task_rewards, "avg_reward": round(avg_reward, 4)}

def main():
    # Required [START] block
    print(f"[START] task=email-triage model={MODEL_NAME} env={ENV_URL}", flush=True)

    all_results = []
    for task_id in [1, 2, 3]:
        try:
            result = run_task(task_id)
            all_results.append(result)
            print(f"[STEP] task={task_id} step=done avg_reward={result['avg_reward']}", flush=True)
        except Exception as e:
            print(f"[STEP] task={task_id} error={e}", flush=True)
            all_results.append({"task_id": task_id, "rewards": [], "avg_reward": 0.0})

    overall_avg = sum(r["avg_reward"] for r in all_results) / len(all_results)

    # Required [END] block
    print(f"[END] task=email-triage score={round(overall_avg, 4)} steps={sum(len(r['rewards']) for r in all_results)}", flush=True)

if __name__ == "__main__":
    main()
