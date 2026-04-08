"""
Email Triage OpenEnv Environment
Real-world task: An AI agent must triage incoming emails by classifying priority,
routing to correct department, and summarizing action items.
"""

import random
from typing import Any, Optional
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

# ─── Pydantic Models ────────────────────────────────────────────────────────

class Observation(BaseModel):
    email_id: str
    subject: str
    body: str
    sender: str
    timestamp: str
    step_number: int
    task_id: int
    instructions: str

class Action(BaseModel):
    priority: str          # "low", "medium", "high", "critical"
    department: str        # "sales", "support", "billing", "engineering", "hr", "spam"
    summary: str           # 1-2 sentence action summary
    needs_response: bool   # does this email need a reply?

class Reward(BaseModel):
    score: float           # 0.0 - 1.0
    breakdown: dict        # partial scores per dimension
    feedback: str

# ─── Email Dataset ───────────────────────────────────────────────────────────

EMAILS = {
    # TASK 1 - EASY: Clear priority + department signals
    1: [
        {
            "email_id": "E001",
            "subject": "URGENT: Server is completely down - customers affected",
            "body": "Hi team, our production server went offline 10 minutes ago. We have 500+ customers unable to access the platform. Error logs show database connection timeout. We need immediate help. This is costing us thousands per minute.",
            "sender": "cto@clientcorp.com",
            "timestamp": "2024-03-15 09:02:00",
            "answer": {"priority": "critical", "department": "engineering", "needs_response": True}
        },
        {
            "email_id": "E002",
            "subject": "Invoice #4521 - Payment overdue 60 days",
            "body": "Dear team, this is a reminder that invoice #4521 for $12,500 is now 60 days overdue. Please arrange payment immediately or contact us to discuss a payment plan. Further delays may result in service suspension.",
            "sender": "billing@vendor.com",
            "timestamp": "2024-03-15 09:15:00",
            "answer": {"priority": "high", "department": "billing", "needs_response": True}
        },
        {
            "email_id": "E003",
            "subject": "Free webinar invitation: 10 tips for productivity",
            "body": "Hi there! Join our free webinar next Tuesday to learn 10 productivity tips. No obligation. Click here to register. Unsubscribe anytime.",
            "sender": "newsletter@randomcompany.com",
            "timestamp": "2024-03-15 09:20:00",
            "answer": {"priority": "low", "department": "spam", "needs_response": False}
        },
    ],
    # TASK 2 - MEDIUM: Ambiguous signals, mixed content
    2: [
        {
            "email_id": "E004",
            "subject": "Question about renewing our subscription",
            "body": "Hello, our annual subscription expires in 3 weeks. We're very happy with the service but have some budget constraints this quarter. Could we discuss a possible discount or a shorter term plan? We'd hate to cancel but need to justify the cost to our CFO.",
            "sender": "manager@mediumco.com",
            "timestamp": "2024-03-15 10:00:00",
            "answer": {"priority": "high", "department": "sales", "needs_response": True}
        },
        {
            "email_id": "E005",
            "subject": "Bug report - export function sometimes fails",
            "body": "Hi support, I've noticed that the CSV export feature fails about 20% of the time. I haven't been able to reproduce it consistently - it seems to happen mostly with large datasets (>10k rows). When it fails it just shows a spinner forever. Not blocking but quite annoying. Please look into it when you get a chance.",
            "sender": "user123@client.com",
            "timestamp": "2024-03-15 10:30:00",
            "answer": {"priority": "medium", "department": "engineering", "needs_response": True}
        },
        {
            "email_id": "E006",
            "subject": "Re: Re: Re: Team lunch next Friday?",
            "body": "Sounds good to me! I can do 12:30pm. Should we book the Italian place again? Also cc'ing Sarah since she mentioned wanting to join last time.",
            "sender": "colleague@ourcompany.com",
            "timestamp": "2024-03-15 11:00:00",
            "answer": {"priority": "low", "department": "hr", "needs_response": True}
        },
    ],
    # TASK 3 - HARD: Subtle, requires deep reading + inference
    3: [
        {
            "email_id": "E007",
            "subject": "Following up on our meeting",
            "body": "Hi, following up on our call last week. I've spoken with our legal team and they have some concerns about the data processing clauses in section 4.2 and 7.1 of the contract. Specifically around GDPR compliance and data residency requirements. We need this resolved before we can proceed with the $2.3M annual contract. Our board meeting is in 10 days.",
            "sender": "vp@enterpriseclient.com",
            "timestamp": "2024-03-15 08:00:00",
            "answer": {"priority": "critical", "department": "sales", "needs_response": True}
        },
        {
            "email_id": "E008",
            "subject": "Feedback on the new dashboard",
            "body": "Hey, I've been using the new analytics dashboard for a month now. Overall it's better than before. One thing - the date filter resets every time I switch tabs which is really frustrating when I'm doing deep analysis. I end up re-selecting the same date range 20+ times per session. My whole team complains about this too. Otherwise great work!",
            "sender": "poweruser@bigclient.com",
            "timestamp": "2024-03-15 09:45:00",
            "answer": {"priority": "medium", "department": "engineering", "needs_response": True}
        },
        {
            "email_id": "E009",
            "subject": "Notice of Audit - Data Access Logs Required",
            "body": "To Whom It May Concern, pursuant to regulation 45 CFR 164.312, we are conducting a routine compliance audit. We require access logs for all user data accessed between January 1 and March 1, 2024, including user IDs, timestamps, and data categories accessed. Please provide these within 5 business days. Failure to comply may result in regulatory action.",
            "sender": "auditor@regulatorybody.gov",
            "timestamp": "2024-03-15 08:30:00",
            "answer": {"priority": "critical", "department": "engineering", "needs_response": True}
        },
    ]
}

# ─── Environment State ───────────────────────────────────────────────────────

class EmailTriageEnv:
    def __init__(self):
        self.current_task = 1
        self.current_email_index = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.history = []
        self.done = False

    def reset(self, task_id: int = 1) -> Observation:
        self.current_task = task_id
        self.current_email_index = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.history = []
        self.done = False
        return self._get_observation()

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict]:
        emails = EMAILS[self.current_task]
        current_email = emails[self.current_email_index]
        answer = current_email["answer"]

        # ── Compute reward ──────────────────────────────────────────────────
        reward_breakdown = {}

        # Priority scoring (40% of step reward)
        priority_map = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        correct_priority = answer["priority"]
        agent_priority = action.priority
        priority_distance = abs(priority_map.get(agent_priority, 0) - priority_map.get(correct_priority, 0))
        priority_score = max(0.0, 1.0 - (priority_distance * 0.4))
        reward_breakdown["priority"] = round(priority_score, 3)

        # Department routing (35% of step reward)
        dept_score = 1.0 if action.department == answer["department"] else 0.0
        # Partial credit for close matches
        close_depts = {
            ("support", "engineering"): 0.4,
            ("engineering", "support"): 0.4,
            ("sales", "billing"): 0.3,
            ("billing", "sales"): 0.3,
        }
        if dept_score == 0.0:
            dept_score = close_depts.get((action.department, answer["department"]), 0.0)
        reward_breakdown["department"] = round(dept_score, 3)

        # Needs-response accuracy (15% of step reward)
        response_score = 1.0 if action.needs_response == answer["needs_response"] else 0.0
        reward_breakdown["needs_response"] = round(response_score, 3)

        # Summary quality (10% - length + non-empty heuristic)
        summary_score = 0.0
        if action.summary and len(action.summary.strip()) > 20:
            summary_score = min(1.0, len(action.summary.strip()) / 100)
        reward_breakdown["summary"] = round(summary_score, 3)

        # Penalty for clearly wrong critical misses
        penalty = 0.0
        if correct_priority == "critical" and agent_priority in ["low", "medium"]:
            penalty = 0.3  # heavy penalty for missing critical emails
        if correct_priority == "low" and agent_priority == "critical":
            penalty = 0.15  # penalty for false alarms
        reward_breakdown["penalty"] = round(-penalty, 3)

        # Weighted total
        step_score = (
            priority_score * 0.40 +
            dept_score     * 0.35 +
            response_score * 0.15 +
            summary_score  * 0.10 -
            penalty
        )
        step_score = max(0.0, min(1.0, step_score))

        reward = Reward(
            score=round(step_score, 4),
            breakdown=reward_breakdown,
            feedback=self._generate_feedback(action, answer, step_score)
        )

        self.history.append({
            "email_id": current_email["email_id"],
            "action": action.dict(),
            "reward": reward.dict()
        })
        self.total_reward += step_score
        self.step_count += 1
        self.current_email_index += 1

        # Done if all emails in task processed
        done = self.current_email_index >= len(emails)
        self.done = done

        next_obs = self._get_observation() if not done else self._get_observation()
        return next_obs, reward, done, {"total_reward": self.total_reward, "step": self.step_count}

    def state(self) -> dict:
        return {
            "current_task": self.current_task,
            "step_count": self.step_count,
            "current_email_index": self.current_email_index,
            "total_reward": round(self.total_reward, 4),
            "done": self.done,
            "history": self.history
        }

    def _get_observation(self) -> Observation:
        emails = EMAILS[self.current_task]
        if self.current_email_index >= len(emails):
            # Return last email obs when done
            email = emails[-1]
        else:
            email = emails[self.current_email_index]

        task_instructions = {
            1: "EASY TASK: Triage each email. Classify priority (low/medium/high/critical), route to department (sales/support/billing/engineering/hr/spam), summarize action needed, and decide if a response is needed.",
            2: "MEDIUM TASK: Triage emails with mixed or ambiguous signals. Use context clues to determine true urgency and correct routing. Some emails may seem low priority but have business-critical implications.",
            3: "HARD TASK: Triage complex emails requiring deep reading. Some emails hide critical urgency behind polite or technical language. Consider business impact, regulatory requirements, and implied deadlines."
        }

        return Observation(
            email_id=email["email_id"],
            subject=email["subject"],
            body=email["body"],
            sender=email["sender"],
            timestamp=email["timestamp"],
            step_number=self.step_count,
            task_id=self.current_task,
            instructions=task_instructions[self.current_task]
        )

    def _generate_feedback(self, action: Action, answer: dict, score: float) -> str:
        if score >= 0.85:
            return f"Excellent triage! Priority and routing both correct."
        elif score >= 0.60:
            fb = []
            if action.priority != answer["priority"]:
                fb.append(f"Priority should be '{answer['priority']}', not '{action.priority}'")
            if action.department != answer["department"]:
                fb.append(f"Better department: '{answer['department']}'")
            return "Good attempt. " + ". ".join(fb)
        else:
            return f"Incorrect. Expected priority='{answer['priority']}', department='{answer['department']}'. Review the email carefully for urgency signals."


# ─── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(title="Email Triage OpenEnv", version="1.0.0")
env = EmailTriageEnv()

@app.get("/")
def root():
    return {"status": "ok", "env": "email-triage", "version": "1.0.0"}

@app.post("/reset")
def reset(task_id: int = 1):
    obs = env.reset(task_id=task_id)
    return obs.dict()

@app.post("/step")
def step(action: Action):
    obs, reward, done, info = env.step(action)
    return {
        "observation": obs.dict(),
        "reward": reward.dict(),
        "done": done,
        "info": info
    }

@app.get("/state")
def state():
    return env.state()

@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"task_id": 1, "name": "Basic Email Triage", "difficulty": "easy", "num_emails": 3},
            {"task_id": 2, "name": "Ambiguous Signal Triage", "difficulty": "medium", "num_emails": 3},
            {"task_id": 3, "name": "Complex Business Email Triage", "difficulty": "hard", "num_emails": 3},
        ]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
