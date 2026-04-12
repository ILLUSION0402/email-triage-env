from pydantic import BaseModel
from fastapi import FastAPI
import uvicorn

app = FastAPI(title="Email Triage OpenEnv", version="1.0.0")

class Action(BaseModel):
    priority: str
    department: str
    summary: str
    needs_response: bool

EMAILS = {
    1: [
        {"email_id":"E001","subject":"URGENT: Server down - customers affected","body":"Our production server went offline 10 minutes ago. 500+ customers cannot access the platform. Database connection timeout. Costing thousands per minute.","sender":"cto@clientcorp.com","timestamp":"2024-03-15 09:02:00","answer":{"priority":"critical","department":"engineering","needs_response":True}},
        {"email_id":"E002","subject":"Invoice #4521 - Payment overdue 60 days","body":"Invoice #4521 for $12,500 is now 60 days overdue. Please arrange payment immediately or contact us. Further delays may result in service suspension.","sender":"billing@vendor.com","timestamp":"2024-03-15 09:15:00","answer":{"priority":"high","department":"billing","needs_response":True}},
        {"email_id":"E003","subject":"Free webinar invitation","body":"Join our free webinar next Tuesday to learn 10 productivity tips. No obligation. Click here to register. Unsubscribe anytime.","sender":"newsletter@randomcompany.com","timestamp":"2024-03-15 09:20:00","answer":{"priority":"low","department":"spam","needs_response":False}},
    ],
    2: [
        {"email_id":"E004","subject":"Question about renewing our subscription","body":"Our annual subscription expires in 3 weeks. We are happy with the service but have budget constraints. Could we discuss a discount? We would hate to cancel but need to justify cost to our CFO.","sender":"manager@mediumco.com","timestamp":"2024-03-15 10:00:00","answer":{"priority":"high","department":"sales","needs_response":True}},
        {"email_id":"E005","subject":"Bug report - export function sometimes fails","body":"The CSV export feature fails about 20% of the time with large datasets over 10k rows. When it fails it shows a spinner forever. Not blocking but quite annoying.","sender":"user123@client.com","timestamp":"2024-03-15 10:30:00","answer":{"priority":"medium","department":"engineering","needs_response":True}},
        {"email_id":"E006","subject":"Re: Re: Team lunch next Friday?","body":"Sounds good to me! I can do 12:30pm. Should we book the Italian place again? Also cc Sarah since she mentioned wanting to join.","sender":"colleague@ourcompany.com","timestamp":"2024-03-15 11:00:00","answer":{"priority":"low","department":"hr","needs_response":True}},
    ],
    3: [
        {"email_id":"E007","subject":"Following up on our meeting","body":"Following up on our call last week. Our legal team has concerns about the data processing clauses in section 4.2 and 7.1 of the contract around GDPR compliance. We need this resolved before we proceed with the $2.3M annual contract. Our board meeting is in 10 days.","sender":"vp@enterpriseclient.com","timestamp":"2024-03-15 08:00:00","answer":{"priority":"critical","department":"sales","needs_response":True}},
        {"email_id":"E008","subject":"Feedback on the new dashboard","body":"The date filter resets every time I switch tabs. I end up re-selecting the same date range 20 times per session. My whole team complains about this too. Otherwise great work!","sender":"poweruser@bigclient.com","timestamp":"2024-03-15 09:45:00","answer":{"priority":"medium","department":"engineering","needs_response":True}},
        {"email_id":"E009","subject":"Notice of Audit - Data Access Logs Required","body":"Pursuant to regulation 45 CFR 164.312, we are conducting a compliance audit. We require access logs for all user data accessed between January 1 and March 1 2024. Please provide within 5 business days. Failure to comply may result in regulatory action.","sender":"auditor@regulatorybody.gov","timestamp":"2024-03-15 08:30:00","answer":{"priority":"critical","department":"engineering","needs_response":True}},
    ]
}

TASK_INSTRUCTIONS = {
    1: "EASY: Classify priority (low/medium/high/critical), route to department (sales/support/billing/engineering/hr/spam), summarize action, decide if response needed.",
    2: "MEDIUM: Emails have mixed signals. Use context to determine true urgency and correct routing.",
    3: "HARD: Deep reading required. Some emails hide critical urgency behind polite language. Consider business impact and regulatory requirements."
}

class Env:
    def __init__(self):
        self.task = 1
        self.idx = 0
        self.steps = 0
        self.total = 0.0
        self.history = []
        self.done = False

    def reset(self, task_id=1):
        self.task = task_id
        self.idx = 0
        self.steps = 0
        self.total = 0.0
        self.history = []
        self.done = False
        return self._obs()

    def step(self, action: Action):
        emails = EMAILS[self.task]
        email = emails[self.idx]
        ans = email["answer"]

        pm = {"low":0,"medium":1,"high":2,"critical":3}
        pd = abs(pm.get(action.priority,1) - pm.get(ans["priority"],1))
        p_score = max(0.0, 1.0 - pd * 0.4)

        d_score = 1.0 if action.department == ans["department"] else 0.0
        close = {("support","engineering"):0.4,("engineering","support"):0.4,("sales","billing"):0.3,("billing","sales"):0.3}
        if d_score == 0.0:
            d_score = close.get((action.department, ans["department"]), 0.0)

        r_score = 1.0 if action.needs_response == ans["needs_response"] else 0.0
        s_score = min(1.0, len(action.summary.strip()) / 100) if len(action.summary.strip()) > 20 else 0.0

        penalty = 0.0
        if ans["priority"] == "critical" and action.priority in ["low","medium"]:
            penalty = 0.3
        if ans["priority"] == "low" and action.priority == "critical":
            penalty = 0.15

        score = max(0.0, min(1.0, p_score*0.40 + d_score*0.35 + r_score*0.15 + s_score*0.10 - penalty))
        breakdown = {"priority":round(p_score,3),"department":round(d_score,3),"needs_response":round(r_score,3),"summary":round(s_score,3),"penalty":round(-penalty,3)}

        self.history.append({"email_id": email["email_id"], "score": round(score,4)})
        self.total += score
        self.steps += 1
        self.idx += 1
        self.done = self.idx >= len(emails)

        reward = {
            "score": round(score, 4),
            "breakdown": breakdown,
            "feedback": f"Expected priority='{ans['priority']}', department='{ans['department']}'" if score < 0.85 else "Excellent triage!"
        }
        return self._obs(), reward, self.done, {"total_reward": round(self.total,4), "step": self.steps}

    def _obs(self):
        emails = EMAILS[self.task]
        e = emails[min(self.idx, len(emails)-1)]
        return {"email_id":e["email_id"],"subject":e["subject"],"body":e["body"],"sender":e["sender"],"timestamp":e["timestamp"],"step_number":self.steps,"task_id":self.task,"instructions":TASK_INSTRUCTIONS[self.task]}

    def state(self):
        return {"current_task":self.task,"step_count":self.steps,"current_email_index":self.idx,"total_reward":round(self.total,4),"done":self.done,"history":self.history}

    def grade(self, task_id: int, actions: list) -> dict:
        """Programmatic grader: runs a full task and returns score 0.0-1.0"""
        self.reset(task_id)
        total = 0.0
        count = 0
        for action_dict in actions:
            if self.done:
                break
            try:
                a = Action(**action_dict)
                _, reward, _, _ = self.step(a)
                total += reward["score"]
                count += 1
            except Exception:
                count += 1
        return {"task_id": task_id, "score": round(total / count if count else 0.0, 4), "steps": count}

env = Env()

# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "env": "email-triage", "version": "1.0.0"}

@app.post("/reset")
def reset(task_id: int = 1):
    return env.reset(task_id=task_id)

@app.post("/step")
def step(action: Action):
    obs, reward, done, info = env.step(action)
    return {"observation": obs, "reward": reward, "done": done, "info": info}

@app.get("/state")
def state():
    return env.state()

@app.get("/tasks")
def tasks():
    return {"tasks":[
        {"task_id":1,"name":"Basic Email Triage","difficulty":"easy","num_emails":3,"has_grader":True},
        {"task_id":2,"name":"Ambiguous Signal Triage","difficulty":"medium","num_emails":3,"has_grader":True},
        {"task_id":3,"name":"Complex Business Email Triage","difficulty":"hard","num_emails":3,"has_grader":True},
    ]}

@app.post("/grade")
def grade(task_id: int = 1, actions: list = None):
    """Grader endpoint - scores a list of actions against the task"""
    if actions is None:
        actions = []
    result = env.grade(task_id, actions)
    return result

@app.get("/grade/{task_id}")
def grade_get(task_id: int):
    """Returns grader info for a task"""
    task_names = {1:"Basic Email Triage", 2:"Ambiguous Signal Triage", 3:"Complex Business Email Triage"}
    difficulties = {1:"easy", 2:"medium", 3:"hard"}
    if task_id not in EMAILS:
        return {"error": "task not found"}
    return {
        "task_id": task_id,
        "name": task_names[task_id],
        "difficulty": difficulties[task_id],
        "num_steps": len(EMAILS[task_id]),
        "score_range": [0.0, 1.0],
        "has_grader": True,
        "grader_type": "programmatic",
        "deterministic": True
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
