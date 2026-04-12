---
title: Email Triage OpenEnv
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
---

# Email Triage OpenEnv

A real-world email triage RL environment built on the OpenEnv framework.

## API Endpoints
- `GET /` — health check
- `POST /reset?task_id=1` — reset environment
- `POST /step` — submit action
- `GET /state` — current state
- `GET /tasks` — list tasks
