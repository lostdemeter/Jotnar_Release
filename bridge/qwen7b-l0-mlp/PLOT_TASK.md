# Task demo — the agent draws a matplotlib plot

Status: 2026-12-04. The frozen v2 lane + fixed protocol + `plot` tool completed
a real artifact task, no fallback.

## Goal

> Use the plot tool to create a line plot of y = x**2 for x from 0 to 10 with
> 11 points. Save it as x_squared. Then explain what the plot shows in one
> sentence.

## Run

```
[plan] ["Use the plot tool to create a line plot of y = x**2 ...",
        "explain what the plot shows in one sentence."]
[plan split] added the 'then' clause

[agent 1/3] current: Use the plot tool to create ...
planner: {"action":"tool","tool":{"name":"plot","arguments":{
  "kind":"line","expr":"x**2","x_min":0,"x_max":10,"steps":11,
  "name":"x_squared"}}}
tool plot(...) -> {"ok":true,"path":"/tmp/.../x_squared.png",
                   "kind":"line","points":11,
                   "x_range":[0.0,10.0],"y_range":[0.0,100.0]}

[agent 2/3] current: explain what the plot shows in one sentence.
planner: {"action":"next","instruction":"Explain what the plot shows in one sentence."}
The plot shows a parabolic curve representing y = x^2 for x ranging from 0 to
10, with 11 points, illustrating the quadratic relationship between x and y.

[cycle summary] created the plot and saved it as x_squared
[agent stopped: no next goal]
```

Artifact: `/tmp/opencode/jobs/agent_plots/20261204T054823_x_squared.png`
(7×4.5 in, 120 dpi, 11 points, y = 0…100).

## Notes

- `plot` is a safe tool: either a restricted expression (`x`, `pi`, `e`,
  arithmetic, `sin/cos/tan/exp/log/sqrt/abs`) or explicit `x`/`y` arrays.
  It writes only under `QWEN_PLOT_DIR` (default
  `/tmp/opencode/jobs/agent_plots`).
- The plan split guard is deterministic: if the goal contains a `then` clause
  and the model's plan is one item, the clause is appended as a second
  subgoal. Without it, the model stopped after creating the plot and skipped
  the explanation.
- The plot path and result are in the cycle transcript, so the explanation is
  grounded in the actual tool result.
