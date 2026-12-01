# Agent mode for jotnar-mcp

These files are the agent side of the server. The server is the output channel;
this directory is the instruction set that keeps an agent from drifting back to
Python once the prompt scrolls away.

## Install

From the repository root, into the project the agent works in:

```sh
mkdir -p .opencode
cp -r crates/jotnar-mcp/agent/skills   .opencode/
cp -r crates/jotnar-mcp/agent/agents   .opencode/
cp -r crates/jotnar-mcp/agent/commands .opencode/
```

The server must be registered as `jotnar` (see the crate README), because the
agent permissions and the skill refer to tools as `jotnar_*`.

## What is here

```text
skills/jotnar/SKILL.md        protocol, numeric model, work order
skills/jotnar/references/     mnemonics, layouts, recipes, errors,
                              certificates, claims, agreement, T2
agents/jotnar.md              Jotnar mode: no shell, no writes, jotnar_* only
agents/outside.md             general mode: no listings, no certificates
commands/jotnar.md            /jotnar <task>
commands/outside.md           /outside <task>
```

## Why the mode is rigid

The Jotnar agent cannot write files or run a shell. That is not ergonomics; it
is the mechanism. An agent asked to "use Jotnar" will drift to NumPy once the
instruction recedes, and prose cannot win that fight. The mode removes the
reachable set instead of asking for discipline.

Plumbing (building the server, running the gates) belongs to a non-Jotnar
session. Claim production belongs here. Keep that boundary explicit rather than
widening the Jotnar agent's permissions.

## The doctrine it installs

- The listing is the computation; the certificate is what lets you keep it.
- Two lanes: exact (parity) and acceptance (agreement). Never let one wear the
  other's vocabulary.
- A reverse is a canonical section of a fiber, not an inverse. `f(s(y)) = y` is
  checkable; `s(y) = x` usually is not.
- Declare the fiber before authoring: determined, free, dropped.
- A claim is a gate. `not_tested` is never a pass. An empty `does_not_prove` is
  an overclaim.
- Composition does not inherit. Certify the composition.
