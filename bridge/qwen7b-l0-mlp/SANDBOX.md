# Sandbox — bubblewrap

Status: 2026-12-04. `workspace_run` now executes Python inside a **bubblewrap**
sandbox by default. This is the isolation layer the workspace needed.

## Policy

| item | setting |
|---|---|
| namespaces | `--unshare-all` (user, pid, net, ipc, uts, cgroup) |
| capabilities | `--cap-drop ALL` |
| environment | `--clearenv`, minimal `PATH`, `HOME=/workspace` |
| system | `/usr`, `/lib`, `/lib64`, `/bin`, `/sbin` read-only |
| packages | `~/.local` read-only; `PYTHONPATH` to its `site-packages` |
| runtime files | `/etc/ld.so.cache`, `/etc/fonts` read-only |
| workspace | **read-write**, bind-mounted at `/workspace` |
| temp | tmpfs at `/tmp` |
| proc/dev | private `/proc`, minimal `/dev` |
| network | **none** |
| limits | CPU, 2 GB address space, 64 MB file, 256 fds |
| timeout | 10 s default, max 60 s |
| output | 20k chars stdout/stderr |

`workspace_run` fails closed if `bwrap` is missing. `QWEN_SANDBOX=auto` uses it
when available; `QWEN_SANDBOX=off` is the unsandboxed debug path and reports
`"sandbox": "off"`.

## Stdlib import allowlist

`workspace_run` parses the program with `ast` and rejects imports outside the
**Python standard library** before executing:

- allowed: `sys.stdlib_module_names` plus workspace-local modules
  (`util.py`, `pkg/__init__.py`);
- rejected: `pandas`, `numpy`, and other third-party packages, with
  `{"ok": false, "import_error": true, "hint": "Use only the standard library"}`;
- `template_run` is trusted and bypasses the gate (fixed templates may use
  matplotlib);
- dynamic imports (`importlib`, `__import__`) are **not** caught by the AST
  gate. This is a policy preflight, not a security boundary.

## Host-side tools

`say` (text-to-speech) is **not** sandboxed: it runs Piper on the host, writes
a WAV inside the workspace, and may play it through PulseAudio/ALSA. It does
not use `workspace_run`, so the sandbox's network/device isolation does not
apply to it. Disable it with `QWEN_TTS=0`. See `TTS.md`.

## Command shape

```bash
bwrap --die-with-parent --new-session --unshare-all --clearenv --cap-drop ALL \
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 \
  --ro-bind /bin /bin --ro-bind /sbin /sbin \
  --ro-bind ~/.local ~/.local \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache \
  --ro-bind /etc/fonts /etc/fonts \
  --tmpfs /tmp --proc /proc --dev /dev \
  --bind <workspace> /workspace --chdir /workspace \
  --setenv HOME /workspace --setenv PATH /usr/bin:/bin \
  --setenv PYTHONPATH ~/.local/lib/python3.12/site-packages \
  -- python3 -s <script-or--c>
```

`-s` disables user site-packages; the explicit `PYTHONPATH` is what makes
numpy/matplotlib available without opening the host environment.

## Verified

| check | result |
|---|---|
| cwd | `/workspace` |
| numpy / matplotlib | **2.5.3 / 3.11.2 import** |
| network | **blocked** (`OSError`) |
| `/etc/passwd` | **blocked** (`FileNotFoundError`) |
| host write | `x.txt` appears in the workspace |
| full task suite | **8/8** |

## Caveats

- `~/.local` is read-only bound so numpy/matplotlib work. It exposes the user's
  installed packages (code, not the rest of `$HOME`). A production deployment
  should use a dedicated venv instead.
- No GPU devices are bound; CUDA/torch scripts are not expected to work inside.
- `/etc/ld.so.cache` and `/etc/fonts` are bound for the dynamic loader and
  matplotlib fonts.
- This is a per-task isolation layer, **not a multi-tenant security boundary**.
  It does not defend against kernel exploits; keep untrusted input out.
- Resource limits are backstops; the wall-clock timeout is the primary bound.

## Artifacts

- `agent_protocol.py` — `_bwrap_cmd`, `_rlimits`, sandboxed `_workspace_run`.
- `prompt_loop.py` — `--sandbox {bwrap,auto,off}`.
- `agent_tasks.py` — runs the suite with `QWEN_SANDBOX=bwrap`.
