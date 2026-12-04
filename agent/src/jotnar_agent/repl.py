"""Terminal REPL for the packaged agent."""
import json
import os

from . import doctor, runtime
from .loop import run_agent
from .protocol import call_tool, tool_specs

HELP = """commands:
  /help                 this help
  /quit                 exit
  /doctor               backend/model/audio report
  /backend              torch/backend/GPU detail
  /tools                tool schemas
  /say [--play] TEXT    synthesize speech (silent unless --play)
  /transcribe PATH      transcribe an audio file (faster-whisper)
  /audio [HOST]         list sinks/sources/cards
  /workspace [PATH]     show or set the workspace
  /memory               show the memory path
  /reset                clear workspace/memory for the next turn
plain text               run one agent cycle for that goal
"""


def _pj(x):
    print(json.dumps(x, ensure_ascii=False, indent=1))


def repl(model, tok, W, bias, cfg, no_model=False):
    try:
        import readline  # noqa: F401  (history/editing)
    except Exception:
        pass

    print("jotnar-agent repl. /help for commands.")
    print(f"tools: {', '.join(cfg.tools)}")
    while True:
        try:
            line = input("jotnar> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line[1:].partition(" ")
            cmd = cmd.lower()
            rest = rest.strip()
            if cmd in ("quit", "exit"):
                break
            if cmd == "help":
                print(HELP)
            elif cmd == "doctor":
                doctor.render(doctor.report())
            elif cmd == "backend":
                _pj(runtime.detect_torch())
            elif cmd == "tools":
                _pj(tool_specs(cfg.tools))
            elif cmd == "audio":
                _pj(call_tool("audio_devices", {"host": rest} if rest else {}))
            elif cmd == "say":
                play = False
                if rest.startswith("--play "):
                    play, rest = True, rest[7:].strip()
                if not rest:
                    print("usage: /say [--play] TEXT")
                    continue
                _pj(call_tool("say", {"text": rest, "play": play}))
            elif cmd == "transcribe":
                if not rest:
                    print("usage: /transcribe PATH")
                    continue
                _pj(call_tool("transcribe", {"path": rest}))
            elif cmd == "workspace":
                if rest:
                    cfg.workspace = os.path.abspath(os.path.expanduser(rest))
                print("workspace:", cfg.workspace or "(per-run default)")
            elif cmd == "memory":
                print("memory:", cfg.memory or "(per-run default)")
            elif cmd == "reset":
                cfg.workspace, cfg.memory = "", ""
                print("reset")
            else:
                print(f"unknown command: {cmd}; /help")
            continue

        if no_model:
            print("model not loaded (--no-model); use commands or restart")
            continue

        cfg.goal = line
        try:
            res = run_agent(model, tok, W, bias, cfg)
            print("\n[summary]", res.get("summary") or res.get("reason"))
        except KeyboardInterrupt:
            print("\n[turn stopped]")
        except Exception as e:
            print(f"[error] {type(e).__name__}: {e}")
    return 0
