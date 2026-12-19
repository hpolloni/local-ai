"""Compare llama.cpp throughput and Aider Polyglot correctness."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".bench"
LOCK = ROOT / "versions.json"
TASKS = CACHE / "polyglot-benchmark"
SPEED = ["-p", "512", "-n", "128", "-r", "5"]
QUALITY = ["--threads", "1", "--tries", "2", "--edit-format", "whole",
           "--num-ctx", "8192", "--exercises-dir", "polyglot-benchmark"]
PATTERN = "*/exercises/practice/*"


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def image(versions):
    return "local-ai-polyglot:" + versions["aider"][:12]


def check_docker():
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=10)
    except FileNotFoundError:
        raise SystemExit("Docker CLI missing. Install Docker Desktop or add docker to PATH.")
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        reason = ("Docker did not respond within 10 seconds."
                  if isinstance(error, subprocess.TimeoutExpired)
                  else "Docker CLI found, but it could not reach the daemon.")
        raise SystemExit(
            f"{reason} Start Docker Desktop (on macOS: open -a Docker). "
            "Wait for 'docker info' to succeed, then retry the same command. "
            "If Docker is already running, check 'docker context ls' and DOCKER_HOST."
        )


def setup():
    check_docker()
    CACHE.mkdir(exist_ok=True)
    versions = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    for repo in ("aider", "polyglot-benchmark"):
        directory = CACHE / repo
        if not directory.exists():
            subprocess.run(["git", "clone", f"https://github.com/Aider-AI/{repo}.git",
                            directory], check=True)
        git = ["git", "-C", directory]
        if output(*git, "status", "--porcelain"):
            raise SystemExit(f"Unexpected changes in {directory}. Use a clean checkout.")
        rev = versions.setdefault(repo, output(*git, "rev-parse", "HEAD"))
        if not re.fullmatch("[a-f0-9]{40}", rev):
            raise SystemExit("Invalid commit in versions.json")
        subprocess.run([*git, "checkout", "--detach", rev], check=True)
    save(LOCK, versions)
    subprocess.run(["docker", "build", "-f", "benchmark/Dockerfile", "-t",
                    image(versions), "."], cwd=CACHE / "aider", check=True)


def weights(model):
    base = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    name, tag = model.split(":")
    manifest = base / "manifests/registry.ollama.ai/library" / name / tag
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(x["digest"] for x in layers if x["mediaType"].endswith(".model"))
    path = base / "blobs" / digest.replace(":", "-")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("llama-bench needs GGUF weights")
    return path, digest


def speed(folder, model):
    path, digest = weights(model)
    rows = json.loads(output("llama-bench", "-m", path, *SPEED, "-o", "json"))
    save(folder / "llama.json", rows)
    scores = {(r["n_prompt"], r["n_gen"]): r["avg_ts"] for r in rows}
    return dict(weights=digest, build=rows[0]["build_commit"], settings=SPEED,
                metrics={"Prompt tokens/s": scores[512, 0], "Generated tokens/s": scores[0, 128]})


def api(endpoint):
    with urlopen("http://127.0.0.1:11434/api/" + endpoint, timeout=10) as response:
        return json.load(response)


def check_setup():
    check_docker()
    if not LOCK.is_file() or not TASKS.is_dir() or not (CACHE / "aider").is_dir():
        raise SystemExit("Quality setup is missing. Run 'python3 bench.py setup' first "
                         "or use --suite speed.")
    versions = json.loads(LOCK.read_text())
    if set(versions) != {"aider", "polyglot-benchmark"}:
        raise SystemExit("Incomplete versions.json. Run 'python3 bench.py setup'.")
    for repo, rev in versions.items():
        git = ["git", "-C", CACHE / repo]
        if output(*git, "rev-parse", "HEAD") != rev or output(*git, "status", "--porcelain"):
            raise SystemExit("Checkout differs from versions.json. Check .bench and rerun setup.")
    expected = {str(p.relative_to(TASKS)) for p in TASKS.glob(PATTERN) if p.is_dir()}
    if len(expected) != 225:
        raise SystemExit(f"Expected 225 Polyglot exercises, found {len(expected)}")
    try:
        output("docker", "image", "inspect", image(versions))
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("Quality image unavailable. Run 'python3 bench.py setup' to build it.")
    return versions, expected


def quality(folder, model, versions, expected):
    installed = next((m for m in api("tags")["models"] if m["name"] == model), None)
    if not installed:
        raise SystemExit(f"Missing Ollama model {model}")
    version = api("version")
    work = folder / "work"
    work.mkdir()
    # Sort the upstream runner's randomized task list. Keep its tests and grading intact.
    launcher = """
import sys, urllib.request
from pathlib import Path
with urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=10) as r:
    r.read()
sys.path.insert(0, '/aider/benchmark')
script = Path('/aider/benchmark/benchmark.py')
source = script.read_text()
if source.count('random.shuffle(test_dnames)') != 1:
    raise SystemExit('Upstream task ordering changed. Check the benchmark driver.')
source = source.replace('random.shuffle(test_dnames)', 'test_dnames.sort()')
sys.argv[0] = str(script)
exec(compile(source, str(script), 'exec'), {'__name__': '__main__', '__file__': str(script)})
"""
    cmd = ["docker", "run", "--rm", "--init", "--add-host=host.docker.internal:host-gateway",
           "-v", f"{work}:/benchmarks", "-v", f"{TASKS}:/benchmarks/polyglot-benchmark:ro",
           "-e", "AIDER_DOCKER=1", "-e", "AIDER_BENCHMARK_DIR=/benchmarks",
           "-e", "OLLAMA_API_BASE=http://host.docker.internal:11434",
           "-e", "AIDER_ANALYTICS=false", image(versions), "python3", "-u", "-c",
           launcher, "trial", "--model", "ollama_chat/" + model, *QUALITY]
    start = time.monotonic()
    subprocess.run(cmd, check=True)
    elapsed = time.monotonic() - start
    cases = {}
    for path in work.glob("*/" + PATTERN + "/.aider.results.json"):
        if path.relative_to(work).parts[0] == TASKS.name:
            continue
        result = json.loads(path.read_text())
        key = "/".join(path.parent.parts[-4:])
        cases[key] = result.get("tests_outcomes", [])
    save(folder / "cases.json", cases)
    if set(cases) != expected or any(not x for x in cases.values()):
        raise SystemExit("Incomplete grading. Inspect work/ and cases.json before retrying.")
    first = sum(bool(x[0]) for x in cases.values())
    solved = sum(bool(x[-1]) for x in cases.values())
    n = len(cases)
    return dict(settings=QUALITY, versions=versions, ollama=version, digest=installed["digest"],
                elapsed_s=elapsed, solved=solved, total=n,
                metrics={"First pass %": first*100/n, "Final pass %": solved*100/n,
                         "Wall seconds/task": elapsed/n, "Solved/hour": solved*3600/elapsed})


def run(args):
    folder = ROOT / "results" / args.label
    report = dict(model=args.model, system=platform.platform(), label=args.label)
    if args.resume:
        summary = folder / "summary.json"
        if args.suite == "speed" or not summary.is_file() or (folder / "work").exists():
            raise SystemExit("--resume requires saved speed results and no existing quality work.")
        saved = json.loads(summary.read_text())
        if ("speed" not in saved or "quality" in saved or
                any(saved.get(k) != v for k, v in report.items()) or
                saved["speed"]["weights"] != weights(args.model)[1]):
            raise SystemExit("Cannot resume. Check the label, model, system and saved results.")
        report = saved
        args.suite = "quality"
    elif folder.exists():
        raise SystemExit("Label already exists. Use a new label or --resume after speed only.")
    prepared = check_setup() if args.suite != "speed" else ()
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
    for name, function, extra in (("speed", speed, ()), ("quality", quality, prepared)):
        if args.suite in ("both", name):
            report[name] = function(folder, args.model, *extra)
            save(folder / "summary.json", report)
            print(name, report[name]["metrics"], flush=True)


def compare(paths):
    a, b = [json.loads(p.read_text()) for p in paths]
    for label, report in zip("AB", (a, b)):
        print(label, report["label"], report["model"], report["system"])
    for suite in ("speed", "quality"):
        if suite not in a or suite not in b:
            print("Skipping", suite, "(missing results)")
            continue
        left, right = a[suite], b[suite]
        for key in ("versions", "settings", "weights", "digest", "build", "ollama"):
            if left.get(key) != right.get(key):
                print(f"Warning: {suite} {key} differs")
        print(f'{"Metric":22} {"A":>10} {"B":>10} {"B minus A":>12}')
        for key, x in left["metrics"].items():
            y = right["metrics"][key]
            print(f"{key:22} {x:10.2f} {y:10.2f} {y-x:+12.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup")
    test = commands.add_parser("run")
    test.add_argument("label")
    test.add_argument("--resume", action="store_true", help="Add quality to saved speed results")
    test.add_argument("--model", default="qwen3:8b")
    test.add_argument("--suite", choices=["speed", "quality", "both"], default="both")
    commands.add_parser("compare").add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    try:
        if args.command == "setup":
            setup()
        elif args.command == "compare":
            compare(args.paths)
        else:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label):
                parser.error("Use letters, numbers, underscores or hyphens for the label")
            if not re.fullmatch(r"[\w-][\w.-]*:[\w-][\w.-]*", args.model):
                parser.error("Use an Ollama library name:tag")
            run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
