# Local coding benchmark

Run all commands from this folder. The default is the local Ollama library model `qwen3:8b`. Use Python 3.9+, Git, Docker Desktop, Ollama and llama.cpp. The script uses only Python's standard library on the host.

## Prepare once

On macOS, install llama.cpp if needed and check that Docker and Ollama are running.

```sh
brew install llama.cpp
ollama list
```

Pull the model with `ollama pull qwen3:8b` only if missing. Check free space before setup. The Docker build installs six language toolchains and can use many GB. The speed test alone needs neither Docker nor setup.

```sh
python3 bench.py setup
```

Setup and runs that include quality check the Docker daemon with a 10-second timeout before starting work. If the daemon is unavailable on macOS, run `open -a Docker`. Once `docker info` succeeds, retry the failed command. Setup reuses existing checkouts and versions.json.

Setup clones [Aider](https://github.com/Aider-AI/aider/tree/main/benchmark) and [Polyglot](https://github.com/Aider-AI/polyglot-benchmark) into .bench, records both Git commits in versions.json and builds Aider's Docker image. **Copy bench.py and versions.json to the other machine before running setup there.** Use the same Ollama and llama.cpp releases. The lock pins the source trees only. Docker base images, package dependencies and model sampling can still vary.

## Run when ready

Close competing workloads and use comparable power settings. For raw speed, unload any idle model consuming GPU memory first. Each label creates a fresh directory and cannot overwrite an existing run.

```sh
python3 bench.py run m4 --model qwen3:8b
```

On the other setup use a different label.

```sh
python3 bench.py run other --model qwen3:8b
```

If speed finished and quality never started, keep the same label and model. Run
`python3 bench.py setup` if versions.json or the Docker image is missing, then
`python3 bench.py run m4 --model qwen3:8b --resume`. This adds quality to the
existing summary without repeating speed. If a work directory already exists,
use a fresh label for a new run.

To run only one part, use a new label and select the suite.

```sh
python3 bench.py run speed1 --suite speed
python3 bench.py run code1 --suite quality
```

- **Speed** uses [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) directly on the model's local GGUF blob. It measures 512-token prompt processing and 128-token generation separately, five repetitions each. This excludes Ollama API latency. Set OLLAMA_MODELS if your local model directory differs from ~/.ollama/models. Only standard library name:tag manifests with a single GGUF model are intended.
- **Quality** runs all 225 [Aider Polyglot](https://aider.chat/docs/leaderboards/) exercises in sorted order, one worker, whole-file edits, 8192 context setting and up to two attempts. Allow hours. The container must reach the local Ollama server via host.docker.internal on port 11434. Generated code runs inside a networked Docker container with write access to the run's work folder. Use an isolated machine or VM for untrusted workloads. No API keys are passed. Inspect test failures and timeouts before attributing failures to the model.
- **Results** include raw llama.json, individual test outcomes in cases.json, Aider work files, and summary.json. The summary updates after each completed suite. An interrupted run may contain only speed results. Retry with a fresh label. Keep work files private as they can include prompts and responses.

## Compare

Bring the other summary back to the first machine as other.json.

```sh
python3 bench.py compare results/m4/summary.json other.json
```

Positive differences favor B except for wall seconds per task. Pass-rate changes are percentage points. First pass counts tasks solved immediately. Final pass includes successful retries. Solved per hour divides final successes by total elapsed hours for the quality container, including startup, inference, compilation, testing and retries. It excludes setup and the speed test. Test success measures functional correctness, not readability or maintainability.

For hardware comparisons use identical model weights and settings. To compare whole setups, change --model and keep both test workloads fixed. Treat version or model warnings as potential explanations for differences. Repeat close comparisons with fresh labels.
