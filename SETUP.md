# Setup

## Prerequisites

- Linux with GPU support
- Python 3.11

## Installation

```bash
apt-get install -y vim libgl1-mesa-glx
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

## Clone and Install

```bash
mkdir -p ~/pkg
cd ~/pkg
git clone git@github.com:mushstyle/remote-inference.git
cd remote-inference
uv venv --python=3.11
source .venv/bin/activate
uv pip install -e .
```

## Configure

Set the API key (get the key from your infrastructure team or secrets manager):

```bash
./set-api-key.sh <YOUR_API_KEY>
```

Production runs with edge colour clean-up switched on. A new production server
needs the same line in `.env`, or its output will differ from the others (the
code default when the line is absent is `false`):

```bash
grep -q '^BACKGROUND_REMOVAL_REFINE_FOREGROUND=' .env || printf 'BACKGROUND_REMOVAL_REFINE_FOREGROUND=true\n' >> .env
```

## Run

```bash
remote-inference
```

The service listens on port 8000 by default.

## Health Check

```bash
curl http://localhost:8000/health
```

## Updating a running server

Update one GPU box at a time and confirm it is healthy before starting the
other, so one box keeps serving throughout. Behind a load balancer with active
health checks, stopping a box takes it out of rotation and the other box
carries the traffic until it is healthy again.

### How the production boxes run the service

The production GPU boxes have `/root/start-remote-inference.sh`, run at
container start by `/etc/rc.local`. It starts the service in a detached tmux
session named `remote-inference` that runs the process directly (fixed
environment, output appended to `/root/pkg/remote-inference/logs/service.log`).
It does nothing if the service is already running or port 8000 is in use.

Because the process is the session's command, stopping it ends the tmux
session: there is no shell left to type a start command into. Start it again
with the script. Start-up errors, and the line `Background removal settings: …`
printed on the first background removal request, are in `logs/service.log`,
not in a tmux pane.

On a box without the script, the service runs in a tmux window with a shell
behind it; the steps below note the difference.

### Steps

1. Stop the service:

   ```bash
   tmux send-keys -t remote-inference:0 C-c
   ```

   With the start script this ends the `remote-inference` session. Without it,
   press `Ctrl-C` in the window running `remote-inference` and wait for the
   prompt. Either way, check the process is gone:
   `pgrep -af /root/pkg/remote-inference/.venv/bin/remote-inference` prints
   nothing.

2. Update the code, in an ordinary shell on the box:

   ```bash
   cd /root/pkg/remote-inference
   git rev-parse HEAD        # note it, for rollback
   git pull --ff-only
   ```

3. Reinstall only if dependencies in `pyproject.toml` changed in the pull
   (`git diff HEAD@{1} -- pyproject.toml` shows nothing when they did not).
   The package is installed in editable mode, so code changes need no reinstall.

   ```bash
   source $HOME/.local/bin/env
   source .venv/bin/activate
   uv pip install -e .
   ```

4. Optional settings go in `.env` in the repository root, one `NAME=value` per
   line; `.env.example` lists every name. Keep a copy first
   (`cp -p .env .env.bak-<label>`), then change only the lines you mean to;
   never paste or print the `API_KEY` line. The file is read once when the
   process starts (a variable already set in the shell environment takes
   precedence over `.env`), so a change takes effect only after the restart
   below. The background removal switches and their code defaults (used when
   the line is absent, which keeps the original output):

   - `BACKGROUND_REMOVAL_REFINE_FOREGROUND` (`false`)
   - `BACKGROUND_REMOVAL_RESIZE_MODE` (`squash`)
   - `BACKGROUND_REMOVAL_MASK_RESAMPLE` (`default`)
   - `BACKGROUND_REMOVAL_MASK_PRECISION` (`truncate8`)
   - `BACKGROUND_REMOVAL_AUTOCAST` (`true`)

   Production runs with `BACKGROUND_REMOVAL_REFINE_FOREGROUND=true` and the
   other four unset. An invalid value stops the server at start-up with a
   message naming the variable.

5. Start it again:

   ```bash
   /root/start-remote-inference.sh
   ```

   On a box without the script, in the tmux window (venv active, in
   `/root/pkg/remote-inference`), run `remote-inference`.

6. Check it is up. The embedding model loads before the server starts
   listening, so `/health` answers only after that (about one to two minutes;
   connection refused until then is expected):

   ```bash
   curl http://127.0.0.1:8000/health
   ```

   Expect `{"status":"ok"}`. If it does not come up, read
   `tail -n 50 /root/pkg/remote-inference/logs/service.log` (or the tmux pane
   on a box without the script).

7. Send one real background removal request on the box. BiRefNet loads on the
   first background removal request, which is therefore slower. Serve the test
   image from the box itself, bound to `127.0.0.1`, because some public image
   hosts refuse the server's fetch. Copy any product photo to
   `/tmp/ri-test/test.jpg` first, then run this in one shell (the API key is
   read from `.env` without printing it):

   ```bash
   cd /root/pkg/remote-inference
   .venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory /tmp/ri-test >/dev/null 2>&1 &
   HTTP_PID=$!
   API_KEY="$(grep '^API_KEY=' .env | cut -d= -f2-)"
   curl -s -o /tmp/ri-test/out.png -w '%{http_code} %{content_type}\n' \
     -X POST http://127.0.0.1:8000/api/v1/remove-background \
     -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
     -d '{"image_url":"http://127.0.0.1:8765/test.jpg"}'
   unset API_KEY
   .venv/bin/python -c "from PIL import Image; im = Image.open('/tmp/ri-test/out.png'); print(im.format, im.mode, im.size)"
   grep -E 'Background removal settings|Foreground refinement time' logs/service.log | tail -n 3
   kill "$HTTP_PID"
   ```

   Expect `200 image/png`, then `PNG RGBA (…)`. With
   `BACKGROUND_REMOVAL_REFINE_FOREGROUND=true` the settings line shows
   `refine_foreground=True` and a `Foreground refinement time` line follows
   each request.

   Then update the other box the same way.

Rollback: stop the service as in step 1, then either `git checkout <noted sha>`
(reinstall if `pyproject.toml` differs) or restore the `.env` copy
(`cp -p .env.bak-<label> .env`), start it again as in step 5, and repeat the
checks.

## SSH Access

The following public keys should be added to `~/.ssh/authorized_keys` on each GPU instance to allow SSH access from authorized machines:

```
# tim local
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIE96qyv1tYzb0/CsmLPDJ46JK9qC3huXPptALFYVRIQQ blah@blahs-MacBook-Air.local

# will local
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIzOqRsrojm2IH1U4b47MQcDfg77FLUuQFZcjB9+Kkg/ williamgalebach@Williams-MacBook-Air-2022.local

# dev server
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILgHZV60fAwYkr1k0doJwfIxToVNwNUr1Pv2CBCfE+0H tim@development-server
```

To add these keys on a GPU instance:

```bash
mkdir -p ~/.ssh
cat >> ~/.ssh/authorized_keys << 'KEYS'
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIE96qyv1tYzb0/CsmLPDJ46JK9qC3huXPptALFYVRIQQ blah@blahs-MacBook-Air.local
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIzOqRsrojm2IH1U4b47MQcDfg77FLUuQFZcjB9+Kkg/ williamgalebach@Williams-MacBook-Air-2022.local
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILgHZV60fAwYkr1k0doJwfIxToVNwNUr1Pv2CBCfE+0H tim@development-server
KEYS
chmod 600 ~/.ssh/authorized_keys
```
