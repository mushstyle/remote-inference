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
other, so one box keeps serving throughout.

1. Attach to the server's tmux session and go to the window running
   `remote-inference`. In a second window (or after step 3), update the code:

   ```bash
   cd /root/pkg/remote-inference
   source .venv/bin/activate
   git pull
   ```

2. Reinstall only if dependencies in `pyproject.toml` changed in the pull
   (`git diff HEAD@{1} -- pyproject.toml` shows nothing when they did not).
   The package is installed in editable mode, so code changes need no reinstall.

   ```bash
   uv pip install -e .
   ```

3. Optional settings go in `.env` in the repository root, one `NAME=value` per
   line; `.env.example` lists every name with its default. Edit with
   `vim .env` and change only the lines you mean to; never paste or print the
   `API_KEY` line. The file is read once when the process starts (a variable
   already set in the shell environment takes precedence over `.env`), so a
   change takes effect only after the restart below. Leaving the
   background removal switches out keeps the original output:

   - `BACKGROUND_REMOVAL_REFINE_FOREGROUND` (`false`)
   - `BACKGROUND_REMOVAL_RESIZE_MODE` (`squash`)
   - `BACKGROUND_REMOVAL_MASK_RESAMPLE` (`default`)
   - `BACKGROUND_REMOVAL_MASK_PRECISION` (`truncate8`)
   - `BACKGROUND_REMOVAL_AUTOCAST` (`true`)

   An invalid value stops the server at start-up with a message naming the
   variable.

4. Restart: in the `remote-inference` tmux window press `Ctrl-C`, wait for the
   prompt, then start it again (venv active, in `/root/pkg/remote-inference`):

   ```bash
   remote-inference
   ```

5. Check it is up. The embedding model loads before the server starts
   listening, so `/health` answers only after that; BiRefNet loads on the first
   background removal request, which is therefore slower:

   ```bash
   curl http://127.0.0.1:8000/health
   ```

   Expect `{"status":"ok"}`. Then update the other box the same way.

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
