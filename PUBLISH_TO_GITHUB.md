# Publish this prepared project to a **new, private** GitHub repository

This archive contains the working tree but not a remote GitHub repository. Its owner should choose the visibility. **Private is the default** because this contains an unreviewed CSCI 513 project draft and preliminary research results. No open-source license has been granted.

## Option A: GitHub CLI (on your own machine)

Install Git and GitHub CLI (`gh`), authenticate once with `gh auth login`, then from this extracted folder:

```bash
git init -b main
git add .
git commit -m "Initial CTM / hybrid CPS / RL / Bellman research prototype"
gh repo create hcheng85/traffic-signal-cps --private --source=. --remote=origin --push
```

**Do not run these commands if `hcheng85/traffic-signal-cps` already exists.** In that case use option B.

## Option B: Create the empty repository in the browser

1. Go to https://github.com/new while signed into the intended account.
2. Repository name: `traffic-signal-cps` (or another unused name).
3. Select **Private**. Do **not** initialize with README, .gitignore, or license.
4. Create repository, then run in the extracted project directory:

```bash
git init -b main
git add .
git commit -m "Initial CTM / hybrid CPS / RL / Bellman research prototype"
git remote add origin git@github.com:hcheng85/traffic-signal-cps.git
git push -u origin main
```

If your GitHub configuration uses HTTPS instead of SSH, use `https://github.com/hcheng85/traffic-signal-cps.git` for the remote.

## Immediately after cloning on a different machine / agent

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
make smoke   # or use the equivalent run_experiments.py command in AGENTS.md
```

Read `AGENTS.md` for reproducibility requirements, methods, limitations, and subsequent experiments. The recorded reference results and trained checkpoint are already in `outputs/final/`; do not overwrite them when experimenting.
