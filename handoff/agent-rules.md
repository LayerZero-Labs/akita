# Rules for agents on this machine (read fully before starting)

- Machine: 4 cores, 15 GB RAM, about 50 GB free disk, shared with other agents. MEMORY is the binding limit.
- Cargo: ALWAYS through the wrapper `/home/user/targets/bin/acargo` with a PRIVATE target directory:
  `CARGO_TARGET_DIR=/home/user/targets/<your-name> /home/user/targets/bin/acargo <cargo args> -j 2`.
  It allows two light builds machine-wide and runs heavy builds alone. Pass `--heavy` as its first argument for
  anything that compiles test binaries of `akita-cpu-backend`, `akita-prover` or `akita-pcs`
  (`acargo --heavy test -p akita-pcs --test integration ...`). Never use `/home/user/akita/target`.
  Never kill processes you did not start. `cargo nextest` is not installed.
- Prefer CI for heavy tests: draft PRs carry the `run-full-tests` label, which runs the workspace test pass
  (including `golden_proof_digests`) on a large GitHub runner. Read results with
  `gh api "repos/LayerZero-Labs/akita/commits/<sha>/check-runs?per_page=100"` and the job logs via
  `gh api repos/LayerZero-Labs/akita/actions/jobs/<job_id>/logs`. Only `gh api` REST works.
- When you finish: delete your target directory unless your brief says to keep it.
- Git: work only in your own worktree; never use bare `git stash`. Commit trailers, exactly:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_014QLEQRJLHauGrR8xoW7WWF`. No model names elsewhere.
- Repository rules: `/home/user/akita/AGENTS.md`, `CONTRIBUTING.md`, `docs/branches.md`.
- The extension is called the "projected L2 norm check"; tracking issue #538. Naming table: top of
  `/tmp/claude-0/s/069108245065/scratchpad/research/21-architecture.md`.
- Never put the project owner's name or email into anything sent to an outside service.
