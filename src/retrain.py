"""Close the MLOps loop: monitor -> (drift?) -> retrain -> register -> promote if better.

Usage:
  python -m src.retrain             # retrain only if drift is detected
  python -m src.retrain --force     # retrain regardless
  python -m src.retrain --dry-run   # show what would happen, change nothing

Steps (each is a command you can also run by hand):
  1. python -m src.monitor          exit 0 = ok, 1 = drift, 2 = not enough data
  2. dvc repro                      re-runs only the stages whose inputs changed
  3. python -m src.register_model   registers the new model; promotes it to
                                    'champion' only if it passes the gate
"""
import subprocess
import sys

MONITOR = [sys.executable, "-m", "src.monitor"]
TRAIN = ["dvc", "repro"]
REGISTER = [sys.executable, "-m", "src.register_model"]


def run(cmd: list[str], dry_run: bool = False) -> int:
    print(f"\n$ {' '.join(cmd)}")
    if dry_run:
        return 0
    return subprocess.run(cmd).returncode


def main(argv: list[str]) -> int:
    force, dry_run = "--force" in argv, "--dry-run" in argv

    # The monitor is read-only, so it always runs, even in dry-run mode
    status = run(MONITOR)
    if status == 2:
        print("\nNot enough data to judge drift. Nothing to do.")
        return 0
    if status == 0 and not force:
        print("\nNo drift. Keeping the current champion.")
        return 0
    print("\nDrift detected." if status == 1 else "\nForced retrain.")

    if run(TRAIN, dry_run) != 0:
        print("Training failed. Champion unchanged.")
        return 1
    if run(REGISTER, dry_run) != 0:
        print("Registration failed or the model was rejected by the gate.")
        return 1
    print("\nDone (dry run, nothing changed)." if dry_run else "\nRetraining loop complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
