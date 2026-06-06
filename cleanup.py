"""Cleanup helper for the Flipkart Gridlock submission pipeline.

Removes stale generated artifacts before rerunning the feature pipeline and training.
"""

from pathlib import Path

FILES_TO_REMOVE = [
    "FINAL_SUBMISSION.csv",
    "submission_code.zip",
    "pipeline.log",
    "dataset/train_features.csv",
    "dataset/test_features.csv",
]


def safe_remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        print(f"Removed: {path}")
    except PermissionError:
        print(f"Skipping locked file: {path}")
    except Exception as exc:
        print(f"Warning: failed to remove {path}: {exc}")


def main() -> None:
    root = Path(__file__).resolve().parent
    for file_name in FILES_TO_REMOVE:
        safe_remove(root / file_name)


if __name__ == "__main__":
    main()
