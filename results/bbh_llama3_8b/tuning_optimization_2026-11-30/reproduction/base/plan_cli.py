"""Display the predeclared endpoint counts without loading a model."""
from collections import Counter
import sys
from design import build_jobs

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = build_jobs(stage)
    assert len({job["id"] for job in jobs}) == len(jobs)
    for name, count in Counter(job["stage"] for job in jobs).items():
        print(f"{name:12} {count:4} endpoints")
    print(f"Total {len(jobs)}. Three repeated demo draws per task. Score each task separately.")
