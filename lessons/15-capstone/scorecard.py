"""Self-assessment rubric, not a hiring prediction."""
import argparse
LIMITS = (30, 20, 20, 15, 10, 5)
NAMES = ("correctness", "cuda_math", "measurement", "architecture", "code", "communication")

def score(values):
    if len(values) != len(LIMITS) or any(not 0 <= v <= m for v, m in zip(values, LIMITS)):
        raise ValueError("scores must be within each rubric maximum")
    return sum(values)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, maximum in zip(NAMES, LIMITS):
        parser.add_argument(f"--{name}", type=int, required=True, help=f"0..{maximum}")
    args = parser.parse_args()
    values = [getattr(args, name) for name in NAMES]
    try:
        total = score(values)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Self-assessment: {total}/100")
    print("Review all correctness defects before progressing; this score is not a hiring guarantee.")
