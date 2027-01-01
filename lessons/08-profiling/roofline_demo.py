"""Arithmetic-only example, NOT a GPU benchmark."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03-math"))
from reference import roofline

if __name__ == "__main__":
    intensity, ceiling = roofline(2_000_000, 12_000_000, 20e12, 600e9)
    assert abs(intensity - 1/6) < 1e-12
    assert ceiling == 100e9
    print(f"Illustrative assumptions: {intensity:.3f} FLOP/B, roofline {ceiling/1e9:.0f} GFLOP/s")
    print("Replace assumptions with measured hardware values; not actual performance.")
