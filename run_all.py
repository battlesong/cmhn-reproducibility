from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import verify
import cmhn
import evaluate
import verify_features
import cost
import nearwall


def main() -> None:
    verify.main()
    cmhn.main()
    evaluate.main()
    verify_features.main()
    cost.main()
    nearwall.main()


if __name__ == "__main__":
    main()
