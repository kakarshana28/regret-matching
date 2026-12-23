from pathlib import Path


def test_project_structure_exists():
    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "src" / "rm",
        root / "experiments",
        root / "proofs",
        root / "results",
        root / "docs",
    ]
    assert all(path.is_dir() for path in expected)
