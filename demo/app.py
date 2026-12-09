from pathlib import Path

from spectrum.demo import build_app, launch

app = build_app(Path(__file__).resolve().parents[1] / "results" / "figures")

if __name__ == "__main__":
    launch(app)
