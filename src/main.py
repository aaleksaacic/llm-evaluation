from src.evaluation.models import list_models
from src.cli.terminal import TerminalUI


if __name__ == "__main__":
    models = list_models()
    benchmarks = ["gsm8k", "drop", "triviaqa"]

    ui = TerminalUI()
    ui.run(models, benchmarks)
    