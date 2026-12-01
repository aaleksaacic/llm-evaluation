from src.evaluation.models import list_models
from src.evaluation.evaluation import list_benchmarks
from src.cli.terminal import TerminalUI


if __name__ == "__main__":
    models = list_models()
    benchmarks = list_benchmarks()

    ui = TerminalUI()
    ui.run(models, benchmarks)
    