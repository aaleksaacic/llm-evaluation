import questionary
from typing import List, Dict
from ..evaluation.models import OllamaModel
from ..evaluation.evaluation import run_evaluation


STYLE = questionary.Style([
    ("qmark", "fg:#00afff bold"),
    ("question", "bold"),
    ("answer", "fg:#00ff00 bold"),
    ("pointer", "fg:#00afff bold"),
    ("highlighted", "fg:#00afff bold"),
    ("selected", "fg:#00ff00"),
])


class TerminalUI:
    def __init__(self):
        pass

    
    def _select_model(self, models: List[OllamaModel]):
        choices = [
            questionary.Choice(
                title=m.name,
                value=m
            )
            for m in models
        ]

        return questionary.select(
            "Izaberi model:",
            choices=choices,
            style=STYLE
        ).ask()


    def _select_benchmark(self, benchmarks: List[str]):
        return questionary.select(
            "Izaberi benchmark:",
            choices=benchmarks,
            style=STYLE
        ).ask()


    def _enter_parameters(self) -> Dict:
        fewshot = questionary.text(
            "Broj few-shot primjera:",
            default="0",
            validate=lambda v: (
                v.isdigit() or "Unesi nenegativan cijeli broj."
            ),
            style=STYLE
        ).ask()

        if not fewshot:
            return None 

        limit = questionary.text(
            "Broj evalucionih primjera (limit):",
            default="5",
            validate=lambda v: (
                v.isdigit() and int(v) > 0
            ) or "Limit mora biti pozitivan cijeli broj.",
            style=STYLE
        ).ask()

        if not limit:
            return None 

        return {
            "num_fewshot": int(fewshot),
            "limit": int(limit)
        }        


    def _confirm_evaluation(
        self,
        model: OllamaModel,
        benchmark: str,
        parameters: Dict
    ):
        print("\n========== KONFIGURACIJA ==========")
        print(f"Model:       {model.name}")
        print(f"Benchmark:   {benchmark}")
        print(f"Few-shot:    {parameters['num_fewshot']}")
        print(f"Limit:       {parameters['limit']}")
        print("===================================\n")

        return questionary.confirm(
            "Pokrenuti evaluaciju?",
            default=True,
            style=STYLE
        ).ask()


    def run(self, models: List[OllamaModel], benchmarks: List[str]):
        model = self._select_model(models)
        if not model:
            return 

        benchmark = self._select_benchmark(benchmarks)
        if not benchmark:
            return 

        parameters = self._enter_parameters()
        if not parameters:
            return

        confirmed = self._confirm_evaluation(model, benchmark, parameters)
        if not confirmed:
            print("Evaluacija otkazana.")
            return 

        print("\nPokretanje evaluacije...\n")
        run_evaluation(model, benchmark, parameters["num_fewshot"], parameters["limit"])
        print("\nEvaluacija završena.")
