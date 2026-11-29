import base64
import requests
from dataclasses import dataclass
from ..config.config import cfg
from typing import List, Dict


@dataclass 
class ModelDetails:
    parent_model      : str 
    format            : str 
    family            : str 
    families          : List[str]
    parameter_size    : str
    quantization_level: str 


    @staticmethod
    def from_json(json: Dict) -> "ModelDetails":
        return ModelDetails(
            parent_model=json["parent_model"],
            format=json["format"],
            family=json["family"],
            families=json["families"],
            parameter_size=json["parameter_size"],
            quantization_level=json["quantization_level"],
        )


    def __str__(self) -> str:
        return (
            f"Parent model:       {self.parent_model}\n" 
            f"Format:             {self.format}\n" 
            f"Family:             {self.family}\n" 
            f"Families:           {', '.join(self.families)}\n" 
            f"Parameter size:     {self.parameter_size}\n" 
            f"Quantization level: {self.quantization_level}\n" 
        )


@dataclass
class OllamaModel:
    name       : str 
    model      : str 
    modified_at: str 
    size       : int 
    digest     : str
    details    : ModelDetails


    @staticmethod
    def from_json(json: Dict) -> "OllamaModel":
        return OllamaModel(
            name=json["name"],
            model=json["model"],
            modified_at=json["modified_at"],
            size=json["size"],
            digest=json["digest"],
            details=ModelDetails.from_json(json["details"])
        ) 


    def __str__(self) -> str:
        size_gb = self.size / (1024 ** 3)

        return (
            f"Name:     {self.name}\n"
            f"Model:    {self.model}\n"
            f"Modified: {self.modified_at}\n"
            f"Size:     {size_gb:.2f} GB\n"
            f"Digest:   {self.digest[:12]}...\n"
            f"\nDetails:\n"
            f"{self.details}"
        )


def list_models() -> List[OllamaModel]:
    url = f"{cfg.base_url}/api/tags"
    credentials = base64.b64encode(
        f"{cfg.username}:{cfg.password}".encode()
    ).decode()

    headers = {"Authorization": f"Basic {credentials}"}
    response = requests.get(url, headers=headers)
    status_code = response.status_code
    response.raise_for_status()

    print(f"Status code: {status_code}")

    models = response.json()["models"]
    return [OllamaModel.from_json(m) for m in models]
