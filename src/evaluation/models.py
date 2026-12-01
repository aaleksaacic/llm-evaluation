import requests
from dataclasses import dataclass
from .config import auth_header, ngrok_baseurl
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


    def to_json(self) -> Dict:
        return {
            "parent_model"      : self.parent_model,
            "format"            : self.format,
            "family"            : self.family,
            "families"          : self.families,
            "parameter_size"    : self.parameter_size,
            "quantization_level": self.quantization_level
        }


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


    def to_json(self) -> Dict:
        return {
            "name"       : self.name,
            "model"      : self.model,
            "modified_at": self.modified_at,
            "size"       : self.size,
            "digest"     : self.digest,
            "details"    : self.details.to_json()
        }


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
    url = f"{ngrok_baseurl.rstrip('/')}/api/tags"

    response = requests.get(url, headers=auth_header)
    response.raise_for_status()

    models = response.json()["models"]
    return [OllamaModel.from_json(m) for m in models]
