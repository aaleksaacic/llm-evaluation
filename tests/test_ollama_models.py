import pytest 
from unittest.mock import Mock
from src.evaluation.models import *


MODEL_DETAILS_JSON = {
    "parent_model"      : "",
    "format"            : "gguf",
    "family"            : "qwen35",
    "families"          : ["qwen35"],
    "parameter_size"    : "9B",
    "quantization_level": "Q4_K_M",
}

MODEL_JSON = {
    "name"       : "qwen3.5:9b",
    "model"      : "qwen3.5:9b",
    "modified_at": "2026-11-29T10:00:00Z",
    "size"       : 5_000_000_000,
    "digest"     : "abcdef1234567890",
    "details"    : MODEL_DETAILS_JSON,
}


def test_details_from_json():
    details = ModelDetails.from_json(MODEL_DETAILS_JSON)

    assert details.parent_model == ""
    assert details.format == "gguf"
    assert details.family == "qwen35"
    assert details.families == ["qwen35"]
    assert details.parameter_size == "9B"
    assert details.quantization_level == "Q4_K_M"


def test_model_details_to_json():
    model_details = ModelDetails.from_json(MODEL_DETAILS_JSON)
    assert model_details.to_json() == MODEL_DETAILS_JSON


def test_details_from_json_missing_field():
    invalid_data = MODEL_DETAILS_JSON.copy()
    del invalid_data["family"]

    with pytest.raises(KeyError):
        ModelDetails.from_json(invalid_data)


def test_model_from_json():
    model = OllamaModel.from_json(MODEL_JSON)

    assert model.name == "qwen3.5:9b"
    assert model.model == "qwen3.5:9b"
    assert model.modified_at == "2026-11-29T10:00:00Z"
    assert model.size == 5_000_000_000
    assert model.digest == "abcdef1234567890"
    assert isinstance(model.details, ModelDetails)


def test_model_to_json():
    model = OllamaModel.from_json(MODEL_JSON)
    assert model.to_json() == MODEL_JSON


def test_model_from_json_missing_field():
    invalid_data = MODEL_JSON.copy()
    del invalid_data["name"]

    with pytest.raises(KeyError):
        OllamaModel.from_json(invalid_data)


def test_list_models(monkeypatch: pytest.MonkeyPatch):
    mock_response = Mock()
    mock_response.json.return_value = {"models": [MODEL_JSON]}
    mock_response.raise_for_status.return_value = None

    monkeypatch.setattr(
        "src.evaluation.models.requests.get",
        Mock(return_value=mock_response)
    )
    models = list_models()

    assert len(models) == 1
    assert isinstance(models[0], OllamaModel)
    assert models[0].name == "qwen3.5:9b"


def test_list_models_empty(monkeypatch: pytest.MonkeyPatch):
    mock_response = Mock()
    mock_response.json.return_value = {"models": []}
    mock_response.raise_for_status.return_value = None

    monkeypatch.setattr(
        "src.evaluation.models.requests.get",
        Mock(return_value=mock_response)
    )
    models = list_models()

    assert models == []


def test_list_models_unauthorized(monkeypatch: pytest.MonkeyPatch):
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = requests.HTTPError(
        "401 Client Error: Unauthorized"
    )

    monkeypatch.setattr(
        "src.evaluation.models.requests.get",
        Mock(return_value=mock_response)
    )

    with pytest.raises(requests.HTTPError):
        list_models()
        