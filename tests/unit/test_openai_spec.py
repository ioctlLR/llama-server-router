"""
Keeps src/openai_spec.py in lockstep with the vendored specs/openai-models.yaml

A change to the vendored Model object (a new required field, a retyped one)
fails this file until the hand-written mirror catches up, which is the whole
point of vendoring the slice.
"""

from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest
import yaml
from pydantic import BaseModel

from openai_spec import (
    ListModelsResponse,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
    OpenAIModel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_TEXT = (REPO_ROOT / "specs" / "openai-models.yaml").read_text()
SCHEMAS = yaml.safe_load(SPEC_TEXT)["components"]["schemas"]

TYPE_FOR = {"string": str, "integer": int, "number": float, "boolean": bool,
            "array": list, "object": dict, "null": type(None)}

MIRRORS = [
    ("Model", OpenAIModel),
    ("ListModelsResponse", ListModelsResponse),
    ("Error", OpenAIErrorDetail),
    ("ErrorResponse", OpenAIErrorResponse),
]


@pytest.mark.parametrize("schema_name,model", MIRRORS)
def test_required_fields_match_spec(schema_name: str, model: type[BaseModel]) -> None:
    """The mirror requires exactly the fields the vendored schema requires"""
    required = set(SCHEMAS[schema_name]["required"])
    mirrored = {name for name, field in model.model_fields.items() if field.is_required()}
    assert required == mirrored, schema_name


@pytest.mark.parametrize("schema_name,model", MIRRORS)
def test_property_types_match_spec(schema_name: str, model: type[BaseModel]) -> None:
    """Every mirrored field's annotation agrees with the vendored property type"""
    for name, prop in SCHEMAS[schema_name]["properties"].items():
        if name not in model.model_fields:
            continue  # optional spec fields the mirror leaves to extras
        annotation = model.model_fields[name].annotation
        if "enum" in prop:
            spec_values = tuple(v for v in prop["enum"] if v is not None)
            nullable = any(v is None for v in prop["enum"])
            if get_origin(annotation) is Literal:
                values = list(get_args(annotation))
                nullable_mirror = False
            else:
                values = [v for a in get_args(annotation) if get_origin(a) is Literal
                          for v in get_args(a)]
                nullable_mirror = type(None) in get_args(annotation)
            assert tuple(values) == spec_values, f"{schema_name}.{name}"
            assert nullable == nullable_mirror, f"{schema_name}.{name}"
        elif "$ref" in prop:
            assert isinstance(annotation, type) and issubclass(annotation, BaseModel), name
        elif "anyOf" in prop:
            spec_types = {TYPE_FOR[p["type"]] for p in prop["anyOf"] if "type" in p}
            assert spec_types <= set(get_args(annotation)), f"{schema_name}.{name}"
        elif prop.get("nullable"):
            assert get_origin(annotation) is not None, f"{schema_name}.{name}"
            assert TYPE_FOR[prop["type"]] in get_args(annotation), f"{schema_name}.{name}"
            assert type(None) in get_args(annotation), f"{schema_name}.{name}"
        else:
            origin = get_origin(annotation) or annotation
            assert origin is TYPE_FOR[prop["type"]], f"{schema_name}.{name}"


def test_spec_carries_provenance() -> None:
    """The vendored slice names its upstream commit, so an update is traceable"""
    assert "openai/openai-openapi" in SPEC_TEXT
    for line in SPEC_TEXT.splitlines():
        if line.startswith("# Commit:"):
            commit = line.split()[2]
            assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
            return
    pytest.fail("specs/openai-models.yaml names no upstream commit")


def test_listing_route_declares_the_response_model() -> None:
    """GET /v1/models is validated by ListModelsResponse, not just documented"""
    import api

    route = next(r for r in api.app.routes
                 if getattr(r, "path", None) == "/v1/models"
                 and "GET" in (getattr(r, "methods", None) or set()))
    assert route.response_model is ListModelsResponse


def test_single_model_route_declares_the_response_model() -> None:
    """GET /v1/models/{model} is validated by OpenAIModel"""
    import api

    route = next(r for r in api.app.routes
                 if getattr(r, "path", None) == "/v1/models/{model_id}"
                 and "GET" in (getattr(r, "methods", None) or set()))
    assert route.response_model is OpenAIModel