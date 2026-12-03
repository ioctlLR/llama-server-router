"""
Hand-written Pydantic mirrors of the vendored OpenAPI slices in specs/

Vendored from https://github.com/openai/openai-openapi openapi.yaml at commit
234829e2b634b8fb159df7fcddbffad204173ffd; tests/unit/test_openai_spec.py fails
when these models and specs/openai-models.yaml drift apart.

Rows carry extra="allow" on purpose: the router's report adds fields (context_length,
pricing, reasoning_effort, meta) that OpenAI's schema does not forbid. STRICT_OPENAI_MODELS
projects the public body down to the declared fields with project_public().
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class OpenAIModel(BaseModel):
    """
    One /v1/models row: the four required OpenAI fields, extras preserved
    """

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["model"]
    created: int
    owned_by: str


class ListModelsResponse(BaseModel):
    """
    The GET /v1/models body: {"object": "list", "data": [OpenAIModel, ...]}
    """

    model_config = ConfigDict(extra="allow")

    object: Literal["list"]
    data: list[OpenAIModel]


class OpenAIErrorDetail(BaseModel):
    """
    The error object of an OpenAI-style error body (specs/ Error)

    The vendored Error schema requires all four fields — param and code are
    nullable, not optional — so the mirror requires them too.
    """

    message: str
    type: str
    param: str | None
    code: str | None


class OpenAIErrorResponse(BaseModel):
    """
    The GET /v1/models/{model} 404 body (specs/ ErrorResponse)
    """

    error: OpenAIErrorDetail


PUBLIC_MODEL_FIELDS: frozenset[str] = frozenset(OpenAIModel.model_fields)


def project_public(report: dict[str, Any]) -> dict[str, Any]:
    """
    Trims every row of an internal report to the OpenAI Model fields

    Args:
        report (dict): The internal {"object": "list", "data": [...]} report

    Returns:
        dict: The same listing with each row reduced to PUBLIC_MODEL_FIELDS
    """
    return {
        "object": report.get("object", "list"),
        "data": [{key: row[key] for key in row if key in PUBLIC_MODEL_FIELDS}
                 for row in report.get("data", [])],
    }


def model_not_found(model_id: str) -> dict[str, Any]:
    """
    Builds the OpenAI-style 404 body for an unknown model id

    Args:
        model_id (str): The id that was asked for

    Returns:
        dict: An ErrorResponse body
    """
    return OpenAIErrorResponse(error=OpenAIErrorDetail(
        message=f"The model `{model_id}` does not exist",
        type="invalid_request_error",
        param="model",
        code="model_not_found",
    )).model_dump()