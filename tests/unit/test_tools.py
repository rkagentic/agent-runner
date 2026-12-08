import pytest
from pydantic import ValidationError

from agent_runner.tools.base import invalid_input_result
from agent_runner.tools.registry import TOOLS, UnknownToolError, definitions, resolve


def test_definitions_are_sorted_streamable_and_free_of_titles() -> None:
    defs = definitions(["sql_query", "create_ticket", "describe_schema", "sql_query"])
    assert [d["name"] for d in defs] == ["create_ticket", "describe_schema", "sql_query"]
    for definition in defs:
        assert definition["eager_input_streaming"] is True
        assert "title" not in definition["input_schema"]
        assert definition["input_schema"]["additionalProperties"] is False
    ticket = defs[0]["input_schema"]
    assert "title" in ticket["properties"]  # a property called "title" is kept
    assert ticket["required"] == ["title", "body"]


def test_definitions_are_deterministic() -> None:
    assert definitions(list(TOOLS)) == definitions(list(reversed(TOOLS)))


def test_unknown_tools_are_rejected() -> None:
    with pytest.raises(UnknownToolError, match="nope"):
        resolve(["sql_query", "nope"])


def test_only_create_ticket_needs_approval() -> None:
    assert {name for name, spec in TOOLS.items() if spec.requires_approval} == {"create_ticket"}


def test_invalid_input_becomes_an_error_result() -> None:
    spec = TOOLS["create_ticket"]
    raw = {"title": "", "priority": "urgent", "extra": 1}
    with pytest.raises(ValidationError) as excinfo:
        spec.parse_input(raw)
    result = invalid_input_result(raw, excinfo.value)
    assert result.is_error
    assert "INVALID_INPUT" in result.content
    assert '"extra"' in result.content
