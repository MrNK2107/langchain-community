from typing import Dict, Tuple

from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
)

from langchain_community.query_constructors.deeplake import DeepLakeTranslator

DEFAULT_TRANSLATOR = DeepLakeTranslator()


def test_visit_comparison() -> None:
    comp = Comparison(comparator=Comparator.LT, attribute="foo", value=["1", "2"])
    expected = "(metadata['foo'] < 1 or metadata['foo'] < 2)"
    actual = DEFAULT_TRANSLATOR.visit_comparison(comp)
    assert expected == actual


def test_visit_comparison_escapes_quotes_in_string_values() -> None:
    comp = Comparison(
        comparator=Comparator.EQ, attribute="bar", value="baz' or '1' == '1"
    )
    expected = r"metadata['bar'] == 'baz\' or \'1\' == \'1'"
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_visit_comparison_escapes_quotes_in_attribute() -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute="ba'r", value="baz")
    expected = r"metadata['ba\'r'] == 'baz'"
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_visit_comparison_escapes_backslashes_in_string_values() -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute="bar", value="a\\b")
    expected = r"metadata['bar'] == 'a\\b'"
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_visit_operation() -> None:
    op = Operation(
        operator=Operator.AND,
        arguments=[
            Comparison(comparator=Comparator.LT, attribute="foo", value=2),
            Comparison(comparator=Comparator.EQ, attribute="bar", value="baz"),
            Comparison(comparator=Comparator.LT, attribute="abc", value=["1", "2"]),
        ],
    )
    expected = (
        "(metadata['foo'] < 2 and metadata['bar'] == 'baz' "
        "and (metadata['abc'] < 1 or metadata['abc'] < 2))"
    )
    actual = DEFAULT_TRANSLATOR.visit_operation(op)
    assert expected == actual


def test_visit_structured_query() -> None:
    query = "What is the capital of France?"
    structured_query = StructuredQuery(
        query=query,
        filter=None,
    )
    expected: Tuple[str, Dict] = (query, {})
    actual = DEFAULT_TRANSLATOR.visit_structured_query(structured_query)
    assert expected == actual

    comp = Comparison(comparator=Comparator.LT, attribute="foo", value=["1", "2"])
    structured_query = StructuredQuery(
        query=query,
        filter=comp,
    )
    expected = (
        query,
        {"tql": "SELECT * WHERE (metadata['foo'] < 1 or metadata['foo'] < 2)"},
    )
    actual = DEFAULT_TRANSLATOR.visit_structured_query(structured_query)
    assert expected == actual

    op = Operation(
        operator=Operator.AND,
        arguments=[
            Comparison(comparator=Comparator.LT, attribute="foo", value=2),
            Comparison(comparator=Comparator.EQ, attribute="bar", value="baz"),
            Comparison(comparator=Comparator.LT, attribute="abc", value=["1", "2"]),
        ],
    )
    structured_query = StructuredQuery(
        query=query,
        filter=op,
    )
    expected = (
        query,
        {
            "tql": "SELECT * WHERE "
            "(metadata['foo'] < 2 and metadata['bar'] == 'baz' and "
            "(metadata['abc'] < 1 or metadata['abc'] < 2))"
        },
    )
    actual = DEFAULT_TRANSLATOR.visit_structured_query(structured_query)
    assert expected == actual
