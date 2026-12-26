"""Local-only JSON validation shared by OpenAI-compatible transports."""

import json

from jsonschema.validators import validator_for
from referencing import Registry


def output_validator(schema: dict):
    def external(value):
        if isinstance(value, dict):
            return any(
                (
                    key in {"$ref", "$dynamicRef", "$recursiveRef"}
                    and isinstance(item, str)
                    and not item.startswith("#")
                )
                or external(item)
                for key, item in value.items()
            )
        return isinstance(value, list) and any(external(item) for item in value)

    if external(schema):
        raise ValueError("External schema references are forbidden")
    validator = (
        validator_for(schema, default=None) if "$schema" in schema else validator_for(schema)
    )
    if validator is None:
        raise ValueError("Unknown schema dialect")
    validator.check_schema(schema)
    return validator(schema, registry=Registry())


def validate_output(data: dict, validator, defer_item_validation: str | None) -> None:
    if defer_item_validation is None:
        validator.validate(data)
        return
    for error in validator.iter_errors(data):
        path = error.absolute_path
        if len(path) < 2 or path[0] != defer_item_validation or not isinstance(path[1], int):
            raise error


def parse_object(text: str, *, allow_identical_duplicates: bool = False) -> dict:
    def reject_constant(value):
        raise ValueError("Nonfinite JSON number")

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                if allow_identical_duplicates and json.dumps(
                    result[key], sort_keys=True
                ) == json.dumps(value, sort_keys=True):
                    continue
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    data = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise TypeError("JSON object required")
    return data
