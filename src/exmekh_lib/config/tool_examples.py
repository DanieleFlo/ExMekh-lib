"""Native argument examples for the tools distributed with the harness."""

import json

from .default_capabilities import DEFAULT_CAPABILITIES as NAMES

_EXAMPLES: dict[str, tuple[tuple[str, dict[str, object]], ...]] = {
    NAMES.bash: (
        ("show the working directory", {"command": "pwd"}),
        (
            "start a command and keep its returned IDs",
            {"command": "python -m pytest -q", "execution_mode": "background"},
        ),
    ),
    NAMES.calculate: (
        (
            "differentiate with respect to x",
            {"operation": "differentiate", "expression": "x**3 + 2*x", "variable": "x"},
        ),
        (
            "evaluate a definite integral",
            {
                "operation": "integrate",
                "expression": "x**2",
                "lower_bound": "0",
                "upper_bound": "1",
            },
        ),
    ),
    NAMES.control_tool_execution: (
        (
            "wait using the real tool-call ID from the launch response",
            {"tool_call_id": "call_example", "action": "wait", "wait_seconds": 10},
        ),
    ),
    NAMES.date_time: (
        (
            "check the current time in Rome",
            {"operation": "now", "timezone": "Europe/Rome"},
        ),
        (
            "convert an ISO timestamp with an offset",
            {
                "operation": "convert",
                "value": "2026-01-15T12:00:00+00:00",
                "timezone": "Europe/Rome",
            },
        ),
    ),
    NAMES.delete_file: (
        (
            "delete a known disposable workspace file",
            {"paths": ["scratch/preview.txt"]},
        ),
    ),
    NAMES.edit_file: (
        (
            "replace a line after inspect and read, using the supplied ID during an interactive edit",
            {
                "edits": '<exmekh_edit path="settings.py" id="123"/>enabled = False\n<exmekh_new_text id="123"/>enabled = True\n'
            },
        ),
        (
            "remove a complete line by leaving the replacement empty",
            {
                "edits": '<exmekh_edit path="settings.py" id="123"/>obsolete = True\n<exmekh_new_text id="123"/>'
            },
        ),
    ),
    NAMES.exit_agent: (
        (
            "return a concise result to the caller",
            {"text": "The file was checked and the tests passed.", "items": []},
        ),
    ),
    NAMES.generate_image: (
        (
            "generate an original image",
            {
                "prompt": "A watercolor illustration of a red teapot on a wooden table",
                "width": 1024,
                "height": 1024,
            },
        ),
    ),
    NAMES.get_execution_history: (("review recent executions", {"limit": 5}),),
    NAMES.inspect_file: (
        ("get the read plan for a file", {"path": "src/settings.py"}),
        (
            "find a named region before reading it",
            {"path": "src/settings.py", "query": "load_settings"},
        ),
    ),
    NAMES.interact_web_page: (
        (
            "scroll a public page and inspect the resulting AST",
            {
                "url": "https://example.com/",
                "actions": [{"kind": "scroll", "delta_y": 400}],
                "output_mode": "ast",
            },
        ),
    ),
    NAMES.logic_check: (
        (
            "check whether the conclusion follows",
            {
                "variables": {"P": "Bool", "Q": "Bool"},
                "premises": [
                    {"var": "P"},
                    {"op": "implies", "left": {"var": "P"}, "right": {"var": "Q"}},
                ],
                "conclusion": {"var": "Q"},
            },
        ),
    ),
    NAMES.logic_consistency: (
        (
            "check whether two bounds are compatible",
            {
                "variables": {"x": "Int"},
                "premises": [
                    {"op": ">=", "left": {"var": "x"}, "right": {"const": 3}},
                    {"op": "<", "left": {"var": "x"}, "right": {"const": 5}},
                ],
            },
        ),
    ),
    NAMES.logic_counterexample: (
        (
            "find an integer refuting a proposed bound",
            {
                "variables": {"x": "Int"},
                "premises": [{"op": ">=", "left": {"var": "x"}, "right": {"const": 0}}],
                "conclusion": {"op": ">", "left": {"var": "x"}, "right": {"const": 0}},
            },
        ),
    ),
    NAMES.new_file: (
        (
            "create a text file in an existing directory",
            {"document": '<new-exmekh-file path="notes.txt"/>First line\n'},
        ),
        (
            "create the parent before its file",
            {
                "document": '<new-exmekh-dir path="scratch"/><new-exmekh-file path="scratch/notes.txt"/>First line\n'
            },
        ),
    ),
    NAMES.read_file: (
        (
            "read two physical lines listed in the visible inspection report",
            {"path": "src/settings.py", "start_index": 3, "end_index": 4},
        ),
        (
            "read an image attachment",
            {"path": "images/preview.png", "start_index": 0, "end_index": 0},
        ),
    ),
    NAMES.read_tool_output: (
        (
            "read an output using its real saved output ID",
            {"output_id": "saved_output_example"},
        ),
    ),
    NAMES.read_web_page: (
        (
            "read a known public page",
            {"url": "https://example.com/", "output_mode": "markdown"},
        ),
    ),
    NAMES.search_tool_name: (
        ("find the scope that offers the file editing tool", {"query": "edit-file"}),
    ),
    NAMES.search_tool_outputs: (
        (
            "find a saved test result and use the ID it returns",
            {"query": "tests passed", "tool_name": "bash", "limit": 5},
        ),
    ),
    NAMES.search_web: (
        (
            "find primary documentation",
            {"query": "Python pathlib official documentation", "max_results": 3},
        ),
    ),
}


def _argument_example(context: str, arguments: dict[str, object]) -> str:
    encoded = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return f"Example to {context} `{encoded}`"


def with_tool_examples(name: str, description: str) -> str:
    return "\n".join(
        (
            description,
            *(
                _argument_example(context, args)
                for context, args in _EXAMPLES.get(name, ())
            ),
        )
    )


def sub_agent_example(name: str) -> str:
    return _argument_example(
        "delegate a concrete task to an available child",
        {"sub_agent": name, "text": "Summarize the test failures."},
    )
