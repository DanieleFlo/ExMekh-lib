import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from exmekh_lib.config.capabilities import CAPABILITY_FORMAT
from exmekh_lib.config.cli import CliPresentation, CliSettings
from exmekh_lib.config.provider import ProviderSettings
from exmekh_lib.core.agents.deep_agent import (
    DeepAgentEvent,
    DeepAgentEventHandler,
    DeepAgentExecutionEvent,
    DeepAgentStreamEvent,
)
from exmekh_lib.core.agents.deep_agent.deep_agent import DeepAgent
from exmekh_lib.core.agents.node import Node
from exmekh_lib.core.models.provider_stream_event import ProviderStreamEventType
from exmekh_lib.providers.local import LocalProvider

load_dotenv()
logger = logging.getLogger(__name__)


def _build_root_node(settings: CliSettings) -> Node:
    capabilities_paths = [Path(__file__).parent / CAPABILITY_FORMAT.root_folder]
    children = []
    if settings.child_hds:
        children.append(
            Node(
                capabilities_paths=capabilities_paths,
                name_hds=settings.child_hds,
                agent_context_id=f"{settings.root_hds}/{settings.child_hds}",
            )
        )
    return Node(
        capabilities_paths=capabilities_paths,
        name_hds=settings.root_hds,
        children=children,
    )


class StreamPrinter(DeepAgentEventHandler):
    def __init__(self, presentation: CliPresentation | None = None) -> None:
        self._presentation = presentation or CliPresentation()
        self._current_section: ProviderStreamEventType | None = None

    def handle(self, event: DeepAgentEvent) -> None:
        if isinstance(event, DeepAgentStreamEvent):
            self._handle_stream_event(event)
        elif isinstance(event, DeepAgentExecutionEvent):
            self._handle_execution_event(event)

    def _handle_execution_event(self, event: DeepAgentExecutionEvent) -> None:
        self._current_section = None
        print(
            f"\n{event.type}: {event.tool_name} "
            f"(depth={event.depth}, path={event.skill_path})"
        )

    def _handle_stream_event(self, event: DeepAgentStreamEvent) -> None:
        provider_event = event.provider_event
        if provider_event.type is ProviderStreamEventType.START:
            self._current_section = None
            return
        if provider_event.type is ProviderStreamEventType.END:
            if self._current_section is not None:
                print()
            self._current_section = None
            return
        if (
            provider_event.type
            not in {
                ProviderStreamEventType.REASONING,
                ProviderStreamEventType.RESPONSE,
            }
            or provider_event.content is None
        ):
            return

        if provider_event.type is not self._current_section:
            label = (
                self._presentation.thinking_label
                if provider_event.type is ProviderStreamEventType.REASONING
                else self._presentation.response_stream_label
            )
            self._print_stream_text(f"\n{label}: ")
            self._current_section = provider_event.type

        self._print_stream_text(provider_event.content)

    @staticmethod
    def _print_stream_text(text: str) -> None:
        try:
            print(text, end="", flush=True)
        except (OSError, ValueError) as error:
            logger.error(error)


def main() -> None:
    cli_settings = CliSettings.from_environment()
    logging.basicConfig(
        level=logging.INFO,
        format=cli_settings.presentation.log_format,
    )
    provider_settings = ProviderSettings.from_environment()
    with LocalProvider(
        model=provider_settings.model, api=provider_settings.api
    ) as provider:
        deep_agent = DeepAgent(
            provider=provider,
            node=_build_root_node(cli_settings),
            work_root=Path.cwd(),
            on_stream=StreamPrinter(cli_settings.presentation),
        )
        _run_repl(deep_agent, cli_settings.presentation)


def _run_repl(deep_agent: DeepAgent, presentation: CliPresentation) -> None:
    print(presentation.tools_label)
    print(deep_agent.get_tools_text())
    print(presentation.separator)
    while True:
        user_message = input(presentation.user_prompt)
        if user_message.lower() in presentation.exit_commands:
            print(presentation.exit_message)
            break
        response = deep_agent.run(user_message=user_message)
        print(presentation.response_label, response.get_message())
        print(
            presentation.history_label,
            json.dumps(response.history, indent=2, ensure_ascii=True),
        )
        print(
            presentation.skill_history_label,
            json.dumps(response.get_history_tree(), indent=2, ensure_ascii=True),
        )


if __name__ == "__main__":
    main()
