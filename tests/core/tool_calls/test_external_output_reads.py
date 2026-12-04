from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest

from exmekh_lib.capabilities.tools.read_tool_output.summary import ToolOutputSummarizer
from exmekh_lib.capabilities.tools.read_tool_output.tool_output_reader import (
    ToolOutputReader,
)
from exmekh_lib.capabilities.tools.search_tool_outputs.tool_call_search import (
    ToolCallSearch,
)
from exmekh_lib.config.file_inspection import FILE_INSPECTION
from exmekh_lib.config.tool_output import TOOL_OUTPUT_TEXT, ToolOutputSettings
from exmekh_lib.core.cache import SessionCache
from exmekh_lib.core.cache.output_file_workspace import OutputFileWorkspace
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.core.file_inspection.output_access import output_file_access
from exmekh_lib.core.file_inspection.reading import file_read_context, read_file
from exmekh_lib.core.models.external_tool_output import OutputTextFile
from exmekh_lib.core.models.tool import (
    ExecutionOptions,
    PreformattedToolResult,
    ToolExecutionOperation,
)
from exmekh_lib.core.models.tool_output_presentation import ToolOutputPresentation
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.tool_calls.execution_manager import ToolExecutionManager
from exmekh_lib.core.tool_calls.output_preparer import ToolOutputPreparer
from exmekh_lib.core.tool_calls.output_view import ToolOutputView
from exmekh_lib.interfaces.provider import Provider
from tests.file_inspection_support import inspect_file
from tests.tokenizer_support import StubTokenizer


@pytest.fixture
def output_system(tmp_path):
    with SessionCache(tmp_path / "cache") as session:
        cache = session.node("owner")
        preparer = ToolOutputPreparer(
            StubTokenizer(),
            OutputFileWorkspace(lambda: cache, tmp_path, ToolOutputSettings(10)),
        )
        manager = ToolExecutionManager()
        reader = ToolOutputReader(lambda: cache, manager, output_preparer=preparer)
        yield cache, preparer, manager, reader


def test_legacy_large_saved_record_is_migrated_and_cursors_cannot_reveal_it(
    output_system,
    xml_clock,
):
    cache, _, _, reader = output_system
    original = "private" * 20
    cache.store(ToolCallRecord("work", "id", {}, original))
    read = reader.read("id", cursor=99999)
    assert read.external_output is not None
    assert original not in read.content
    assert cache.get("id").result is None
    assert cache.get("id").external_output == read.external_output
    assert reader.read("id").content == read.content
    assert "private" not in str(ToolCallSearch(cache).search(query="private"))


def test_search_and_read_use_the_same_plain_text_for_a_saved_skill(
    output_system, tmp_path
):
    cache, preparer, _, reader = output_system
    body = "Plain text <including markup>\nLast line"
    cache.record("skill", "skill-output", {}, {"text": body}, source="DeepSkill")
    record = ToolCallSearch(cache, output_preparer=preparer).search_records(
        query="last including"
    )[0][0]
    found = record.external_output
    assert found is not None
    assert reader.read(record.id).external_output == found
    assert (tmp_path / found.files[0].path).read_text() == body


def test_saved_output_recovers_repeatedly_from_archive_without_reusing_stale_paths(
    output_system, tmp_path
):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    text = "Complete long result\nAnother line"
    cache.record("work", "id", {}, text)
    original = reader.read("id").external_output
    assert original is not None and original.archive_id is not None

    with SessionCache(tmp_path / "another-cache") as session:
        new_cache = session.node("owner")
        new_workspace = OutputFileWorkspace(lambda: new_cache, tmp_path)
        new_workspace.set_archive("chat/main")
        new_preparer = ToolOutputPreparer(StubTokenizer(), new_workspace)
        new_cache.store(cache.get("id"))
        new_reader = ToolOutputReader(lambda: new_cache, output_preparer=new_preparer)

        first = new_reader.read("id").external_output
        assert (
            first is not None
            and first.files_available
            and first.files != original.files
        )
        assert new_workspace.read_text(first) == text
        (tmp_path / first.files[0].path).unlink()
        result = new_reader.read("id")
        restored = result.external_output
        assert restored is not None and restored.files != first.files
        assert not result.delivery_failed and new_workspace.read_text(restored) == text
        assert new_reader.read("id").external_output == restored


def test_missing_runtime_files_are_reported_without_acknowledging_delivery(
    output_system, tmp_path
):
    cache, preparer, manager, reader = output_system
    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(lambda: "A long tool output\nEnd"),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )
    assert manager.wait("call", 1).is_finished
    search = ToolCallSearch(cache, manager, preparer)
    record = search.search_records(tool_name="work")[0][0]
    original = record.external_output
    assert original is not None
    (tmp_path / original.files[0].path).unlink()

    found = search.search_records(tool_name="work")[0][0].external_output
    assert found is not None and not found.files_available
    result = reader.read("id")
    assert result.delivery_failed and result.external_output == found
    assert original.files[0].path in result.content
    assert manager.next_delivery(("owner",)) is not None


@pytest.mark.parametrize("snapshot", [None, '["Modified snapshot"]', '{"parts": []}'])
def test_missing_or_corrupt_snapshot_keeps_paths_until_the_content_is_saved_again(
    output_system, tmp_path, snapshot
):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    cache.record("work", "id", {}, "Original exported body\nLast line")
    original = reader.read("id").external_output
    assert original is not None and original.archive_id is not None
    body = preparer.files.read_text(original)
    parts = tuple(
        (tmp_path / part.path).read_text(encoding="utf-8") for part in original.files
    )
    archive_path = next(preparer.files.root.rglob(f"{original.archive_id}.json"))
    if snapshot is None:
        archive_path.unlink()
    else:
        archive_path.write_text(snapshot, encoding="utf-8")
    (tmp_path / original.files[0].path).unlink()

    result = reader.read("id")

    assert result.delivery_failed
    assert result.external_output == original.with_availability(False)
    assert "Modified snapshot" not in result.content
    with pytest.raises(ValueError, match=TOOL_OUTPUT_TEXT.access_denied):
        preparer.files.read_text(result.external_output)

    assert preparer.files.archive_parts(parts) == original.archive_id
    mtime = archive_path.stat().st_mtime_ns
    assert preparer.files.archive_parts(parts) == original.archive_id
    assert archive_path.stat().st_mtime_ns == mtime
    restored = reader.read("id").external_output
    assert restored is not None and restored.files_available
    assert preparer.files.read_text(restored) == body


def test_snapshot_with_a_different_number_of_parts_cannot_restore_the_manifest(
    output_system, tmp_path
):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    cache.record("work", "id", {}, "Original exported body\nLast line")
    original = reader.read("id").external_output
    assert original is not None
    mismatched = replace(
        original, files=(*original.files, OutputTextFile("obsolete.txt", 1, 1))
    )

    assert preparer.files.restore(mismatched) == mismatched.with_availability(False)
    assert not (tmp_path / "obsolete.txt").exists()


def test_snapshot_lookup_rejects_an_invalid_identifier(output_system, tmp_path):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    cache.record("work", "id", {}, "Original exported body\nLast line")
    original = reader.read("id").external_output
    assert original is not None
    for item in original.files:
        (tmp_path / item.path).unlink()
    invalid = replace(original, archive_id="obsolete-id")

    assert preparer.files.restore(invalid) == invalid.with_availability(False)


def test_snapshot_lookup_does_not_follow_redirected_archive_files(
    output_system, tmp_path
):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    cache.record("work", "id", {}, "Original exported body\nLast line")
    original = reader.read("id").external_output
    assert original is not None
    for item in original.files:
        (tmp_path / item.path).unlink()
    archive_path = next(preparer.files.root.rglob(f"{original.archive_id}.json"))
    moved = archive_path.rename(tmp_path / "moved.json")
    archive_path.symlink_to(moved)

    assert preparer.files.restore(original) == original.with_availability(False)


def test_output_remains_readable_when_snapshot_storage_is_unavailable(
    output_system, tmp_path
):
    cache, preparer, _, reader = output_system
    preparer.files.set_archive("chat/main")
    preparer.files.root.mkdir(parents=True)
    (preparer.files.root / "archives").write_text("no archive directory")
    body = "Complete long result\nAnother line"
    cache.record("work", "id", {}, body)

    result = reader.read("id")

    assert not result.delivery_failed
    reference = result.external_output
    assert reference is not None and reference.archive_id is None
    assert preparer.files.read_text(reference) == body
    (tmp_path / reference.files[0].path).unlink()
    assert reader.read("id").external_output == reference.with_availability(False)


def test_partial_export_keeps_cursor_and_final_read_switches_to_final_reference(
    output_system, tmp_path
):
    _, _, manager, reader = output_system
    release = Event()
    progress = "partial " * 10
    final = "final " * 10
    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(
            lambda: release.wait(2) and final,
            read_partial=lambda cursor: (progress[cursor:], max(cursor, len(progress))),
        ),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )
    try:
        partial = reader.read("id", cursor=0)
        assert partial.external_output is not None
        assert "<next-cursor>80</next-cursor>" in partial.content
        assert "<response-type>partial</response-type>" in partial.content
        assert progress not in partial.content
        release.set()
        assert manager.wait("call", 1).is_finished
        complete = reader.read("id", cursor=80)
        assert complete.external_output is not None
        assert "<response-type>final</response-type>" in complete.content
        assert (
            "".join(
                (tmp_path / item.path).read_text()
                for item in complete.external_output.files
            )
            == final
        )
        assert complete.external_output != partial.external_output
        assert manager.by_output_id("id").result is None
        assert manager.next_delivery(("owner",)) is None
    finally:
        release.set()


def test_search_of_runtime_final_materializes_reference_without_acknowledging_delivery(
    output_system,
):
    cache, _, manager, reader = output_system
    release = Event()
    original = "private" * 20
    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(lambda: release.wait(2) and original),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )
    release.set()
    manager.wait("call", 1)
    found = ToolCallSearch(cache, manager, output_system[1]).search(tool_name="work")
    assert original not in str(found)
    assert found["records"][0]["external_output"]["files"]
    assert manager.next_delivery(("owner",)) is not None
    assert reader.read("id").external_output is not None
    assert manager.next_delivery(("owner",)) is None
    assert cache.get_all() == []


def test_export_failure_does_not_acknowledge_final_read_and_can_be_retried(
    output_system, monkeypatch
):
    _, _, manager, reader = output_system
    release = Event()
    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(lambda: release.wait(2) and "long output" * 10),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )
    release.set()
    manager.wait("call", 1)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", MagicMock(side_effect=OSError("disk full")))
        failed = reader.read("id")
        assert failed.delivery_failed
        assert manager.next_delivery(("owner",)) is not None
    assert reader.read("id").external_output is not None
    assert manager.next_delivery(("owner",)) is None


def test_summaries_never_read_exported_text_or_call_provider(output_system):
    cache, preparer, _, _ = output_system
    reference = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("work", "id"), PreformattedToolResult("private" * 20)
        )
    ).external_output
    cache.store(ToolCallRecord("work", "id", {}, None, external_output=reference))
    provider = MagicMock(spec=Provider)
    provider.call.side_effect = AssertionError("must not summarize files")
    reader = ToolOutputReader(
        lambda: cache,
        summarizer=ToolOutputSummarizer(provider),
        output_preparer=preparer,
    )
    assert reader.read("id", summary_mode="brief").external_output == reference
    assert reader.read("id", summary_mode="detailed").external_output == reference
    provider.call.assert_not_called()


def test_file_tools_can_read_exact_budget_chunk_without_recursive_export(
    output_system, tmp_path
):
    _, preparer, _, _ = output_system
    reference = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("work", "id"), PreformattedToolResult("abcdefghijk")
        )
    ).external_output
    path = reference.files[0].path
    with output_file_access(preparer.files):
        inspection = inspect_file(
            tmp_path, path, max_items=1, output_settings=preparer.settings
        )
        plan = inspection["read_plan"]
        assert plan["ranges"] == [{"start_index": 1, "end_index": 1, "tokens": 10}]
        span = plan["ranges"][0]
        with file_read_context((inspection.evidence,)):
            read = read_file(tmp_path, path, span["start_index"], span["end_index"])
    assert read.selected_text() == "abcdefghij"
    result = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("read-file", "read"),
            PreformattedToolResult("verbose XML wrapping\n" + read.selected_text()),
            budget_text=read.selected_text(),
        )
    )
    assert result.external_output is None


def test_owned_multiline_files_larger_than_normal_byte_limit_can_be_inspected(
    output_system, tmp_path
):
    _, preparer, _, _ = output_system
    reference = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("work", "id"), PreformattedToolResult("abc\n" * 20)
        )
    ).external_output
    with output_file_access(preparer.files):
        inspection = inspect_file(
            tmp_path,
            reference.files[0].path,
            settings=replace(FILE_INSPECTION, max_file_bytes=2),
        )
    assert inspection["analysis_status"] == "complete"
    assert inspection["total_lines"] == 20


def test_finishing_during_partial_read_does_not_acknowledge_unread_final(output_system):
    _, _, manager, reader = output_system
    release = Event()

    def partial(cursor):
        release.set()
        assert manager.wait("call", 1).is_finished
        return "part", cursor + 4

    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(
            lambda: release.wait(2) and "done", read_partial=partial
        ),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )
    try:
        response = reader.read("id", cursor=0)
        assert "<response-type>partial</response-type>" in response.content
        assert manager.next_delivery(("owner",)) is not None
        assert reader.read("id").content.endswith("done")
        assert manager.next_delivery(("owner",)) is None
    finally:
        release.set()


def test_cancel_confirmation_during_export_cannot_publish_completed_text(
    output_system, monkeypatch
):
    _, preparer, manager, reader = output_system
    release = Event()
    cancelling = Event()
    confirm = Event()
    cancelled = Event()

    def cancel():
        cancelling.set()
        assert confirm.wait(2)
        return True

    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(
            lambda: release.wait(2) and "private" * 20, cancel=cancel
        ),
        ("owner",),
        ExecutionOptions("background"),
        "id",
    )

    def request_cancel():
        manager.cancel("call")
        cancelled.set()

    thread = Thread(target=request_cancel)
    thread.start()
    try:
        assert cancelling.wait(1)
        release.set()
        assert manager.wait("call", 1).status == "completed"
        prepare = preparer.prepare

        def exporting(*args, **kwargs):
            result = prepare(*args, **kwargs)
            confirm.set()
            assert cancelled.wait(1)
            return result

        monkeypatch.setattr(preparer, "prepare", exporting)
        result = reader.read("id")
        assert "<response-type>cancelled</response-type>" in result.content
        assert "private" * 20 not in result.content
    finally:
        release.set()
        confirm.set()
        thread.join(2)


def test_exported_record_rejects_retaining_the_original_result(output_system):
    _, preparer, _, _ = output_system
    reference = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("work", "id"), PreformattedToolResult("private" * 20)
        )
    ).external_output
    with pytest.raises(ValueError, match="original result"):
        ToolCallRecord("work", "id", {}, "private", external_output=reference)


def test_saved_running_export_preserves_unavailable_warning_without_reintroducing_content(
    output_system,
):
    _, preparer, _, _ = output_system
    reference = preparer.prepare(
        ToolOutputPresentation(
            ToolOutputReference("work", "id"), PreformattedToolResult("private" * 20)
        )
    ).external_output
    record = ToolCallRecord(
        "work",
        "id",
        {},
        None,
        execution={"status": "running"},
        external_output=reference,
    )
    saved = ToolOutputView(record).saved_record()
    assert saved.result is None
    assert saved.external_output == reference
    rendered = ToolOutputView(saved).format_saved(None)
    assert "<response-type>failed</response-type>" in rendered
    assert "Execution is unavailable" in rendered


def test_saved_export_failure_remains_failed_even_when_execution_completed(
    output_system,
):
    cache, _, _, reader = output_system
    record = ToolCallRecord(
        "work", "id", {}, "done", execution={"status": "completed"}
    ).with_delivery_failure({"ok": False, "error": "disk full"})
    cache.store(record)
    response = reader.read("id")
    assert "<status>completed</status>" in response.content
    assert "<response-type>failed</response-type>" in response.content


@pytest.mark.parametrize("include_runtime", [True, False])
def test_search_materializes_legacy_saved_records_with_or_without_runtime(
    output_system, tmp_path, include_runtime
):
    cache, preparer, manager, _ = output_system
    original = "private" * 20
    cache.store(ToolCallRecord("work", "id", {}, original))
    search = ToolCallSearch(cache, manager if include_runtime else None, preparer)
    result = search.search(tool_name="work")
    assert original not in str(result)
    files = result["records"][0]["external_output"]["files"]
    assert "".join((tmp_path / item["path"]).read_text() for item in files) == original
    matches = search.search(query="private")["records"]
    assert [record["id"] for record in matches] == ["id"]
    assert original not in str(matches)
    assert cache.get("id").result == original


def test_managed_preformatted_delivery_failure_remains_failed_on_every_read(
    output_system,
):
    _, _, manager, reader = output_system
    manager.start(
        "call",
        "work",
        {},
        ToolExecutionOperation(
            lambda: PreformattedToolResult("delivery problem", delivery_failed=True)
        ),
        ("owner",),
        ExecutionOptions(),
        "id",
    )
    for _ in range(2):
        response = reader.read("id")
        assert response.delivery_failed
        assert "<response-type>failed</response-type>" in response.content
        assert manager.next_delivery(("owner",)) is not None
