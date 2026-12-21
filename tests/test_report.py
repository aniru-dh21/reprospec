"""The Markdown reports end up in GitHub issues, built from manifests that may
come from anyone. These tests parse the reports the way GitHub's table rules do
and check that no value can break out of its cell, link, or mention someone."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from reprospec import __version__
from reprospec.cli import main
from reprospec.diff import compare
from reprospec.diff import format_markdown as diff_markdown
from reprospec.doctor import check
from reprospec.doctor import format_markdown as doctor_markdown
from reprospec.manifest import Framework, Manifest, Package
from reprospec.report import PROJECT_URL, file_label, md_code, md_rich, md_text

DATA = Path(__file__).parent / "data"
MAC = DATA / "macbook-m3.json"
LINUX = DATA / "linux-a100.json"

# A value written to attack a report: a mention, a link, HTML, a table break,
# backticks, and a terminal escape code.
EVIL = "1.0 | @victim [click](https://evil.example) <img src=x> `x` ``y`` \x1b[31m"

md = MarkdownIt("gfm-like")


def mac() -> Manifest:
    return Manifest.load(MAC)


def tables(markdown: str) -> list[list[list[str]]]:
    """Every table in the rendered report, as rows of cell texts."""
    tokens = md.parse(markdown)
    out, rows, row, in_cell = [], [], [], False
    for tok in tokens:
        if tok.type == "table_open":
            rows = []
        elif tok.type == "tr_open":
            row = []
        elif tok.type in ("th_open", "td_open"):
            in_cell, cell = True, ""
        elif tok.type == "inline" and in_cell:
            cell = "".join(
                c.content for c in tok.children or [] if c.type in ("text", "code_inline")
            )
        elif tok.type in ("th_close", "td_close"):
            row.append(cell)
            in_cell = False
        elif tok.type == "tr_close":
            rows.append(row)
        elif tok.type == "table_close":
            out.append(rows)
    return out


def assert_inert(markdown: str) -> None:
    """No hidden links, no images or HTML, no mentions, no escape codes.

    A bare URL may still show as a link (GitHub links them automatically),
    but only when the reader sees exactly where it goes.
    """
    html = md.render(markdown)
    for href, text in re.findall(r'<a href="([^"]*)">(.*?)</a>', html):
        assert href in (text, PROJECT_URL), f"hidden link: {text!r} -> {href!r}"
    assert "<img" not in html
    assert "@victim" not in re.sub(r"<code>.*?</code>", "", html)  # mentions only in code
    assert "\x1b" not in markdown


# --- the escaping helpers ---------------------------------------------------------


def test_md_code_keeps_values_inert_and_in_one_cell():
    cell = md_code(EVIL)
    rendered = tables(f"| a |\n|---|\n| {cell} |")
    assert len(rendered[0][1]) == 1  # still one cell
    assert "| @victim" in rendered[0][1][0]  # shown as written, inside code
    assert "\x1b" not in cell


def test_md_code_empty_and_backtick_edges():
    assert md_code("") == "-"
    assert md_code("`a`") == "`` `a` ``"


def test_md_text_cannot_mention_link_or_embed():
    text = md_text(EVIL)
    assert_inert(text)
    assert "@victim" not in text  # a zero-width space follows the @
    assert "@\u200bvictim" in text


def test_md_rich_turns_backticks_into_code_but_stays_safe():
    assert md_rich("Run `pip install x` first") == "Run `pip install x` first"
    assert_inert(md_rich("Fix: " + EVIL))


def test_file_label_hides_folders():
    assert file_label("/Users/anirudh/runs/laptop.json") == "laptop.json"
    assert file_label("laptop.json") == "laptop.json"


# --- diff --------------------------------------------------------------------------


def test_diff_markdown_structure():
    report = diff_markdown(
        compare(mac(), Manifest.load(LINUX)),
        mac(),
        Manifest.load(LINUX),
        "/home/me/laptop.json",
        "/home/me/server.json",
    )
    summary, important, low = tables(report)
    assert summary[0] == ["", "laptop.json", "server.json"]
    assert ["OS", "macOS 15.1 (arm64)", "Ubuntu 22.04 (x86_64)"] in summary
    assert important[0] == [
        "Impact",
        "What differs",
        "laptop.json",
        "server.json",
        "Why it matters",
    ]
    assert important[1][:4] == ["critical", "accelerator.backend", "mps", "cuda"]
    assert all(len(row) == 5 for row in important + low)
    assert "<details>" in report  # low-impact rows are collapsed
    assert "/home/me" not in report
    assert f"[reprospec]({PROJECT_URL}) {__version__}" in report


def test_diff_markdown_with_no_differences():
    report = diff_markdown([], mac(), mac(), "a.json", "b.json")
    assert "No differences between" in report
    assert "#### Differences" not in report and "<details>" not in report


def test_diff_markdown_survives_a_hostile_manifest():
    b = mac()
    b.python.packages.append(Package("evil-pkg", EVIL))
    b.host.cpu.model = EVIL
    report = diff_markdown(compare(mac(), b), mac(), b, "a.json", "b.json")
    for table in tables(report):
        width = len(table[0])
        assert all(len(row) == width for row in table), "a value broke out of its cell"
    assert_inert(report)


def test_diff_markdown_caps_long_lists(monkeypatch):
    import reprospec.diff as diff_module

    monkeypatch.setattr(diff_module, "MAX_ROWS", 3)
    b = mac()
    b.python.packages += [Package(f"pkg{i}", "1.0") for i in range(10)]
    report = diff_markdown(compare(mac(), b), mac(), b, "a.json", "b.json")
    assert "...and 7 more." in report


# --- doctor ------------------------------------------------------------------------


def test_doctor_markdown_structure():
    m = mac()
    report = doctor_markdown(check(m), m, "mac.json")
    summary, problems, notes = tables(report)
    assert summary[0] == ["", "mac.json"]
    assert ["Accelerator", "mps: Apple M3 Pro"] in summary
    assert problems[1][:2] == ["warning", "mps-fallback"]
    assert "unset PYTORCH_ENABLE_MPS_FALLBACK" in problems[1][3]
    assert report.index("<details>") > report.index("#### Problems")


def test_doctor_markdown_when_healthy():
    m = Manifest.load(LINUX)
    report = doctor_markdown(check(m), m, "a100.json")
    assert "No problems found" in report
    assert "#### Problems" not in report


def test_doctor_markdown_survives_a_hostile_manifest():
    m = mac()
    m.frameworks["tensorflow"] = Framework(version=EVIL)  # couldn't be inspected
    report = doctor_markdown(check(m), m, "evil.json")
    for table in tables(report):
        assert all(len(row) == len(table[0]) for row in table)
    assert_inert(report)


def test_doctor_markdown_flags_rosetta_in_summary():
    m = mac()
    m.python.arch = "x86_64"
    summary = tables(doctor_markdown(check(m), m, "m.json"))[0]
    assert ["Python", "3.12.7 (x86_64), under Rosetta"] in summary


# --- the command line ------------------------------------------------------------------


def test_cli_markdown_formats(capsys):
    assert main(["diff", str(MAC), str(LINUX), "--format", "markdown", "--fail-on", "never"]) == 0
    assert capsys.readouterr().out.startswith("### Environment comparison")
    main(["doctor", "--manifest", str(MAC), "--format", "markdown"])
    assert capsys.readouterr().out.startswith("### Environment report")


def test_cli_json_flag_still_works(capsys):
    main(["diff", str(MAC), str(LINUX), "--json"])
    assert json.loads(capsys.readouterr().out)["findings"]
    main(["doctor", "--manifest", str(MAC), "--format", "json"])
    assert json.loads(capsys.readouterr().out)["issues"]


@pytest.mark.parametrize(
    "command", [["diff", str(MAC), str(MAC)], ["doctor", "--manifest", str(MAC)]]
)
def test_cli_contradictory_formats_are_refused(command, capsys):
    assert main([*command, "--json", "--format", "markdown"]) == 2
    assert "can't be combined" in capsys.readouterr().err
