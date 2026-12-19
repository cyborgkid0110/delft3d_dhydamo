import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_task14_campaign import RANKS, _make_event, _make_template  # noqa: E402
from tool.scripts import sr_common as sc  # noqa: E402
from tool.scripts import sr_run as sr  # noqa: E402
from tool.scripts import sr_template as st  # noqa: E402


BASE_LINE = "crossdeffile                   = crsdef.ini       # Cross section definitions file (*.ini)"


def rank_mdu(tpl, rank=0):
    return Path(tpl) / "dflowfm" / f"DFM_{rank:04d}.mdu"


def inject(tpl, extra_lines, rank=0, eol="\n", after="[Geometry]"):
    p = rank_mdu(tpl, rank)
    text = p.read_bytes().decode("utf-8").replace("\r\n", "\n")
    text = text.replace(f"{after}\n", f"{after}\n{BASE_LINE}\n", 1)
    text = text.replace("[Time]", "\n".join(extra_lines) + "\n[Time]", 1) if extra_lines else text
    p.write_bytes(text.replace("\n", eol).encode("utf-8"))
    return p


@pytest.fixture
def tpl(tmp_path):
    return _make_template(tmp_path / "tpl")


def test_identical_duplicates_are_dropped_whatever_the_spacing_case_or_comment(tpl):
    p = inject(tpl, ["CrossDefFile=crsdef.ini", "  CROSSDEFFILE  =  crsdef.ini   # other comment"], eol="\r\n")
    before = p.read_bytes()
    removed = st.normalize_rank_mdus(tpl, ranks=RANKS)
    rel = "dflowfm/DFM_0000.mdu"
    assert list(removed) == [rel]
    assert [d["key"] for d in removed[rel]] == ["crossdeffile", "crossdeffile"]
    lines = before.splitlines()
    base_no = lines.index(BASE_LINE.encode("utf-8")) + 1
    want_lines = [i for i, l in enumerate(lines, 1) if b"crossdeffile" in l.lower().replace(b" ", b"") and i != base_no]
    assert len(want_lines) == 2 and [d["line"] for d in removed[rel]] == want_lines
    after = p.read_bytes().decode("utf-8")
    assert after.count("\r\n") == after.count("\n"), "line endings must stay CRLF"
    assert after.lower().count("crossdeffile") == 1 and BASE_LINE in after
    # Everything but the dropped lines is byte-identical, and a second pass is a no-op.
    kept = b"\r\n".join(l for i, l in enumerate(lines, 1) if i not in want_lines) + b"\r\n"
    assert p.read_bytes() == kept
    assert st.normalize_rank_mdus(tpl, ranks=RANKS) == {} and p.read_bytes() == kept


@pytest.mark.parametrize("dup", [
    "crossdeffile = other.ini",
    "crossdeffile = CRSDEF.INI",
    "crossdeffile = crsdef  .ini",
    "crossdeffile =",
    "crossdeffile = crsdef.ini ; note",
])
def test_conflicting_duplicates_survive_normalization_and_fail_verify_and_stage_run(tpl, tmp_path, dup):
    inject(tpl, [dup])
    before = rank_mdu(tpl).read_bytes()
    assert st.normalize_rank_mdus(tpl, ranks=RANKS) == {}
    assert rank_mdu(tpl).read_bytes() == before
    rep = st.verify_mdu_output_config(rank_mdu(tpl), require_fields_keys=False)
    assert any("duplicate key" in e and "crossdeffile" in e for e in rep["errors"])
    ev = _make_event(tmp_path / "sr", "ev1")
    with pytest.raises(sc.StageError, match="(?i)duplicate"):
        sr.stage_run(tpl, ev, tmp_path / "run", root=tmp_path / "sr")


def test_value_flip_back_leaves_the_conflict_in_place(tpl, tmp_path):
    inject(tpl, ["crossdeffile = other.ini", "crossdeffile = crsdef.ini"])
    removed = st.normalize_rank_mdus(tpl, ranks=RANKS)
    text = rank_mdu(tpl).read_text(encoding="utf-8")
    assert text.count("crossdeffile") == 2 and "other.ini" in text
    assert [d["value"] for d in removed["dflowfm/DFM_0000.mdu"]] == ["crsdef.ini"]
    with pytest.raises(sc.StageError, match="(?i)duplicate"):
        sr.stage_run(tpl, _make_event(tmp_path / "sr", "ev1"), tmp_path / "run", root=tmp_path / "sr")


def test_same_key_in_another_section_and_section_case_are_handled(tpl):
    p = rank_mdu(tpl)
    p.write_text(p.read_text(encoding="utf-8") + "\n[Other]\ncrossdeffile = crsdef.ini\n[GEOMETRY]\nnetfile = DFM_0000_net.nc\n", encoding="utf-8")
    inject(tpl, [])
    removed = st.normalize_rank_mdus(tpl, ranks=RANKS)
    rec = removed["dflowfm/DFM_0000.mdu"]
    assert [(d["section"], d["key"]) for d in rec] == [("geometry", "netfile")]
    assert "[Other]\ncrossdeffile" in p.read_text(encoding="utf-8")


def test_base_mdu_and_other_ranks_are_not_touched_and_base_duplicates_still_fail(tpl, tmp_path):
    base = Path(tpl) / "dflowfm" / "DFM.mdu"
    base.write_text(base.read_text(encoding="utf-8").replace("[Time]", "tstop = 10800\n[Time]", 1), encoding="utf-8")
    base.write_text(base.read_text(encoding="utf-8") + "\n[Time]\ntstop = 10800\n", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in (Path(tpl) / "dflowfm").glob("*.mdu")}
    inject(tpl, ["crossdeffile = crsdef.ini"], rank=1)
    before["DFM_0001.mdu"] = rank_mdu(tpl, 1).read_bytes()
    removed = st.normalize_rank_mdus(tpl, ranks=RANKS)
    assert list(removed) == ["dflowfm/DFM_0001.mdu"]
    now = {p.name: p.read_bytes() for p in (Path(tpl) / "dflowfm").glob("*.mdu")}
    assert now["DFM.mdu"] == before["DFM.mdu"] and now["DFM_0000.mdu"] == before["DFM_0000.mdu"]
    with pytest.raises(sc.StageError, match="(?i)duplicate"):
        sr.stage_run(tpl, _make_event(tmp_path / "sr", "ev1"), tmp_path / "run", root=tmp_path / "sr")


def test_ranks_beyond_the_requested_count_and_missing_rank_files_are_ignored(tpl):
    extra = Path(tpl) / "dflowfm" / "DFM_0007.mdu"
    extra.write_text("[Geometry]\nnetfile = a\nnetfile = a\n", encoding="utf-8")
    assert st.normalize_rank_mdus(tpl, ranks=RANKS) == {}
    assert "dflowfm/DFM_0007.mdu" in st.normalize_rank_mdus(tpl, ranks=9)
    assert extra.read_text(encoding="utf-8").count("netfile") == 1


def test_manifest_hashes_describe_the_normalized_files_and_record_the_drops(tpl):
    inject(tpl, ["crossdeffile = crsdef.ini"])
    removed = st.normalize_rank_mdus(tpl, ranks=RANKS)
    man = st.write_manifest(tpl, mesh="coarse", ranks=RANKS, seed=1, dt_s=900, rank_mdu_duplicates_removed=removed)
    on_disk = json.loads((Path(tpl) / "manifest.json").read_text(encoding="utf-8"))
    rel = "dflowfm/DFM_0000.mdu"
    assert on_disk["files"][rel]["sha256"] == sc.file_sha256(rank_mdu(tpl)) == man["files"][rel]["sha256"]
    assert on_disk["rank_mdu_duplicates_removed"] == {rel: removed[rel]}
    assert st.write_manifest(tpl, mesh="coarse", ranks=RANKS, seed=1, dt_s=900)["rank_mdu_duplicates_removed"] == {}


def test_clean_rank_mdus_are_left_byte_identical_and_unmentioned(tpl):
    before = {p.name: p.read_bytes() for p in (Path(tpl) / "dflowfm").glob("*.mdu")}
    assert st.normalize_rank_mdus(tpl, ranks=RANKS) == {}
    assert before == {p.name: p.read_bytes() for p in (Path(tpl) / "dflowfm").glob("*.mdu")}


@pytest.mark.xfail(strict=False, reason="note: non-UTF-8 bytes raise a raw UnicodeDecodeError (same helper as verify)")
def test_non_utf8_rank_mdu_reports_a_clean_error_not_a_traceback(tpl):
    p = rank_mdu(tpl)
    p.write_bytes(p.read_bytes() + b"\n# caf\xe9 degree \xb0\n")
    with pytest.raises(sc.SrError):
        st.normalize_rank_mdus(tpl, ranks=RANKS)
