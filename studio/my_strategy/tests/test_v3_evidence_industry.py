"""Boundaries for the offline IPO industry patch. No network or account access."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_industry as iv

TITLE = "新星公司首次公开发行股票并在主板上市投资风险特别公告"
RECORD = {"issuer": "新星公司", "kind": "risk", "stock": "600001.SH", "title": TITLE}


def test_whole_issuer_page_split_and_legal_name():
    x = iv._extract(["1\n" + TITLE + "公司所属行业为医\n", "2\n药制造业（Ｃ２７）。"], RECORD)
    assert x["industry"] == "C27" and x["page"] == 1
    full = TITLE.replace("新星公司", "新星集团股份有限公司")
    y = iv._extract(
        [full + "（简称新星公司）", "根据国民经济行业分类，公司处于“C3985电子专用材料制造”。"],
        {**RECORD, "title": full},
    )
    assert y["industry"] == "C39" and y["original_code"] == "C3985" and y["page"] == 2


@pytest.mark.parametrize(
    "sentence",
    [
        "公司所属行业为通用设备制造业（C35）。",
        "公司所属行业为专用设备制造业（C35）、通用设备制造业（C34）。",
        "业务所处行业为专用设备制造业（C35）；精密零部件业务所处行业为通用设备制造业（C34）。",
        "截至今日，中证指数发布的医药制造业（C27）行业市盈率。",
        "可比公司所属行业为医药制造业（C27）。",
        "公司所属行业为医药制造业（C27）。公司所属行业为通用设备制造业（C34）。",
        "公司处于“C3985电子专用材料制造”。",
    ],
)
def test_no_guessed_industry(sentence):
    with pytest.raises(ValueError):
        iv._extract([TITLE + sentence], RECORD)


def test_wrong_issuer_and_ticker():
    txt = TITLE + "公司所属行业为医药制造业(C27)。"
    with pytest.raises(ValueError, match="身份"):
        iv._extract([txt], {**RECORD, "issuer": "其他公司"})
    with pytest.raises(ValueError, match="身份"):
        iv._extract([txt], {**RECORD, "title": TITLE.replace("新星公司", "其他公司")})
    title = TITLE.replace("投资风险特别公告", "上市公告书")
    with pytest.raises(ValueError, match="身份"):
        iv._extract(
            [title + "股票代码600002所属行业:C27医药制造业"], {**RECORD, "title": title, "kind": "listing"}
        )


def _gap():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-02-03", "2025-02-04", "2025-02-04"]),
            "list_date": pd.to_datetime(["2025-02-03"] * 3),
            "stock": ["600001.SH", "600001.SH", "001400.SZ"],
        }
    )


def _proof():
    return {
        "stock": "600001.SH",
        "industry": "C27",
        "available_at": "2025-02-02T23:59:59.999999",
        "source": "issuer",
        "source_url": "issuer.pdf",
        "source_sha256": "a" * 64,
        "official_url": "original.pdf",
        "index_sha256": "f" * 64,
        "page": 2,
        "published_on": "2025-02-02",
        "kind": "risk",
        "original_code": "C27",
        "document_receipt": "doc.json",
    }


def test_listing_date_cutoff_and_unresolved_issuer():
    out, left = iv._join(_gap(), [_proof()], {"001400.SZ": "双行业"})
    assert len(out) == 2 and out.available_at.dt.tz is None
    assert left.reason.tolist() == ["双行业"] and left.stock.tolist() == ["001400.SZ"]
    empty, left = iv._join(_gap(), [], {})
    assert empty.empty and len(left) == 3
    with pytest.raises(ValueError):
        iv._join(_gap(), [_proof(), _proof()], {})
    with pytest.raises(ValueError):
        iv._join(pd.concat([_gap(), _gap()]), [], {})


@pytest.mark.parametrize(
    "changes",
    [
        {"available_at": "2025-02-03T00:00:00", "published_on": "2025-02-03"},
        {"published_on": "2025-02-03"},
        {"source_sha256": None},
        {"source_sha256": "bad"},
        {"industry": "X99"},
        {"stock": "ZZ"},
    ],
)
def test_malformed_proof(changes):
    with pytest.raises(ValueError):
        iv._join(_gap(), [{**_proof(), **changes}], {})


def test_exchange_project_requires_registered_issuer_before_listing():
    row = {
        "prjid": 101,
        "biztype": 1,
        "prjst": "注册生效",
        "cmpnm": "新星技术股份有限公司",
        "cmpsnm": "新星公司",
        "acptdt": "2023-01-01",
        "updtdt": "2025-03-31",
        "csrcind": "专用设备制造业",
    }
    pages = [
        "新星技术股份有限公司（简称新星公司）股票代码600001上市公告书",
        "所属行业：模具业务所处行业为专用设备制造业(C35)，配件业务所处行业为通用设备制造业(C34)。",
    ]
    listing = pd.Timestamp("2025-04-24")
    data = {"totalSize": 1, "data": [row]}
    proof = iv._project_classification(data, RECORD, listing, pages)
    assert proof["industry"] == "C35" and proof["page"] == 2
    for patch in [
        {"prjst": "已受理"},
        {"cmpnm": "另一家股份有限公司"},
        {"cmpsnm": "其他简称"},
        {"csrcind": "其他行业"},
        {"csrcind": "医药制造业"},
        {"updtdt": "2025-04-24"},
        {"acptdt": "2025-04-01"},
    ]:
        with pytest.raises(ValueError):
            iv._project_classification({**data, "data": [{**row, **patch}]}, RECORD, listing, pages)
    with pytest.raises(ValueError):
        iv._project_classification({**data, "totalSize": 2}, RECORD, listing, pages)
    with pytest.raises(ValueError):
        iv._project_classification(data, {**RECORD, "stock": "000002.SZ"}, listing, pages)


def test_mirror_declaration_must_match_exchange(tmp_path):
    store = iv.Capture(tmp_path, offline=True)
    path = tmp_path / "index.json"
    store.fetch = lambda *args: (path, {})
    data = {**RECORD, "published": "2025-02-01"}
    row = {
        "notice_date": data["published"],
        "codes": [{"stock_code": "600001"}],
        "title": "新星：" + TITLE,
        "art_code": "AN01234",
    }
    for patch in [
        {},
        {"notice_date": "2025-02-07"},
        {"codes": [{"stock_code": "600002"}]},
        {"title": "另一个公告"},
    ]:
        path.write_text(json.dumps({"data": {"list": [{**row, **patch}]}}), encoding="utf8")
        if patch:
            with pytest.raises(ValueError):
                iv._mirror(store, data)
        else:
            assert iv._mirror(store, data)[0] == iv.MIRROR + "H2_AN01234_1.pdf"


def test_reject_changed_capture_and_wrong_destinations(tmp_path):
    with pytest.raises(ValueError):
        iv._folder("../unsafe")
    store = iv.Capture(tmp_path, offline=True)
    with pytest.raises(ValueError):
        store.fetch("https://other.invalid/a.pdf")
    url = iv.SZPDF + "/disc/1.pdf"
    with pytest.raises(ValueError):
        store.fetch(url)
    path = tmp_path / "raw" / "disc.static.szse.cn" / (iv.stable_hash([url, None]) + ".pdf")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-example")
    rec = {
        "method": "GET",
        "query": None,
        "status": 200,
        "file": path.relative_to(tmp_path).as_posix(),
        "url": url,
        "sha256": iv.rt.checksum(path),
    }
    path.with_suffix(".receipt.json").write_text(json.dumps(rec), encoding="utf8")
    assert store.fetch(url)[0] == path
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="摘要"):
        store.fetch(url)
