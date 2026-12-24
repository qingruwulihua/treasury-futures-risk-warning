"""Produce date-conservative newspaper topic counts on the same audited dates."""

from collections import defaultdict
from datetime import datetime, timedelta
from html import unescape
import re
import sys
from zipfile import ZipFile

from build_news_panel import DATA, END, STAGE, STRUCT, THEMES, read_rows, timeline, write_rows

sys.path.insert(0, str(STAGE))
from audit_media import BODY, news_workbooks
from audit_publication_times import CELL, OUTLETS, normalize_title, xlsx_data_rows


RULES = {
    "growth": re.compile(r"制造业PMI|采购经理指数|中国GDP|国内生产总值|国民经济运行|规模以上工业增加值", re.I),
    "inflation": re.compile(r"CPI|PPI|居民消费价格|工业生产者出厂价格", re.I),
    "operations": re.compile(r"央行.*逆回购|公开市场.*逆回购|人民银行.*逆回购|中期借贷便利|\bMLF\b|存款准备金率|降准|\bLPR\b", re.I),
    "communication": re.compile(r"货币政策执行报告|货币政策委员会.*例会"),
}
FOREIGN = re.compile(r"美联储|美国|英国|欧元区|欧洲央行|德国|日本|韩国|印度尼西亚|印尼|澳大利亚|加拿大|新西兰|巴西|俄罗斯|香港|台湾")
DOMESTIC = re.compile(r"中国|我国|国家统计局|人民银行|央行|国民经济|国内|中证")


def main():
    prices = [r["trade_date"] for r in read_rows(STRUCT / "daily_panel.csv") if "2017-12-29" <= r["trade_date"] < END]
    cutoffs = [datetime.fromisoformat(d + " 09:00") for d in prices]
    panel = list(read_rows(DATA / "official_news_panel.csv"))
    accepted = {r["trade_date"] for r in panel}
    counts = defaultdict(set)
    labels = tuple(o.encode() for o in OUTLETS)
    for path in news_workbooks():
        with ZipFile(path) as book, book.open("xl/worksheets/sheet1.xml") as sheet:
            for row, raw in xlsx_data_rows(sheet):
                if row < 4 or (col := raw.rfind(b'<c r="J')) < 0:
                    continue
                name = raw[col:raw.find(b"</c>", col)]
                if not any(source in name for source in labels) or not BODY.search(raw):
                    continue
                cells = {key: unescape(value.decode()).strip() for key, value in CELL.findall(raw)}
                if not (stamp := cells.get(b"D", "")) or len(stamp) < 19 or stamp.endswith("00:00:00"):
                    continue
                day = cells.get(b"B", "")
                if day != stamp[:10] or not "2017-12-29" <= day < "2024-06-28":
                    continue
                title = cells.get(b"C", "")
                if not title or (FOREIGN.search(title) and not DOMESTIC.search(title)):
                    continue
                topics = [k for k, rule in RULES.items() if rule.search(title)]
                if not topics:
                    continue
                # Use the end of the known calendar day as the conservative availability bound.
                target_day = timeline(prices, cutoffs, datetime.fromisoformat(day) + timedelta(days=1))
                if target_day not in accepted:
                    continue
                canonical = normalize_title(title)
                for theme in topics:
                    counts[target_day, theme].add(canonical)
        print(f"Finished {path.parent.name} / {path.name}", flush=True)
    for row in panel:
        row.update({f"media_{theme}": len(counts[row["trade_date"], theme]) for theme in THEMES})
    write_rows(DATA / "media_news_panel.csv", panel)
    print({k: sum(len(v) for (d, topic), v in counts.items() if topic == k) for k in THEMES}, flush=True)


if __name__ == "__main__":
    main()
