"""Generate the Power BI project (PBIP) for the cold-chain test fleet.

Writes the platform files, a TMDL semantic model (tables, relationships, DAX measures) and a PBIR report
(pages, visuals). The theme file under ColdChain.Report/StaticResources is kept in the repository.

    python -m coldchain.export          # writes powerbi/data/*.parquet
    python powerbi/build_pbip.py
    python powerbi/build_pbip.py --data-folder "D:\\work\\pharmacy-cold-chain-edge-monitor\\powerbi\\data"

Open ColdChain.pbip in Power BI Desktop, then Home > Refresh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NAME = "ColdChain"
DEFAULT_DATA_FOLDER = r"C:\pharmacy-cold-chain-edge-monitor\powerbi\data" + "\\"
REPORT_ID, MODEL_ID = "78409b00-1564-46f1-ad61-0792464c4b0a", "d30eb3ec-8faa-405f-a68f-1eed2113748d"
THEME = "Fluent2-CY26SU11"
FABRIC = "https://developer.microsoft.com/json-schemas/fabric/"
VISUAL_SCHEMA = FABRIC + "item/report/definition/visualContainer/2.15.0/schema.json"
PAGE_SCHEMA = FABRIC + "item/report/definition/page/2.1.0/schema.json"
PAGES_SCHEMA = FABRIC + "item/report/definition/pagesMetadata/1.1.0/schema.json"

TABLES = ["fridges", "methods", "fridge_minute", "incidents", "alarms", "method_summary", "method_by_incident",
          "edge_benchmark"]
RELATIONSHIPS = [("fridge_minute", "fridge_id", "fridges", "fridge_id"),
                 ("incidents", "fridge_id", "fridges", "fridge_id"),
                 ("alarms", "fridge_id", "fridges", "fridge_id"),
                 ("alarms", "method", "methods", "method"),
                 ("method_summary", "method_short", "methods", "method"),
                 ("method_by_incident", "method_short", "methods", "method")]
COLUMN_FORMAT = {("fridge_minute", "ts"): "yyyy-mm-dd hh:nn", ("incidents", "start_ts"): "yyyy-mm-dd hh:nn",
                 ("incidents", "breach_ts"): "yyyy-mm-dd hh:nn", ("alarms", "ts"): "yyyy-mm-dd hh:nn",
                 ("fridges", "first_ts"): "yyyy-mm-dd", ("incidents", "peak_c"): "0.0",
                 ("alarms", "reading_c"): "0.00", ("alarms", "product_temp_c"): "0.00",
                 ("edge_benchmark", "agreement_with_training_model"): "0.0%",
                 ("edge_benchmark", "accuracy_on_windows"): "0.0%", ("edge_benchmark", "size_kb"): "#,0.0",
                 ("edge_benchmark", "ms_per_minute"): "0.000"}
COLUMN_FORMAT.update({("incidents", f"{m}_{k}"): "0" for m in ("logger", "gbm", "cnn")
                      for k in ("alarm_minute", "minutes_from_start", "lead_minutes")})
SORT_BY = {("methods", "method"): "method_order"}
HIDDEN = {("methods", "method_order")}

PCT, NUM0, NUM1, NUM2 = "0.0%", "#,0", "#,0.0", "0.00"
NOT_SENSOR = 'incidents[kind] <> "sensor_fault"'
MEASURES = [
    ("Fridges", "COUNTROWS(fridges)", NUM0),
    ("Fridge Days", "DIVIDE(COUNTROWS(fridge_minute), 1440)", NUM0),
    ("Incidents", f"CALCULATE(COUNTROWS(incidents), {NOT_SENSOR})", NUM0),
    ("Sensor Faults", 'CALCULATE(COUNTROWS(incidents), incidents[kind] = "sensor_fault")', NUM0),
    ("Breaches", "CALCULATE(COUNTROWS(incidents), NOT ISBLANK(incidents[breach]))", NUM0),
    ("Product Above 8C",
     "DIVIDE(CALCULATE(COUNTROWS(fridge_minute), fridge_minute[product_temp_c] > 8), COUNTROWS(fridge_minute))", PCT),
    ("Missing Readings",
     "DIVIDE(CALCULATE(COUNTROWS(fridge_minute), ISBLANK(fridge_minute[reading_c])), COUNTROWS(fridge_minute))", PCT),
    ("Reading C", "AVERAGE(fridge_minute[reading_c])", NUM2),
    ("Air C", "AVERAGE(fridge_minute[air_temp_c])", NUM2),
    ("Product C", "AVERAGE(fridge_minute[product_temp_c])", NUM2),
    ("P Excursion", "AVERAGE(fridge_minute[gbm_excursion])", NUM2),
    ("P Sensor Fault", "AVERAGE(fridge_minute[gbm_sensor_fault])", NUM2),
    ("Alarms", "COUNTROWS(alarms)", NUM0),
    ("False Alarms", "CALCULATE(COUNTROWS(alarms), alarms[justified] = 0)", NUM0),
    ("Detected Share", "AVERAGE(method_summary[detected_share])", PCT),
    ("Alarm Before Breach", "AVERAGE(method_summary[alarm_before_breach_share])", PCT),
    ("Median Lead Minutes", "AVERAGE(method_summary[median_lead_minutes])", NUM0),
    ("False Alarms per Fridge Week", "AVERAGE(method_summary[false_alarms_per_fridge_week])", NUM2),
    ("Sensor Faults Flagged", "AVERAGE(method_summary[sensor_faults_flagged_share])", PCT),
    ("Detected Share by Type", "AVERAGE(method_by_incident[detected_share])", PCT),
    ("Median Lead by Type", "AVERAGE(method_by_incident[median_lead_minutes])", NUM0),
    ("GBM Lead Minutes", f"CALCULATE(MEDIAN(incidents[gbm_lead_minutes]), {NOT_SENSOR})", NUM0),
    ("Logger Lead Minutes", f"CALCULATE(MEDIAN(incidents[logger_lead_minutes]), {NOT_SENSOR})", NUM0),
    ("Model Size KB", "SUM(edge_benchmark[size_kb])", NUM1),
    ("Ms per Minute", "SUM(edge_benchmark[ms_per_minute])", "0.000"),
    ("Agreement", "AVERAGE(edge_benchmark[agreement_with_training_model])", PCT),
    ("Window Accuracy", "AVERAGE(edge_benchmark[accuracy_on_windows])", PCT),
]


# ------------------------------------------------------------------------------------------------ model

def _dtype(arrow_type) -> str:
    t = str(arrow_type)
    if t.startswith(("int", "uint")):
        return "int64"
    if t.startswith(("double", "float", "decimal")):
        return "double"
    if t.startswith(("date", "timestamp")):
        return "dateTime"
    if t == "bool":
        return "boolean"
    return "string"


def _q(name: str) -> str:
    return name if name.isidentifier() else f"'{name}'"


def table_tmdl(table: str) -> str:
    schema = pq.read_schema(DATA / f"{table}.parquet")
    lines = [f"table {table}", ""]
    for f in schema:
        dt = _dtype(f.type)
        lines += [f"\tcolumn {_q(f.name)}", f"\t\tdataType: {dt}"]
        fmt = COLUMN_FORMAT.get((table, f.name)) or ("yyyy-mm-dd" if dt == "dateTime" else None)
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        if (table, f.name) in HIDDEN:
            lines.append("\t\tisHidden")
        lines += ["\t\tsummarizeBy: none", f"\t\tsourceColumn: {f.name}"]
        if (table, f.name) in SORT_BY:
            lines.append(f"\t\tsortByColumn: {SORT_BY[(table, f.name)]}")
        lines.append("")
    lines += [f"\tpartition {table} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet",
              f'\t\t\t\t    Source = Parquet.Document(File.Contents(DataFolder & "{table}.parquet"))',
              "\t\t\t\tin", "\t\t\t\t    Source", ""]
    return "\n".join(lines)


def measures_tmdl() -> str:
    lines = ["table _Measures", ""]
    for name, expr, fmt in MEASURES:
        lines += [f"\tmeasure '{name}' = {expr}", f"\t\tformatString: {fmt}", ""]
    lines += ["\tcolumn Placeholder", "\t\tdataType: string", "\t\tisHidden", "\t\tsummarizeBy: none",
              "\t\tsourceColumn: Placeholder", "", "\tpartition _Measures = m", "\t\tmode: import", "\t\tsource =",
              "\t\t\t\tlet", "\t\t\t\t    Source = #table(type table [Placeholder = text], {})", "\t\t\t\tin",
              "\t\t\t\t    Source", ""]
    return "\n".join(lines)


def _uuid(*parts: str) -> str:
    h = hashlib.sha1("/".join(parts).encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def write_model(out: Path, data_folder: str) -> None:
    root = out / f"{NAME}.SemanticModel"
    d = root / "definition"
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "cultures").mkdir(exist_ok=True)
    for t in TABLES:
        (d / "tables" / f"{t}.tmdl").write_text(table_tmdl(t), encoding="utf-8")
    (d / "tables" / "_Measures.tmdl").write_text(measures_tmdl(), encoding="utf-8")
    (d / "expressions.tmdl").write_text(
        f'expression DataFolder = "{data_folder}" meta [IsParameterQuery=true, Type="Text", '
        'IsParameterQueryRequired=true]\n\n\tannotation PBI_ResultType = Text\n', encoding="utf-8")
    rel = []
    for ft, fc, tt, tc in RELATIONSHIPS:
        rel += [f"relationship {_uuid(ft, fc, tt, tc)}", f"\tfromColumn: {ft}.{fc}", f"\ttoColumn: {tt}.{tc}", ""]
    (d / "relationships.tmdl").write_text("\n".join(rel), encoding="utf-8")
    order = json.dumps(["_Measures"] + TABLES + ["DataFolder"], separators=(",", ":"))
    model = ["model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
             "\tsourceQueryCulture: en-US", "\tvalueFilterBehavior: independent", "\tdataAccessOptions",
             "\t\tlegacyRedirects", "\t\treturnErrorValuesAsNull", "",
             "annotation __PBI_TimeIntelligenceEnabled = 0", "", 'annotation PBI_ProTooling = ["DevMode"]', "",
             f"annotation PBI_QueryOrder = {order}", ""]
    model += [f"ref table {t}" for t in ["_Measures"] + TABLES] + ["", "ref cultureInfo en-US", ""]
    (d / "model.tmdl").write_text("\n".join(model), encoding="utf-8")
    (d / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1606\n\n", encoding="utf-8")
    (d / "cultures" / "en-US.tmdl").write_text("cultureInfo en-US\n\n", encoding="utf-8")
    (root / "definition.pbism").write_text(json.dumps({"version": "4.2", "settings": {}}, indent=2), encoding="utf-8")
    (root / ".platform").write_text(_platform("SemanticModel", MODEL_ID), encoding="utf-8")


def _platform(kind: str, logical_id: str) -> str:
    return json.dumps({"$schema": FABRIC + "gitIntegration/platformProperties/2.0.0/schema.json",
                       "metadata": {"type": kind, "displayName": NAME},
                       "config": {"version": "2.0", "logicalId": logical_id}}, indent=2)


# ------------------------------------------------------------------------------------------------ report

def _id(*parts: str) -> str:
    return hashlib.sha1(("coldchain/" + "/".join(parts)).encode()).hexdigest()[:20]


def _lit(v) -> dict:
    if isinstance(v, bool):
        return {"expr": {"Literal": {"Value": "true" if v else "false"}}}
    if isinstance(v, (int, float)):
        return {"expr": {"Literal": {"Value": f"{v}D"}}}
    return {"expr": {"Literal": {"Value": f"'{v}'"}}}


def M(name: str, label: str | None = None) -> tuple:
    return ("m", "_Measures", name, label)


def C(table: str, col: str, label: str | None = None) -> tuple:
    return ("c", table, col, label)


def _field(f: tuple) -> dict:
    key = "Measure" if f[0] == "m" else "Column"
    return {key: {"Expression": {"SourceRef": {"Entity": f[1]}}, "Property": f[2]}}


def _proj(f: tuple) -> dict:
    p = {"field": _field(f), "queryRef": f"{f[1]}.{f[2]}", "nativeQueryRef": f[2]}
    if f[3]:
        p["displayName"] = f[3]
    return p


def _literal(v) -> str:
    return f"{v}L" if isinstance(v, int) else f"'{v}'"


def _in_filter(table: str, col: str, values: list) -> dict:
    return {"Version": 2, "From": [{"Name": "t", "Entity": table, "Type": 0}],
            "Where": [{"Condition": {"In": {
                "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": col}}],
                "Values": [[{"Literal": {"Value": _literal(v)}}] for v in values]}}}]}


def visual(page, key, vtype, pos, roles=None, title=None, sort=None, objects=None, z=0, filters=None):
    x, y, w, h = pos
    v: dict = {"visualType": vtype}
    if roles:
        v["query"] = {"queryState": {r: {"projections": [_proj(f) for f in fs]} for r, fs in roles.items()}}
        if sort:
            v["query"]["sortDefinition"] = {"sort": [{"field": _field(sort[0]), "direction": sort[1]}],
                                            "isDefaultSort": True}
    if objects:
        v["objects"] = objects
    if title:
        v["visualContainerObjects"] = {"title": [{"properties": {"show": _lit(True), "text": _lit(title)}}],
                                       "subTitle": [{"properties": {"show": _lit(False)}}]}
    v["drillFilterOtherVisuals"] = True
    name = _id(page, key)
    body = {"$schema": VISUAL_SCHEMA, "name": name,
            "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z}, "visual": v}
    if filters:
        body["filterConfig"] = {"filters": [
            {"name": _id(page, key, "filter", str(i)), "field": _field(f), "type": "Categorical",
             "filter": _in_filter(f[1], f[2], vals)} for i, (f, vals) in enumerate(filters)]}
    return name, body


def textbox(page, key, pos, title, subtitle):
    paras = [{"textRuns": [{"value": title, "textStyle": {"fontSize": "20pt", "fontWeight": "bold"}}]},
             {"textRuns": [{"value": subtitle, "textStyle": {"fontSize": "10pt", "color": "#605E5C"}}]}]
    return visual(page, key, "textbox", pos, objects={"general": [{"properties": {"paragraphs": paras}}]})


def note(page, key, pos, heading, lines, z=60):
    paras = [{"textRuns": [{"value": heading, "textStyle": {"fontSize": "12pt", "fontWeight": "bold"}}]}]
    paras += [{"textRuns": [{"value": t, "textStyle": {"fontSize": "10pt"}}]} for t in lines]
    return visual(page, key, "textbox", pos, objects={"general": [{"properties": {"paragraphs": paras}}]}, z=z)


def slicer(page, key, pos, col, z, single=None):
    objects = {"data": [{"properties": {"mode": _lit("Dropdown")}}]}
    if single:
        objects["selection"] = [{"properties": {"singleSelect": _lit(True), "strictSingleSelect": _lit(True)}}]
        objects["general"] = [{"properties": {"filter": {"filter": _in_filter(col[1], col[2], [single])}}}]
    return visual(page, key, "slicer", pos, {"Values": [col]}, z=z, objects=objects)


CARD_LABELS = {"Product Above 8C": "Product above 8 C", "Fridge Days": "Fridge-days"}


def card_row(page, measures, y=145, x0=20, width=1240):
    w = (width - 10 * (len(measures) - 1)) // len(measures)
    return [visual(page, f"card{i}", "card", (x0 + i * (w + 10), y, w, 88), {"Values": [M(m, CARD_LABELS.get(m))]},
                   z=20 + i, objects={"labels": [{"properties": {"labelDisplayUnits": _lit(1)}}]})
            for i, m in enumerate(measures)]


LABELS = {"labels": [{"properties": {"show": _lit(True), "labelDisplayUnits": _lit(1)}}]}


def axis(start: float, end: float) -> dict:
    return {"valueAxis": [{"properties": {"start": _lit(start), "end": _lit(end)}}]}
METHOD = C("methods", "method", "Method")
FRIDGE = C("fridges", "fridge_id", "Fridge")


def pages() -> list:
    out = []

    p = _id("page", "fleet")
    vs = [textbox(p, "title", (20, 8, 1240, 66), "Cold Chain: Test Fleet",
                  "25 simulated pharmacy fridges over 14 days, held out from training. Probe readings carry real "
                  "sensor noise, faults and dropouts from the Intel Berkeley Research Lab deployment.")]
    vs.append(slicer(p, "fridge", (20, 78, 205, 58), FRIDGE, 10))
    vs.append(slicer(p, "type", (235, 78, 205, 58), C("incidents", "incident_type", "Incident type"), 11))
    vs += card_row(p, ["Fridges", "Fridge Days", "Incidents", "Breaches", "Sensor Faults", "Product Above 8C",
                       "Missing Readings"])
    vs.append(visual(p, "bytype", "clusteredBarChart", (20, 245, 400, 460),
                     {"Category": [C("incidents", "incident_type", "Incident type")], "Y": [M("Incidents")]},
                     title="Incidents by type", sort=(M("Incidents"), "Descending"), objects=LABELS, z=40))
    vs.append(visual(p, "list", "tableEx", (430, 245, 830, 460),
                     {"Values": [C("incidents", "fridge_id", "Fridge"), C("incidents", "incident_type", "Type"),
                                 C("incidents", "start_ts", "Started"), C("incidents", "breach_ts", "Product above 8 C"),
                                 C("incidents", "peak_c", "Peak air C"),
                                 C("incidents", "logger_lead_minutes", "Logger warning (min)"),
                                 C("incidents", "gbm_lead_minutes", "Model warning (min)")]},
                     title="Incidents (warning = minutes from first alarm to product breach)",
                     sort=(C("incidents", "start_ts"), "Ascending"), z=41))
    out.append((p, "Fleet", vs))

    p = _id("page", "methods")
    vs = [textbox(p, "title", (20, 8, 1240, 66), "Alarm Methods Compared",
                  "Logger rule: probe above 8 C for 10 minutes. Models run every minute on the last 120 minutes of "
                  "readings; thresholds were set on a separate validation fleet.")]
    vs.append(visual(p, "summary", "tableEx", (20, 85, 1240, 200),
                     {"Values": [METHOD, M("Detected Share", "Incidents detected"),
                                 M("Alarm Before Breach", "Alarm before breach"),
                                 M("Median Lead Minutes", "Median warning (min)"),
                                 M("False Alarms per Fridge Week", "False alarms per fridge-week"),
                                 M("Sensor Faults Flagged", "Sensor faults flagged")]},
                     title="Headline comparison on the test fleet", sort=(METHOD, "Ascending"), z=40,
                     objects={"total": [{"properties": {"totals": _lit(False)}}]}))
    vs.append(visual(p, "falsectx", "clusteredBarChart", (20, 295, 400, 410),
                     {"Category": [METHOD], "Y": [M("False Alarms")],
                      "Series": [C("alarms", "context", "What was happening")]},
                     title="False alarms by cause", sort=(METHOD, "Ascending"), z=41, objects=LABELS,
                     filters=[(C("alarms", "justified"), [0])]))
    vs.append(visual(p, "lead", "clusteredColumnChart", (430, 295, 410, 410),
                     {"Category": [C("method_by_incident", "incident_type", "Incident type")],
                      "Y": [M("Median Lead by Type", "Median warning (min)")], "Series": [METHOD]},
                     title="Median warning before breach by incident type", objects=LABELS, z=42))
    vs.append(visual(p, "detect", "clusteredColumnChart", (850, 295, 410, 410),
                     {"Category": [C("method_by_incident", "incident_type", "Incident type")],
                      "Y": [M("Detected Share by Type", "Detected")], "Series": [METHOD]},
                     title="Share of incidents detected by type", z=43))
    out.append((p, "Methods", vs))

    p = _id("page", "timeline")
    vs = [textbox(p, "title", (20, 8, 1240, 66), "Fridge Timeline",
                  "Pick a fridge. The probe reads the air; the product lags it by 30 to 60 minutes, so brief door and "
                  "defrost spikes in the air rarely put stock at risk.")]
    vs.append(slicer(p, "fridge", (20, 78, 205, 58), FRIDGE, 10, single="te-014"))
    vs += card_row(p, ["Incidents", "Sensor Faults", "Alarms", "False Alarms"], y=78, x0=235, width=1025)
    vs.append(visual(p, "temps", "lineChart", (20, 175, 1240, 270),
                     {"Category": [C("fridge_minute", "ts", "Time")],
                      "Y": [M("Reading C", "Probe reading C"), M("Air C", "Air C"), M("Product C", "Product C")]},
                     title="Temperatures by minute (safe range 2 to 8 C; faulty readings above 16 C run off the chart)",
                     sort=(C("fridge_minute", "ts"), "Ascending"), z=40, objects=axis(0, 16)))
    vs.append(visual(p, "probs", "lineChart", (20, 450, 620, 255),
                     {"Category": [C("fridge_minute", "ts", "Time")],
                      "Y": [M("P Excursion", "P(excursion)"), M("P Sensor Fault", "P(sensor fault)")]},
                     title="Gradient boosting probabilities (alarm threshold 0.98)",
                     sort=(C("fridge_minute", "ts"), "Ascending"), z=41, objects=axis(0, 1)))
    vs.append(visual(p, "alarms", "tableEx", (650, 450, 610, 255),
                     {"Values": [C("alarms", "ts", "Alarm time"), METHOD, C("alarms", "context", "What was happening"),
                                 C("alarms", "reading_c", "Reading C"), C("alarms", "product_temp_c", "Product C")]},
                     title="Alarms raised", sort=(C("alarms", "ts"), "Ascending"), z=42))
    out.append((p, "Fridge Timeline", vs))

    p = _id("page", "edge")
    vs = [textbox(p, "title", (20, 8, 1240, 66), "Edge Models",
                  "Size and speed after export. Timings are single-threaded on a laptop CPU, not a Raspberry Pi; "
                  "agreement compares the exported model with the training model on 57,509 test windows.")]
    fmt = C("edge_benchmark", "format", "Format")
    vs.append(visual(p, "size", "clusteredBarChart", (20, 85, 400, 300),
                     {"Category": [fmt], "Y": [M("Model Size KB", "Size (KB)")]}, title="Model file size (KB)",
                     sort=(M("Model Size KB"), "Descending"), objects=LABELS, z=40))
    vs.append(visual(p, "speed", "clusteredBarChart", (430, 85, 400, 300),
                     {"Category": [fmt], "Y": [M("Ms per Minute", "ms per reading")]},
                     title="Time per reading, including features (ms)",
                     sort=(M("Ms per Minute"), "Descending"), objects=LABELS, z=41))
    vs.append(visual(p, "acc", "clusteredBarChart", (840, 85, 420, 300),
                     {"Category": [fmt], "Y": [M("Window Accuracy", "Accuracy"), M("Agreement", "Agreement")]},
                     title="Window accuracy and agreement with the training model", objects=LABELS, z=42))
    vs.append(visual(p, "table", "tableEx", (20, 395, 810, 310),
                     {"Values": [C("edge_benchmark", "model", "Model"), fmt, C("edge_benchmark", "runtime", "Runtime"),
                                 C("edge_benchmark", "size_kb", "Size (KB)"),
                                 C("edge_benchmark", "ms_per_minute", "ms per reading"),
                                 C("edge_benchmark", "agreement_with_training_model", "Agreement"),
                                 C("edge_benchmark", "accuracy_on_windows", "Window accuracy")]},
                     title="Benchmark", z=43))
    vs.append(note(p, "replay", (840, 395, 420, 310), "Device replay (edge/monitor.py)", [
        "Replays test fridge te-014 one reading per minute, using the same feature and alarm code as the "
        "evaluation.",
        "Compressor failure: TEMPERATURE alarm 7 minutes after onset, while the probe still reads 6.79 C. "
        "The logger rule fired 48 minutes after onset.",
        "Sensor fault: SENSOR alert on the first 122.15 C readings, with no temperature alarm.",
        "The gradient-boosting model is the default on a Raspberry Pi. The int8 CNN (8.7 KB) suits a "
        "microcontroller."]))
    out.append((p, "Edge Models", vs))
    return out


def write_report(out: Path) -> None:
    root = out / f"{NAME}.Report"
    d = root / "definition" / "pages"
    d.mkdir(parents=True, exist_ok=True)
    ps = pages()
    for pid, display, vs in ps:
        (d / pid / "visuals").mkdir(parents=True, exist_ok=True)
        page = {"$schema": PAGE_SCHEMA, "name": pid, "displayName": display, "displayOption": "FitToPage",
                "height": 720, "width": 1280}
        (d / pid / "page.json").write_text(json.dumps(page, indent=2), encoding="utf-8")
        for name, body in vs:
            (d / pid / "visuals" / name).mkdir(exist_ok=True)
            (d / pid / "visuals" / name / "visual.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
    meta = {"$schema": PAGES_SCHEMA, "pageOrder": [p[0] for p in ps], "activePageName": ps[0][0]}
    (d / "pages.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = {"$schema": FABRIC + "item/report/definition/report/3.4.0/schema.json",
              "themeCollection": {"baseTheme": {"name": THEME, "reportVersionAtImport": {
                  "visual": "2.15.0", "report": "3.4.0", "page": "2.3.1"}, "type": "SharedResources"}},
              "objects": {"section": [{"properties": {"verticalAlignment": _lit("Top")}}]},
              "resourcePackages": [{"name": "SharedResources", "type": "SharedResources", "items": [
                  {"name": THEME, "path": f"BaseThemes/{THEME}.json", "type": "BaseTheme"}]}],
              "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized",
                           "defaultDrillFilterOtherVisuals": True, "allowChangeFilterTypes": True,
                           "useEnhancedTooltips": True, "useDefaultAggregateDisplayName": True},
              "linguisticSchemaSyncVersion": 2}
    (root / "definition" / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "definition" / "version.json").write_text(json.dumps(
        {"$schema": FABRIC + "item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"},
        indent=2), encoding="utf-8")
    (root / "definition.pbir").write_text(json.dumps(
        {"version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}}, indent=2),
        encoding="utf-8")
    (root / ".platform").write_text(_platform("Report", REPORT_ID), encoding="utf-8")
    (out / f"{NAME}.pbip").write_text(json.dumps(
        {"version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
         "settings": {"enableAutoRecovery": True}}, indent=2), encoding="utf-8")
    (out / ".gitignore").write_text("**/.pbi/localSettings.json\n**/.pbi/cache.abf\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the Power BI project")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--data-folder", default=DEFAULT_DATA_FOLDER, help="folder with the parquet exports")
    args = ap.parse_args()
    theme = Path(f"{NAME}.Report/StaticResources/SharedResources/BaseThemes/{THEME}.json")
    if args.out.resolve() != HERE:
        (args.out / theme).parent.mkdir(parents=True, exist_ok=True)
        (args.out / theme).write_bytes((HERE / theme).read_bytes())
    folder = args.data_folder.rstrip("\\/\"") + "\\"
    write_model(args.out, folder)
    write_report(args.out)
    print(f"wrote {NAME}.pbip project to {args.out}")


if __name__ == "__main__":
    main()
