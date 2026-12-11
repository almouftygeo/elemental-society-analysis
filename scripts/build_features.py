import json
import sqlite3
from pathlib import Path

import pandas as pd

from elemental_society_analysis.integration.feature_builder import FeatureBuilder


def load_from_raw_db(db_path: str):
    conn = sqlite3.connect(db_path)
    sensor_rows = conn.execute(
        "SELECT raw_json FROM raw_sensor_payload"
    ).fetchall()
    lab_rows = conn.execute(
        "SELECT raw_json FROM raw_lab_payload"
    ).fetchall()
    event_rows = conn.execute(
        "SELECT raw_json FROM raw_event_payload"
    ).fetchall()
    conn.close()

    sensor_df = pd.DataFrame([json.loads(r[0]) for r in sensor_rows])
    sensor_df = sensor_df.rename(columns={
        "tag": "sensor_id", "time": "event_time", "equipment": "equipment_id"
    })
    sensor_df["event_time"] = pd.to_datetime(sensor_df["event_time"])
    sensor_df["quality_status"] = "VALID"

    lab_df = pd.DataFrame([json.loads(r[0]) for r in lab_rows])
    lab_df = lab_df.rename(columns={
        "sample_time": "sample_time",
        "result_available_at": "result_available_at",
        "equipment": "equipment_id",
    })
    for col in ("sample_time", "result_available_at"):
        lab_df[col] = pd.to_datetime(lab_df[col])
    # Pivot: one row per sample with analyte columns
    lab_wide = lab_df.pivot_table(
        index=["sample_id", "sampling_point_id", "sample_time",
               "result_available_at", "equipment_id"],
        columns="analyte", values="value", aggfunc="first"
    ).reset_index()
    lab_wide = lab_wide.rename(columns={
        "sample_time": "sample_time",
        "result_available_at": "result_available_at",
    })

    event_df = pd.DataFrame([json.loads(r[0]) for r in event_rows])
    event_df = event_df.rename(columns={
        "time": "event_time", "equipment": "equipment_id", "type": "event_type"
    })
    event_df["event_time"] = pd.to_datetime(event_df["event_time"])

    return sensor_df, lab_wide, event_df


def main():
    db_path = "data/raw_db/maleg_raw.db"
    sensor_df, lab_df, event_df = load_from_raw_db(db_path)
    builder = FeatureBuilder(max_lab_age_hours=72.0)
    features = builder.build(sensor_df, lab_df, event_df)
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "ml_ready_features.csv", index=False)
    print(features.head())
    print(f"Saved {len(features)} rows to {out / 'ml_ready_features.csv'}")


if __name__ == "__main__":
    main()
# add_speaker_notes.py — run:  pip install python-pptx ;  python add_speaker_notes.py
from pptx import Presentation

SRC = "MALEG_4_0_Qualifications_Presentation (2).pptx"
DST = "MALEG_4_0_Qualifications_FINAL.pptx"

NOTES = {
0: """Good afternoon - Mohamed Abaker. My background is applied geology and geochemistry; my recent work has been geochemical data engineering in Python. MALEG 4.0 sits exactly at that intersection. So today: how I understand your research challenge, what I've already built for problems of the same type, and an honest mapping onto MALEG's needs. I'll say each thing once, and keep time for questions.""",
1: """TIMREX MSc - geochemical exploration coursework: fluid chemistry, circulation, deposition environments. Engineering physics = inversion/optimization - in miniature, what your optimizer does. Thesis: Li and REE in the Tokaj Mountains - Li-clay, secondary environments; hydrothermal alteration; precipitation and adsorption; field sampling, ICP-MS, compositional analysis. Third box is the bridge - the rest of this talk is that box, built out. Underline: my training is about how fluid chemistry changes along a path and what minerals do in response - that is also MALEG's question, at a different timescale.""",
2: """Understand the problem first - the build only matters if it answers the right question. Goal: more output, less scaling, risks within limits; how operating conditions shift brine chemistry. Challenge: multiple sources; measurements preserved AND connected to operating conditions; experiments + PHREEQC-class simulation; predictions vs observed states. Contribution column is deliberately specific. Bottom question = the one I'd work under. Read the group's twin paper and uncertainty-aware DNN - details for questions, not now.""",
3: """ESA grew from a practical problem - be specific: merged three thesis datasets, believed the correlations; supervisor pushed back; duplicate columns and silent imputation had manufactured them. Data fails quietly. Five stages (name them). Built: reusable interfaces, config-driven runs. Learned: separation of validation / transformation / analysis. Receipt: not a diagram - a repo with 48 passing tests, and a MALEG ingestion prototype already running (6 words only - full story on slide 7).""",
4: """Walk the three boxes in one breath each - then go deep on ONE thing: below-detection limits. '<0.5' is a bound, not zero, not missing. Careless substitution shifts correlations. Pipeline preserves value+flag+limit; decision downstream, documented. Zeros: CLR cannot accept them - documented methodological step, never silent. Motto: validate first, transform transparently, keep raw data available. Plant lab results will have exactly this problem.""",
5: """LOF asks a LOCAL question: unusual for its own neighbourhood, not the whole dataset - geology has populations. Sweeps = robustness, not tuning: a flag at only one configuration is an artefact. Honest box: 28 samples, 13 features, ONE flagged - exploratory, not proof. Screening tool; geology decides. Robustness receipt: same workflow on the public USGS Li-clay subset before thesis data - checksummed inputs. Next: broader benchmarking, Isolation Forest - development I'd continue at KIT. [VERIFY the flagged count against reports metrics.json - one number everywhere!]""",
6: """Do NOT read the table. Pattern: first four rows implemented (one clause each). Last two marked 'to develop' deliberately - then upgrade row 5 ONCE: first steps exist - MALEG ingestion prototype: sensor/lab/event adapters, append-only raw DB, time-aware joins with a no-leakage test; own config and demo script. Contract line verbatim: I distinguish clearly between what I have implemented and what I am ready to develop at KIT.""",
7: """Habits, not promises: understand first; inspect and validate datasets; reproducible Python steps - each already a habit (configs, tests, provenance). Development: SQL/time-series, thermodynamic + emulator interfaces, validation/benchmarking. Hold to the working approach on the slide. Last line matters: align first priorities with the team's current needs - roadmap serves the project.""",
8: """Do not re-list the three perspectives. One sentence: I once trusted a result that wasn't real - since then I've built tools that make sure what reaches a model deserves to be trusted. I'd like to build those for MALEG 4.0, with this team. Thank you - questions.""",
9: """[BACKUP - only if asked] Actual repository: top level separates source/tests/configs/data/reports; folder order inside the package IS the pipeline order; configs holds the LOF sweep + MALEG run; data holds the raw store; tests cover every layer. Offer to open it live.""",
}

FIXES = [("IP HREEQC", "PHREEQC"), ("IPREEQC", "PHREEQC"), ("?.", "?")]

def fix_text(tf):
    n = 0
    for p in tf.paragraphs:
        for r in p.runs:
            for old, new in FIXES:
                if old in r.text:
                    r.text = r.text.replace(old, new); n += 1
    return n

prs = Presentation(SRC)
print("Slides found:", len(prs.slides))
for i, slide in enumerate(prs.slides):
    title = ""
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            title = sh.text_frame.text.strip().split("\n")[0][:60]; break
    print(f"  [{i}] {title}")

confirm = input("\nMapping looks right? Type YES to write notes + fixes: ")
if confirm.strip().upper() == "YES":
    applied = fixed = 0
    for i, slide in enumerate(prs.slides):
        if i in NOTES:
            slide.notes_slide.notes_text_frame.text = NOTES[i]; applied += 1
        for sh in slide.shapes:
            if sh.has_text_frame:
                fixed += fix_text(sh.text_frame)
    prs.save(DST)
    print(f"Saved {DST}  |  notes on {applied} slides  |  {fixed} text fixes applied")
