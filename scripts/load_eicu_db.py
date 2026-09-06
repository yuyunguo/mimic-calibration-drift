"""
Load eICU Collaborative Research Database 2.0 into PostgreSQL.

Connects to a PostgreSQL server (configured via MIMIC_DB_HOST etc.), creates
the 'eicu' database, and loads the six tables needed for the architecture
replication analysis using server-side COPY FROM (no SSH required).

CSV source: set via the EICU_RAW_DATA_DIR environment variable; obtain the
raw files from PhysioNet (https://physionet.org/content/eicu-crd/2.0/) under
a completed data use agreement.
Target tables: patient, hospital, diagnosis, vitalperiodic, vitalaperiodic, lab

Usage:
    export MIMIC_DB_HOST=localhost MIMIC_DB_USER=postgres MIMIC_DB_PASSWORD=... EICU_RAW_DATA_DIR=/path/to/eicu-crd-2.0
    uv run python scripts/load_eicu_db.py
"""

from __future__ import annotations
import os

import time
from typing import NamedTuple

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

# ── connection ───────────────────────────────────────────────────────────────

PG_BASE = dict(host=os.environ.get("MIMIC_DB_HOST", "localhost"), port=5432, user=os.environ.get("MIMIC_DB_USER", "postgres"),
               password=os.environ["MIMIC_DB_PASSWORD"], connect_timeout=30)
EICU_DB  = "eicu"
CSV_DIR  = os.environ["EICU_RAW_DATA_DIR"]


# ── table definitions ────────────────────────────────────────────────────────

class TableDef(NamedTuple):
    name: str
    ddl: str
    csv_file: str
    indexes: list[str]


TABLES: list[TableDef] = [

    TableDef(
        name="hospital",
        ddl="""
        CREATE TABLE IF NOT EXISTS hospital (
            hospitalid           INTEGER PRIMARY KEY,
            hospitalsystemid     INTEGER,
            region               VARCHAR(25),
            numberofbeds         INTEGER,
            teachingstatus       VARCHAR(5),
            numbedscategory      VARCHAR(25)
        )""",
        csv_file="hospital.csv",
        indexes=[],
    ),

    TableDef(
        name="patient",
        ddl="""
        CREATE TABLE IF NOT EXISTS patient (
            patientunitstayid        INTEGER PRIMARY KEY,
            patienthealthsystemstayid INTEGER,
            gender                   VARCHAR(25),
            age                      VARCHAR(10),
            ethnicity                VARCHAR(50),
            hospitalid               INTEGER,
            wardid                   INTEGER,
            apacheadmissiondx        TEXT,
            admissionheight          NUMERIC,
            admissionweight          NUMERIC,
            dischargeweight          NUMERIC,
            hospitaladmittime24      VARCHAR(10),
            hospitaladmitoffset      INTEGER,
            hospitaladmitsource      VARCHAR(30),
            hospitaldischargeyear    SMALLINT,
            hospitaldischargeoffset  INTEGER,
            hospitaldischargelocation VARCHAR(30),
            hospitaldischargestatus  VARCHAR(10),
            unittype                 VARCHAR(50),
            unitadmittime24          VARCHAR(10),
            unitadmitsource          VARCHAR(30),
            unitvisitnumber          INTEGER,
            unitstaytype             VARCHAR(15),
            uniquepid                VARCHAR(10),
            unitdischargeoffset      INTEGER,
            unitdischargestatus      VARCHAR(10)
        )""",
        csv_file="patient.csv",
        indexes=[
            "CREATE INDEX IF NOT EXISTS idx_patient_hospitalid "
            "ON patient(hospitalid)",
            "CREATE INDEX IF NOT EXISTS idx_patient_uniquepid "
            "ON patient(uniquepid)",
        ],
    ),

    TableDef(
        name="diagnosis",
        ddl="""
        CREATE TABLE IF NOT EXISTS diagnosis (
            diagnosisid          INTEGER PRIMARY KEY,
            patientunitstayid    INTEGER,
            activeupondischarge  VARCHAR(5),
            diagnosisoffset      INTEGER,
            diagnosisstring      TEXT,
            icd9code             VARCHAR(100),
            diagnosispriority    VARCHAR(20)
        )""",
        csv_file="diagnosis.csv",
        indexes=[
            "CREATE INDEX IF NOT EXISTS idx_diagnosis_stayid "
            "ON diagnosis(patientunitstayid)",
        ],
    ),

    TableDef(
        name="vitalperiodic",
        ddl="""
        CREATE TABLE IF NOT EXISTS vitalperiodic (
            vitalperiodid        BIGINT PRIMARY KEY,
            patientunitstayid    INTEGER,
            observationoffset    INTEGER,
            temperature          NUMERIC,
            sao2                 INTEGER,
            heartrate            INTEGER,
            respiration          INTEGER,
            cvp                  INTEGER,
            etco2                INTEGER,
            systemicsystolic     INTEGER,
            systemicdiastolic    INTEGER,
            systemicmean         INTEGER,
            pasystolic           INTEGER,
            padiastolic          INTEGER,
            pamean               INTEGER,
            st1                  NUMERIC,
            st2                  NUMERIC,
            st3                  NUMERIC,
            icp                  INTEGER,
            lasp                 INTEGER
        )""",
        csv_file="vitalPeriodic.csv",
        indexes=[
            "CREATE INDEX IF NOT EXISTS idx_vitalperiodic_stayid "
            "ON vitalperiodic(patientunitstayid)",
        ],
    ),

    TableDef(
        name="vitalaperiodic",
        ddl="""
        CREATE TABLE IF NOT EXISTS vitalaperiodic (
            vitalaperiodid       BIGINT PRIMARY KEY,
            patientunitstayid    INTEGER,
            observationoffset    INTEGER,
            noninvasivesystolic  INTEGER,
            noninvasivediastolic INTEGER,
            noninvasivemean      INTEGER,
            paop                 INTEGER,
            cardiacoutput        NUMERIC,
            cardiacinput         NUMERIC,
            svr                  INTEGER,
            svri                 INTEGER,
            pvr                  INTEGER,
            pvri                 INTEGER
        )""",
        csv_file="vitalAperiodic.csv",
        indexes=[
            "CREATE INDEX IF NOT EXISTS idx_vitalaperiodic_stayid "
            "ON vitalaperiodic(patientunitstayid)",
        ],
    ),

    TableDef(
        name="lab",
        ddl="""
        CREATE TABLE IF NOT EXISTS lab (
            labid                   BIGINT PRIMARY KEY,
            patientunitstayid       INTEGER,
            labresultoffset         INTEGER,
            labtypeid               INTEGER,
            labname                 VARCHAR(256),
            labresult               NUMERIC,
            labresulttext           VARCHAR(256),
            labmeasurenamesystem    VARCHAR(256),
            labmeasurenameinterface VARCHAR(256)
        )""",
        csv_file="lab.csv",
        indexes=[
            "CREATE INDEX IF NOT EXISTS idx_lab_stayid "
            "ON lab(patientunitstayid)",
            "CREATE INDEX IF NOT EXISTS idx_lab_name "
            "ON lab(labname)",
        ],
    ),
]


# ── helpers ──────────────────────────────────────────────────────────────────

def create_database() -> None:
    conn = psycopg2.connect(**PG_BASE, dbname="postgres")
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (EICU_DB,))
    if cur.fetchone():
        print(f"  Database '{EICU_DB}' already exists — skipping create.")
    else:
        cur.execute(f"CREATE DATABASE {EICU_DB}")
        print(f"  Database '{EICU_DB}' created.")
    conn.close()


def row_count(cur: "psycopg2.cursor", table: str) -> int:
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    return cur.fetchone()[0]


def load_table(conn: "psycopg2.connection", t: TableDef) -> None:
    cur = conn.cursor()
    csv_path = f"{CSV_DIR}/{t.csv_file}"

    # Check if already populated
    try:
        n = row_count(cur, t.name)
        if n > 0:
            print(f"  {t.name}: already has {n:,} rows — skipping COPY.")
            conn.rollback()
            return
    except Exception:
        conn.rollback()

    print(f"  {t.name}: creating table …")
    cur.execute(t.ddl)

    print(f"  {t.name}: loading from {csv_path} …")
    t0 = time.time()
    cur.execute(
        f"COPY {t.name} FROM %s CSV HEADER NULL ''",
        (csv_path,),
    )
    n = row_count(cur, t.name)
    elapsed = time.time() - t0
    print(f"  {t.name}: {n:,} rows loaded in {elapsed:.1f}s")

    for idx_sql in t.indexes:
        print(f"  {t.name}: building index …")
        cur.execute(idx_sql)

    conn.commit()
    cur.close()


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=== eICU DB loader ===\n")

    print("Step 1: Create database")
    create_database()

    print("\nStep 2: Load tables")
    conn = psycopg2.connect(**PG_BASE, dbname=EICU_DB)
    for t in TABLES:
        load_table(conn, t)
    conn.close()

    print("\nStep 3: Verify row counts")
    conn = psycopg2.connect(**PG_BASE, dbname=EICU_DB)
    cur = conn.cursor()
    for t in TABLES:
        n = row_count(cur, t.name)
        print(f"  {t.name:<20} {n:>10,} rows")
    conn.close()

    print("\nDone. eICU database ready.")


if __name__ == "__main__":
    main()
