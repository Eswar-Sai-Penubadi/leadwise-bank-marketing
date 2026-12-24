"""Acquire the ordered UCI release, validate it, and train once."""

from pathlib import Path
import io, zipfile, sqlite3, logging, json, hashlib, urllib.request
import pandas as pd
import joblib
from src.scoring import train

HOME = Path(__file__).resolve().parents[1]
CSV = HOME / "data/raw/bank-additional-full.csv"
DB = HOME / "database/marketing.sqlite"
MODEL = HOME / "models/leadwise.joblib"
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
COLS = "age job marital education default housing loan contact month day_of_week duration campaign pdays previous poutcome emp.var.rate cons.price.idx cons.conf.idx euribor3m nr.employed y".split()


def extract(content: bytes, depth=0) -> bytes:
    """Read only the expected file without writing archive-controlled paths."""
    if len(content) > 20_000_000 or depth > 2:
        raise ValueError("Unexpected archive size or depth")
    if not content.startswith(b"PK"):
        return content
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for choice in (CSV.name, "bank-additional.zip"):
            for info in z.infolist():
                if Path(info.filename).name == choice and info.file_size < 20_000_000:
                    return extract(z.read(info), depth + 1)
    raise ValueError("Select the UCI bank marketing ZIP or bank-additional-full.csv")


def validate(content: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(content), sep=";")
    if frame.columns.tolist() != COLS or len(frame) != 41188:
        raise ValueError("Expected 41,188 ordered observations and 20 inputs plus y.")
    if set(frame.y) != {"no", "yes"} or frame.isna().any().any():
        raise ValueError("Missing cells or invalid outcomes in source")
    for c in "age campaign duration pdays previous emp.var.rate cons.price.idx cons.conf.idx euribor3m nr.employed".split():
        frame[c] = pd.to_numeric(frame[c], errors="raise")
    if not frame.age.between(17, 98).all() or frame.campaign.min() < 1:
        raise ValueError("Invalid age or contact count")
    if (
        hashlib.sha256(content).hexdigest()
        != "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
    ):
        raise ValueError(
            "File differs from the original ordered UCI release. Import the unedited ZIP."
        )
    return frame


def prepare(content=None, force=False):
    for d in [CSV.parent, MODEL.parent, DB.parent, HOME / "reports"]:
        d.mkdir(parents=True, exist_ok=True)
    if content is None and CSV.exists():
        content = CSV.read_bytes()
    archive = CSV.parent / "uci.zip"
    if content is None and archive.is_file():
        try:
            content = extract(archive.read_bytes())
        except (ValueError, zipfile.BadZipFile):
            logging.warning("Unusable local archive, retrying the official site")
    if content is None:
        logging.info("Retrieving UCI archive")
        with urllib.request.urlopen(URL, timeout=35) as response:
            content = response.read(20_000_001)
    raw = extract(content)
    df = validate(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if CSV.exists() and raw != CSV.read_bytes():
        raise ValueError(
            "Original data preserved. Use a fresh project for a different release."
        )
    CSV.write_bytes(raw)
    if MODEL.exists() and DB.exists() and not force:
        return
    quality = pd.DataFrame(
        {
            "missing": df.isna().sum(),
            "unknown": df.eq("unknown").sum(),
            "distinct": df.nunique(),
        }
    )
    quality.to_csv(HOME / "reports/quality.csv")
    logging.info("Fitting chronologically on %s observations", len(df))
    result, leads, metrics, importance = train(df)
    with sqlite3.connect(DB) as con:
        for name, frame in [
            ("campaign", df),
            ("scores", leads),
            ("evaluation", metrics),
            ("importance", importance),
        ]:
            frame.to_sql(name, con, index=False, if_exists="replace")
        con.execute("CREATE UNIQUE INDEX idx_lead ON scores(lead)")
    for label, frame in [
        ("evaluation", metrics),
        ("feature_importance", importance),
        ("priorities", leads),
    ]:
        frame.to_csv(HOME / f"reports/{label}.csv", index=False)
    joblib.dump(result, MODEL.with_suffix(".tmp"), compress=3)
    MODEL.with_suffix(".tmp").replace(MODEL)
    summary = dict(
        sha256=digest,
        rows=len(df),
        duplicates=int(df.duplicated().sum()),
        positives=int(df.y.eq("yes").sum()),
        model=result["name"],
        split=result["split"],
    )
    (HOME / "reports/run.json").write_text(json.dumps(summary, indent=2))
    print(summary, metrics.round(4).to_string(index=False), sep="\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import sys

    try:
        prepare(force="--retrain" in sys.argv)
    except OSError as error:
        if CSV.exists():
            raise
        print(
            f"UCI download unavailable ({error}). Import the official ZIP from the dashboard."
        )
