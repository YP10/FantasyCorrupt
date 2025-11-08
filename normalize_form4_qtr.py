#!/usr/bin/env python3
# normalize_form4_qtr.py
#
# Usage:
#   python normalize_form4_qtr.py --data ./2025q2 --out normalized_insider_trades_2025q2.csv
#
# What it does:
# - Reads SEC Form 4 bulk TSVs from a quarter folder (SUBMISSION, REPORTINGOWNER,
#   NONDERIV_TRANS, DERIV_TRANS, ...).
# - Normalizes NON-derivative and DERIVATIVE transactions into one tidy CSV.
# - Merges issuer metadata (from SUBMISSION) and reporting owner ident (from REPORTINGOWNER).
# - Case-insensitive column handling, robust to minor schema casing changes.

import argparse
from pathlib import Path
import pandas as pd

# --------------------------
# Helpers
# --------------------------

def read_tsv_ci(path: Path, needed: list[str] | None = None) -> pd.DataFrame:
    """
    Read a TSV with case-insensitive 'usecols' matching.
    If 'needed' is provided, we will:
      - Read header only
      - Build a mapping from requested names (any case) to actual columns by case-insensitive match
      - Re-read the file with 'usecols' set to actual names
    Returns df with original column names, PLUS a lowercase alias index for easy access via col_ci().
    """
    # First pass: get columns
    head = pd.read_csv(path, sep="\t", dtype=str, nrows=0, engine="python")
    actual_cols = list(head.columns)

    if needed is None:
        usecols = actual_cols
    else:
        # Build case-insensitive map
        lower_map = {c.lower(): c for c in actual_cols}
        usecols = []
        for want in needed:
            key = want.lower()
            if key in lower_map:
                usecols.append(lower_map[key])
        # It's okay if some requested columns are missing (future-proof),
        # we just won't include them.
        if not usecols:
            # If literally none found, still read whole file minimally to avoid crash
            usecols = actual_cols

    df = pd.read_csv(path, sep="\t", dtype=str, usecols=usecols, engine="python", low_memory=True)
    # attach a lowercase index for cheap case-insensitive lookup
    df.columns = pd.Index(df.columns)  # keep original casing
    df.attrs["__lower_map__"] = {c.lower(): c for c in df.columns}
    return df


def col_ci(df: pd.DataFrame, name: str) -> str | None:
    """Return the actual column name in df matching 'name' case-insensitively, or None."""
    m = df.attrs.get("__lower_map__", {})
    return m.get(name.lower())


def get_ci(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a series for column 'name' case-insensitively; if missing, returns empty series of ''."""
    c = col_ci(df, name)
    if c is None:
        return pd.Series([""] * len(df), index=df.index, dtype="string")
    return df[c].astype("string")


def coalesce(*series: pd.Series) -> pd.Series:
    """First-non-null/non-empty coalesce for string series."""
    out = None
    for s in series:
        s_ = s.fillna("").astype("string")
        out = s_ if out is None else out.mask(out.str.len() > 0, out).where(out.str.len() > 0, s_)
    return out if out is not None else pd.Series(dtype="string")


# --------------------------
# Normalization
# --------------------------

def normalize_quarter(folder: Path) -> pd.DataFrame:
    # --- Read minimal metadata from SUBMISSION ---
    sub_need = [
        "ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT",
        "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL",
        "REMARKS"
    ]
    sub = read_tsv_ci(folder / "SUBMISSION.tsv", needed=sub_need)
    meta = pd.DataFrame({
        "accession_number": get_ci(sub, "ACCESSION_NUMBER"),
        "filing_date":      get_ci(sub, "FILING_DATE"),
        "period_of_report": get_ci(sub, "PERIOD_OF_REPORT"),
        "issuer_cik":       get_ci(sub, "ISSUERCIK"),
        "issuer_name":      get_ci(sub, "ISSUERNAME"),
        "issuer_symbol":    get_ci(sub, "ISSUERTRADINGSYMBOL"),
        "submission_remarks": get_ci(sub, "REMARKS"),
    }).drop_duplicates("accession_number")

    # --- Reporting owner (flatten basic identity/relationship flags) ---
    # Note: multiple rows per accession → we will aggregate names/flags into pipe-joined strings.
    ro_need = [
        "ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME",
        "ISDIRECTOR", "ISOFFICER", "ISTENPERCENTOWNER", "ISOTHER",
        "OFFICERTITLE"
    ]
    ro = read_tsv_ci(folder / "REPORTINGOWNER.tsv", needed=ro_need)
    ro_df = pd.DataFrame({
        "accession_number": get_ci(ro, "ACCESSION_NUMBER"),
        "owner_cik":        get_ci(ro, "RPTOWNERCIK"),
        "owner_name":       get_ci(ro, "RPTOWNERNAME"),
        "is_director":      get_ci(ro, "ISDIRECTOR"),
        "is_officer":       get_ci(ro, "ISOFFICER"),
        "is_ten_percent":   get_ci(ro, "ISTENPERCENTOWNER"),
        "is_other":         get_ci(ro, "ISOTHER"),
        "officer_title":    get_ci(ro, "OFFICERTITLE"),
    })
    # aggregate per accession
    agg = (ro_df.groupby("accession_number", dropna=False)
                 .agg(lambda s: "|".join(sorted(set([x for x in s.astype(str) if x not in (None, "nan", "")]))))
                 .reset_index())
    # rename to avoid collisions
    agg = agg.rename(columns={
        "owner_cik": "owner_ciks",
        "owner_name": "owner_names",
        "is_director": "any_is_director",
        "is_officer": "any_is_officer",
        "is_ten_percent": "any_is_ten_percent",
        "is_other": "any_is_other",
        "officer_title": "officer_titles",
    })

    # --- Footnotes (map accession -> set of footnote IDs) ---
    fn_need = ["ACCESSION_NUMBER", "FOOTNOTE_ID"]
    try:
        fn = read_tsv_ci(folder / "FOOTNOTES.tsv", needed=fn_need)
        foot = (pd.DataFrame({
                    "accession_number": get_ci(fn, "ACCESSION_NUMBER"),
                    "footnote_id":      get_ci(fn, "FOOTNOTE_ID")
                })
                .dropna(subset=["accession_number"])
                .groupby("accession_number")["footnote_id"]
                .agg(lambda s: "|".join(sorted(set([x for x in s if x]))))
                .reset_index()
               )
    except FileNotFoundError:
        foot = pd.DataFrame(columns=["accession_number", "footnote_id"])

    # --- NON-DERIVATIVE transactions ---
    nd_need = [
        "ACCESSION_NUMBER", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE",
        "EQUITY_SWAP_INVOLVED", "TRANS_ACQD_DISP_CD",
        "TRANS_SHRS", "TRANS_PRICEPERSH",
        "SHRS_OWND_FOLWNG_TRANS", "VALU_OWND_FOLWNG_TRANS",
        "DIRECT_INDIRECT_OWNERSHIP", "NATURE_OF_OWNERSHIP"
    ]
    nd = read_tsv_ci(folder / "NONDERIV_TRANS.tsv", needed=nd_need)
    nd_norm = pd.DataFrame({
        "accession_number":        get_ci(nd, "ACCESSION_NUMBER"),
        "is_derivative":           pd.Series(["N"] * len(nd), dtype="string"),
        "security_title":          get_ci(nd, "SECURITY_TITLE"),
        "transaction_date":        get_ci(nd, "TRANS_DATE"),
        "transaction_code":        get_ci(nd, "TRANS_CODE"),
        "equity_swap_involved":    get_ci(nd, "EQUITY_SWAP_INVOLVED"),
        "acq_dispose_code":        get_ci(nd, "TRANS_ACQD_DISP_CD"),
        "transaction_shares":      get_ci(nd, "TRANS_SHRS"),
        "transaction_price_per_sh":get_ci(nd, "TRANS_PRICEPERSH"),
        "post_txn_shares_owned":   get_ci(nd, "SHRS_OWND_FOLWNG_TRANS"),
        "post_txn_value_owned":    get_ci(nd, "VALU_OWND_FOLWNG_TRANS"),
        "direct_or_indirect":      get_ci(nd, "DIRECT_INDIRECT_OWNERSHIP"),
        "nature_of_ownership":     get_ci(nd, "NATURE_OF_OWNERSHIP"),
        # place-holders for derivative-only fields so we can concat later
        "conversion_or_exercise_price": pd.Series([""]*len(nd), dtype="string"),
        "exercise_date":                pd.Series([""]*len(nd), dtype="string"),
        "expiration_date":              pd.Series([""]*len(nd), dtype="string"),
        "underlying_title":             pd.Series([""]*len(nd), dtype="string"),
        "underlying_shares":            pd.Series([""]*len(nd), dtype="string"),
    })

    # --- DERIVATIVE transactions ---
    d_need = [
        "ACCESSION_NUMBER", "DERIV_SEC_TITLE",
        "CONV_EXERCISE_PRICE", "EXER_DATE", "EXPIRATION_DATE",
        "UNDERLYING_SECURITY_TITLE", "UNDERLYING_SHARES",
        "TRANS_DATE", "TRANS_CODE", "EQUITY_SWAP_INVOLVED", "TRANS_ACQD_DISP_CD",
        "TRANS_SHRS", "TRANS_PRICEPERSH",
        "SHRS_OWND_FOLWNG_TRANS", "VALU_OWND_FOLWNG_TRANS",
        "DIRECT_INDIRECT_OWNERSHIP", "NATURE_OF_OWNERSHIP"
    ]
    d = read_tsv_ci(folder / "DERIV_TRANS.tsv", needed=d_need)
    d_norm = pd.DataFrame({
        "accession_number":        get_ci(d, "ACCESSION_NUMBER"),
        "is_derivative":           pd.Series(["Y"] * len(d), dtype="string"),
        "security_title":          get_ci(d, "DERIV_SEC_TITLE"),
        "transaction_date":        get_ci(d, "TRANS_DATE"),
        "transaction_code":        get_ci(d, "TRANS_CODE"),
        "equity_swap_involved":    get_ci(d, "EQUITY_SWAP_INVOLVED"),
        "acq_dispose_code":        get_ci(d, "TRANS_ACQD_DISP_CD"),
        "transaction_shares":      get_ci(d, "TRANS_SHRS"),
        "transaction_price_per_sh":get_ci(d, "TRANS_PRICEPERSH"),
        "post_txn_shares_owned":   get_ci(d, "SHRS_OWND_FOLWNG_TRANS"),
        "post_txn_value_owned":    get_ci(d, "VALU_OWND_FOLWNG_TRANS"),
        "direct_or_indirect":      get_ci(d, "DIRECT_INDIRECT_OWNERSHIP"),
        "nature_of_ownership":     get_ci(d, "NATURE_OF_OWNERSHIP"),
        "conversion_or_exercise_price": get_ci(d, "CONV_EXERCISE_PRICE"),
        "exercise_date":                get_ci(d, "EXER_DATE"),
        "expiration_date":              get_ci(d, "EXPIRATION_DATE"),
        "underlying_title":             get_ci(d, "UNDERLYING_SECURITY_TITLE"),
        "underlying_shares":            get_ci(d, "UNDERLYING_SHARES"),
    })

    # Stack transactions
    tx = pd.concat([nd_norm, d_norm], ignore_index=True)

    # Merge meta + owners + footnotes
    out = (tx.merge(meta, on="accession_number", how="left")
             .merge(agg,  on="accession_number", how="left")
             .merge(foot, on="accession_number", how="left"))

    # Light cleanup
    # Calculate simple transaction notional if shares & price are numeric
    def safe_float(s: pd.Series) -> pd.Series:
        return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")

    shares = safe_float(out["transaction_shares"].astype("string"))
    price  = safe_float(out["transaction_price_per_sh"].astype("string"))
    out["transaction_notional"] = (shares * price).round(2)

    # Consistent column order
    col_order = [
        "accession_number",
        "filing_date", "period_of_report",
        "issuer_cik", "issuer_name", "issuer_symbol",
        "owner_ciks", "owner_names",
        "any_is_director", "any_is_officer", "any_is_ten_percent", "any_is_other", "officer_titles",
        "is_derivative", "security_title",
        "transaction_date", "transaction_code", "acq_dispose_code", "equity_swap_involved",
        "transaction_shares", "transaction_price_per_sh", "transaction_notional",
        "post_txn_shares_owned", "post_txn_value_owned",
        "direct_or_indirect", "nature_of_ownership",
        "conversion_or_exercise_price", "exercise_date", "expiration_date",
        "underlying_title", "underlying_shares",
        "footnote_id", "submission_remarks",
    ]
    # keep only columns that exist
    col_order = [c for c in col_order if c in out.columns]
    out = out[col_order].copy()

    # Sort by filing date then accession for readability
    out = out.sort_values(["filing_date", "accession_number", "transaction_date"], na_position="last")
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to quarter folder containing TSVs")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    folder = Path(args.data)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    df = normalize_quarter(folder)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    print(f"Wrote {len(df):,} rows to {outp}")


if __name__ == "__main__":
    main()
