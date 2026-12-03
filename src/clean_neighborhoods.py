import csv
from collections import Counter
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"
output_folder = data_folder / "processed"
output_folder.mkdir(exist_ok=True)

# Exact request types per extract (spec Section 4). Extra pothole variants are excluded.
files = {
    "pothole_repair.csv": {
        "Request for Pothole Repair",
        "Pothole Repair (Internal)",
        "BWSC Pothole",
    },
    "street_cleaning.csv": {"Requests for Street Cleaning"},
    "missed_trash.csv": {"Missed Trash/Recycling/Yard Waste/Bulk Item"},
}

# Merge legacy aliases into the canonical neighborhoods (applies to every year).
aliases = {
    "Allston": "Allston / Brighton",
    "Brighton": "Allston / Brighton",
    "Mattapan": "Greater Mattapan",
    "South Boston": "South Boston / South Boston Waterfront",
}

# Out of project scope: blank, generic "Boston", and sparse Chestnut Hill.
drop_reasons = {"": "blank", "Boston": "boston", "Chestnut Hill": "chestnut_hill"}

vocabulary = {
    "Allston / Brighton",
    "Back Bay",
    "Beacon Hill",
    "Charlestown",
    "Dorchester",
    "Downtown / Financial District",
    "East Boston",
    "Fenway / Kenmore / Audubon Circle / Longwood",
    "Greater Mattapan",
    "Hyde Park",
    "Jamaica Plain",
    "Mission Hill",
    "Roslindale",
    "Roxbury",
    "South Boston / South Boston Waterfront",
    "South End",
    "West Roxbury",
}

for name, allowed_types in files.items():
    kept = Counter()           # kept rows per year
    dropped = Counter()        # (reason, year) -> rows
    merged = Counter()         # raw alias label -> rows renamed
    seen_labels = set()
    tmp_path = output_folder / (name + ".tmp")

    with (data_folder / name).open(encoding="utf-8", newline="") as source, \
         tmp_path.open("w", encoding="utf-8", newline="") as output:
        reader = csv.reader(source)
        writer = csv.writer(output)
        header = next(reader)
        type_col = header.index("type")
        hood_col = header.index("neighborhood")
        date_col = header.index("open_dt")
        writer.writerow(header)

        for row in reader:
            year = row[date_col][:4]

            if row[type_col].strip() not in allowed_types:
                dropped[("other_type", year)] += 1
                continue

            hood = row[hood_col].strip()
            if hood in drop_reasons:
                dropped[(drop_reasons[hood], year)] += 1
                continue

            if hood in aliases:
                merged[hood] += 1
                hood = aliases[hood]

            seen_labels.add(hood)
            row[hood_col] = hood
            writer.writerow(row)
            kept[year] += 1

    # Fail loudly if anything outside the 17 canonical labels survived.
    unexpected = seen_labels - vocabulary
    if unexpected:
        tmp_path.unlink()
        raise SystemExit(f"{name}: unexpected neighborhood labels: {sorted(unexpected)}")
    missing = vocabulary - seen_labels
    if missing:
        print(f"WARNING {name}: no rows for {sorted(missing)}")

    tmp_path.replace(output_folder / name)

    print(f"\n{name}: kept {sum(kept.values())}")
    for reason in ["other_type", "blank", "boston", "chestnut_hill"]:
        total = sum(n for (r, _), n in dropped.items() if r == reason)
        print(f"  dropped {reason}: {total}")
    print(f"  merged aliases: {dict(merged)}")
    print("  dropped by year (boston):",
          {y: n for (r, y), n in sorted(dropped.items(), key=lambda kv: kv[0][1]) if r == "boston"})