"""Use quarantined intake fingerprints as overlap references without admitting them."""


def candidate_references(rows):
    return [
        {
            **row,
            "label": row["proposed_label"]
            or f"unmapped:{row['source']}:{row['source_label']}",
            "leaf": f"{row['source']}:{row['original_id']}"
            if row.get("original_id")
            else "",
            "official_split": row["source_split"]
            if row["source_split"] in {"val", "test"}
            else "",
            "split": "quarantine",
        }
        for row in rows
    ]
