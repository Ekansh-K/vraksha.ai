from cropcare.external import decontaminate
from cropcare.intake_reference import candidate_references


def test_candidate_fingerprints_work_as_references_and_preserve_raw_rows():
    candidate = {
        "proposed_label": "a",
        "source": "new",
        "source_label": "A",
        "source_split": "test",
        "original_id": "leaf-1",
        "sha256": "abcd",
        "dhash": "0000000000000000",
        "split": "quarantine",
    }
    normalized = candidate_references([candidate])
    assert "leaf" not in candidate
    assert normalized[0]["leaf"] == "new:leaf-1"
    assert normalized[0]["official_split"] == "test"
    checked, reasons = decontaminate(normalized, [{**normalized[0], "source": "other"}])
    assert checked[0]["split"] == "quarantine"
    assert reasons == {"overlap_with_existing_data": 1}
