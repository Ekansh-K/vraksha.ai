import csv
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from cropcare.catalog import CATALOG
from cropcare.external import decontaminate, paired_accuracy_change
from cropcare.models import transform
from PIL import Image

from cropcare import external
from cropcare.data import FIELDS, manifest_digest


def test_external_evaluation_can_repeat_without_overwriting_provenance(
    tmp_path, monkeypatch
):
    reference = tmp_path / "training.csv"
    reference.write_text("training-manifest-identity")
    manifest = tmp_path / "evaluation.csv"
    labels = sorted(CATALOG)[:2]
    image = tmp_path / "leaf.png"
    Image.new("RGB", (100, 100), "green").save(image)
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for i, label in enumerate(labels):
            writer.writerow(
                {
                    "path": str(image),
                    "label": label,
                    "crop": CATALOG[label]["crop"],
                    "source": "plantwild_v2",
                    "split": "test",
                    "group": str(i),
                }
            )
    provenance = {
        "reference_manifest": manifest_digest(reference),
        "external_manifest": manifest_digest(manifest),
    }
    provenance_path = manifest.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance))
    bundle = tmp_path / "model.pt"
    torch.save(
        {"training_manifest": manifest_digest(reference), "version": "tiny"}, bundle
    )
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
    )
    monkeypatch.setattr(
        external,
        "Predictor",
        lambda path: SimpleNamespace(
            model=model,
            version="tiny",
            labels=labels,
            threshold=1.01,
            preprocess=transform(),
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loader = external.DataLoader
    monkeypatch.setattr(
        external,
        "DataLoader",
        lambda dataset, **kwargs: loader(dataset, batch_size=2, num_workers=0),
    )
    output = tmp_path / "evaluation.json"
    for _ in range(2):
        report = external.evaluate_external(reference, manifest, [bundle], output)
        assert report["models"]["tiny"]["test"]["plantwild_v2/all"]["samples"] == 2
        assert json.loads(provenance_path.read_text()) == provenance
    expanded = tmp_path / "expanded.csv"
    expanded.write_text("a-new-audited-training-manifest")
    with pytest.raises(ValueError, match="not been audited"):
        external.evaluate_external(
            expanded, manifest, [bundle], tmp_path / "unaudited.json"
        )
    expansion = {
        "manifest_digest": manifest_digest(expanded),
        "parent_manifest": str(reference),
        "parent_digest": manifest_digest(reference),
        "protected_digest": manifest_digest(manifest),
    }
    expanded.with_suffix(".provenance.json").write_text(json.dumps(expansion))
    report = external.evaluate_external(
        expanded, manifest, [bundle], tmp_path / "audited.json"
    )
    assert report["models"]["tiny"]["test"]["plantwild_v2/all"]["samples"] == 2
    expanded_twice = tmp_path / "expanded-twice.csv"
    expanded_twice.write_text("another-audited-training-manifest")
    expanded_twice.with_suffix(".provenance.json").write_text(
        json.dumps(
            {
                "manifest_digest": manifest_digest(expanded_twice),
                "parent_manifest": str(expanded),
                "parent_digest": manifest_digest(expanded),
                "protected_digest": "a-different-primary-cohort",
                "additional_protected_manifests": {
                    str(manifest): manifest_digest(manifest)
                },
            }
        )
    )
    repeated = external.evaluate_external(
        expanded_twice, manifest, [bundle], tmp_path / "twice-audited.json"
    )
    assert repeated["models"]["tiny"]["test"]["plantwild_v2/all"]["samples"] == 2
    torch.save(
        {"training_manifest": manifest_digest(reference), "version": "changed"}, bundle
    )
    with pytest.raises(ValueError, match="changed evaluation cohort"):
        external.evaluate_external(reference, manifest, [bundle], output)


def test_paired_accuracy_change_keeps_pairing_and_rejects_mismatched_cohorts():
    identical = paired_accuracy_change([True, False], [True, False])
    assert identical["paired_bootstrap_95_interval"] == [0, 0]
    assert identical["corrected_errors"] == identical["new_errors"] == 0
    changed = paired_accuracy_change([False, True, False], [True, True, False])
    assert changed["accuracy_change"] == pytest.approx(1 / 3)
    assert changed["corrected_errors"] == 1
    assert changed["new_errors"] == 0
    with pytest.raises(ValueError):
        paired_accuracy_change([True], [True, False])


def test_external_audit_excludes_transitive_overlap_and_conflicting_labels():
    def row(sha, dhash, label="a"):
        return {
            "sha256": sha,
            "dhash": f"{dhash:016x}",
            "leaf": "",
            "label": label,
            "source": "plantwild_v2",
            "official_split": "",
            "split": "test",
        }

    reference = [dict(row("old", 0), source="plantvillage", split="train")]
    before = deepcopy(reference)
    external = [
        row("copy", 1),
        row("transitive-copy", 7),
        row("unique", 0xFFFF),
        row("conflict-a", 2**64 - 1),
        row("conflict-b", 2**64 - 1, "b"),
    ]
    audited, excluded = decontaminate(reference, external)
    assert reference == before
    assert [r["split"] for r in audited] == [
        "quarantine",
        "quarantine",
        "test",
        "quarantine",
        "quarantine",
    ]
    assert excluded == {
        "overlap_with_existing_data": 2,
        "conflicting_external_labels": 2,
    }
