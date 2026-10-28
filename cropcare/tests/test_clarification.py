import json

import pytest
from cropcare.clarification import check_capture_response, check_tomato_response


def test_capture_reply_binds_bytes_and_cannot_silently_omit_or_split_relatives():
    candidates = [
        {
            "candidate_id": name,
            "file_sha256": name,
            "group": "same-photo",
            "proposed_label": "label",
        }
        for name in ["one", "two"]
    ]
    response = [
        {
            "candidate_id": name,
            "file_sha256": name,
            "capture_group": "session",
            "confirmed_label": "label",
        }
        for name in ["one", "two"]
    ]
    assert check_capture_response(candidates, response)[
        "content_complete_for_owner_review"
    ]
    partial = check_capture_response(candidates, response[:1])
    assert not partial["content_complete_for_owner_review"]
    assert partial["missing_images"] == ["two"]
    response[1]["capture_group"] = "different"
    assert check_capture_response(candidates, response)[
        "duplicate_components_with_conflicting_capture_groups"
    ] == ["same-photo"]
    response[1]["file_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different photograph"):
        check_capture_response(candidates, response)


def test_capture_reply_does_not_authenticate_sender_or_accept_relabeling():
    candidate = {
        "candidate_id": "one",
        "file_sha256": "hash",
        "group": "g",
        "proposed_label": "old",
    }
    response = {
        "candidate_id": "one",
        "file_sha256": "hash",
        "capture_group": "group",
        "confirmed_label": "changed",
    }
    result = check_capture_response([candidate], [response])
    assert result["labels_needing_review"] == ["one"]
    assert not result["capture_identity_verified"]
    assert result["training_images_admitted"] == 0


def test_tomato_reply_requires_release_and_explicit_named_ids():
    reply = {
        "dataset_doi": "10.17632/bpfd9cns5g.2",
        "annotation_inventory_sha256": "frozen",
        "id_to_name": {str(i): str(i) for i in range(7)},
    }
    assert not check_tomato_response(reply, "frozen")[
        "content_complete_for_owner_review"
    ]
    reply["id_to_name"] = {str(i): f"condition {i}" for i in range(7)}
    checked = check_tomato_response(reply, "frozen")
    assert checked["content_complete_for_owner_review"]
    assert not checked["numeric_to_disease_mapping_verified"]
    assert checked["training_images_admitted"] == 0
    with pytest.raises(ValueError, match="exact frozen"):
        check_tomato_response(reply, "another release")
    del reply["id_to_name"]["6"]
    with pytest.raises(ValueError, match="explicit"):
        check_tomato_response(reply, "frozen")


def test_reply_command_preserves_inputs_and_rejects_overwriting_prior_review(
    tmp_path, monkeypatch
):
    from cropcare.clarification import main

    candidates = tmp_path / "candidates.csv"
    response = tmp_path / "response.csv"
    evidence = tmp_path / "original-reply.txt"
    output = tmp_path / "checked.json"
    candidates.write_text(
        "candidate_id,file_sha256,group,proposed_label\none,hash,g,label\n"
    )
    response.write_text(
        "candidate_id,file_sha256,capture_group,confirmed_label\none,hash,session,label\n"
    )
    evidence.write_text("Synthetic unit-test reply; not source-owner evidence.")
    arguments = [
        "check",
        "capture",
        "--candidates",
        str(candidates),
        "--response",
        str(response),
        "--reply-evidence",
        str(evidence),
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", arguments)
    original = candidates.read_bytes()
    main()
    checked = json.loads(output.read_text())
    assert checked["content_check"]["content_complete_for_owner_review"]
    assert not checked["source_owner_authenticated"]
    assert checked["training_images_admitted"] == 0
    assert candidates.read_bytes() == original
    assert len(checked["inputs"]) == 4
    main()  # Identical replay is allowed.
    evidence.write_text("Changed evidence must receive a new output path.")
    with pytest.raises(ValueError, match="different evidence"):
        main()
    assert json.loads(output.read_text()) == checked
    arguments[-1] = str(candidates)
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(ValueError, match="overwrite input"):
        main()
    assert candidates.read_bytes() == original
