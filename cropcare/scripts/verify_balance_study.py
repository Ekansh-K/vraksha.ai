"""Verify completed balancing reports, data isolation, and unchanged parent artifacts."""
import json
from pathlib import Path

import numpy as np
from cropcare.balancing import additive_weights, selection_checks
from cropcare.data import manifest_digest, read_manifest
from cropcare.external import file_sha256
from cropcare.training import partition

root = Path('cropcare/artifacts')
old = read_manifest(root / 'disease-training.csv')
rows = read_manifest(root / 'tomato-training.csv')
assert rows[:len(old)] == old
original = json.loads((root / 'adaptation-pilot/followup-summary.json').read_text())
for name, digest in original['protected_cohort_digests'].items():
    assert manifest_digest(name) == digest
teacher = root / 'adaptation-pilot/confirmation/adapt-dino-9c84e9d6d28c.pt'
assert file_sha256(teacher) == original['selected_bundle_sha256']
result = {'parent_prefix_preserved': True, 'teacher_unchanged': True, 'protected_cohorts_unchanged': True, 'studies': {}}
expected_val = partition(rows, 'val', {r['source'] for r in rows})
nonval = np.array([i for i, r in enumerate(rows) if r['split'] != 'val'])
for name in ['pretrained', 'pretrained-low-weight', 'adapted']:
    directory = root / 'balance-pilot' / name
    report = json.loads((directory / 'balance-study.json').read_text())
    protocol = report['protocol']
    base = np.asarray(protocol['base_indices'])
    extra = np.asarray(protocol['additional_indices'])
    np.testing.assert_array_equal(protocol['validation_indices'], expected_val)
    assert all(i < len(old) and rows[i]['split'] == 'train' for i in base)
    assert all(i >= len(old) and rows[i]['split'] == 'train' for i in extra)
    selected = report['selected_alpha']
    cache_path = Path(report.get('feature_cache') or next(directory.glob('fixed-features-*.npy')))
    cache_meta = json.loads(cache_path.with_suffix('.json').read_text())
    assert cache_meta['bundle_sha256'] == protocol['encoder_sha256']
    assert cache_meta['manifest'] == protocol['manifest']
    raw = np.load(cache_path, mmap_mode='r')
    requested = np.concatenate([base, extra, expected_val])
    assert np.isfinite(raw[requested]).all()
    tests = [i for i,r in enumerate(rows) if r['split'] in {'test', 'quarantine'}]
    assert np.isnan(raw[tests]).all()
    for candidate in report['candidates']:
        alpha = candidate['alpha']
        probabilities = np.load(directory / f'alpha-{alpha:g}.probabilities.npy')
        assert np.isfinite(probabilities[expected_val]).all()
        assert np.isnan(probabilities[nonval]).all()
        weights = additive_weights(rows, base, extra, alpha)
        np.testing.assert_array_equal(weights[:len(base)], additive_weights(rows, base, extra, 0)[:len(base)])
        assert candidate['against_control'] == selection_checks(candidate['metrics'], report['control'])
        assert candidate['against_saved_parent'] == selection_checks(candidate['metrics'], report['parent_anchor'])
        if alpha == selected:
            assert candidate['eligible']
    cases = json.loads((directory / 'review/cases.json').read_text())['cases']
    valpaths = {rows[i]['path'] for i in expected_val}
    trainpaths = {rows[i]['path'] for i in np.concatenate([base,extra])}
    assert all(case['validation_path'] in valpaths and case['training_neighbor'] in trainpaths for case in cases)
    result['studies'][name] = {'weights_checked': len(report['candidates']), 'original_training_groups': len(base), 'additional_training_groups': len(extra), 'validation_groups': len(expected_val), 'selected_alpha': selected, 'test_predictions_missing': True, 'test_features_missing': True, 'feature_cache_sha256': file_sha256(cache_path), 'fixed_parent_weights': True, 'review_isolated': True}
(root / 'balance-pilot/verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
