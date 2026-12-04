import pytest
import torch
from PIL import Image

from vriksha import dinov3_pilot
from vriksha.catalog import CATALOG


def test_pilot_ignores_registers_and_requires_disabled_acceptance(tmp_path, monkeypatch):
    class Encoder(torch.nn.Module):
        num_features = 2
        num_prefix_tokens = 2

        def forward_features(self, images):
            return images.new_tensor([[[1., 0.], [100., 0.], [0., 1.]]])

    monkeypatch.setattr(dinov3_pilot, "new_encoder", Encoder)
    labels = sorted(CATALOG)
    weights = torch.zeros(len(labels), 4)
    weights[0, 2] = 2
    weights[1, 3] = 2
    bundle = {
        "schema": 1, "encoder": dinov3_pilot.ARCHITECTURE, "revision": dinov3_pilot.REVISION,
        "preprocess": dinov3_pilot.PREPROCESS, "labels": labels, "threshold": 1.01,
        "state_dict": {}, "weight": weights, "bias": torch.zeros(len(labels)),
    }
    path = tmp_path / "pilot.pt"
    torch.save(bundle, path)
    pilot = dinov3_pilot.DinoV3Pilot(path)
    assert pilot.probabilities(Image.new("RGB", (224, 224))).argmax() == 1

    torch.save({**bundle, "threshold": 0.8}, path)
    with pytest.raises(ValueError, match="acceptance policy"):
        dinov3_pilot.DinoV3Pilot(path)
