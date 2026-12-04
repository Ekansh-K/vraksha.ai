import torch
import pytest

save_file = pytest.importorskip("safetensors.torch").save_file
transformers = pytest.importorskip("transformers")
Dinov2Config, Dinov2Model = transformers.Dinov2Config, transformers.Dinov2Model

from vriksha.research import load_grouped_encoder


@pytest.fixture
def compact_model(tmp_path):
    config = Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                          intermediate_size=64, image_size=28, patch_size=14)
    config.save_pretrained(tmp_path)
    model = Dinov2Model(config).eval()
    expected = {}
    stored = {}
    for name, tensor in model.state_dict().items():
        if tensor.numel() % 64 == 0 and tensor.ndim == 2:
            values = (torch.arange(tensor.numel()).reshape(tensor.shape) % 13 - 6).to(torch.int8)
            scale = torch.full((tensor.numel() // 64,), .002)
            stored[name] = values
            stored[name + ".scale"] = scale
            expected[name] = (values.reshape(-1, 64).float() * scale[:, None]).reshape(tensor.shape)
        else:
            stored[name] = tensor.half().contiguous()
            expected[name] = stored[name].float()
    model.load_state_dict(expected)
    return tmp_path, stored, model


def test_compact_loader_preserves_weights_dtypes_and_output(compact_model):
    root, stored, expected = compact_model
    save_file(stored, root / "weights.safetensors")
    actual = load_grouped_encoder(root, ["weights.safetensors"])
    for name, tensor in actual.state_dict().items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, expected.state_dict()[name])
    pixels = torch.zeros(1, 3, 28, 28)
    with torch.inference_mode():
        assert torch.equal(actual(pixels).last_hidden_state, expected(pixels).last_hidden_state)


def test_compact_loader_rejects_missing_weights(compact_model):
    root, stored, _ = compact_model
    del stored["embeddings.cls_token"]
    save_file(stored, root / "weights.safetensors")
    with pytest.raises(ValueError, match="incomplete"):
        load_grouped_encoder(root, ["weights.safetensors"])


def test_compact_loader_rejects_wrong_shape(compact_model):
    root, stored, _ = compact_model
    stored["embeddings.cls_token"] = torch.zeros(1, 1, 16)
    save_file(stored, root / "weights.safetensors")
    with pytest.raises(ValueError, match="shape"):
        load_grouped_encoder(root, ["weights.safetensors"])
