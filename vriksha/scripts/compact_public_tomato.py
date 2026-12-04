"""Create the smaller hosted tomato bundle from the frozen four-crop export."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vriksha.external import file_sha256


SOURCE_SHA256 = "6bbaea50bb36bb8f0af083122ad8f5f680f104d927d21134764384afc1b34c30"
COMPACT_SHA256 = "009c22c15bd8b780589284562e51d03fd7330bdaa595468e528fafb4cfbbcab8"
TENSORS_PER_SHARD = 110
GROUP_WIDTH = 64


def write_json(path, content):
    path.write_bytes((json.dumps(content, indent=2, sort_keys=True) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest_path = args.source / "models.json"
    if file_sha256(manifest_path) != SOURCE_SHA256:
        raise ValueError("Expected the pinned four-crop source manifest")
    manifest = json.loads(manifest_path.read_bytes())
    encoder = manifest["encoders"]["large"]
    source = args.source / "large/model.safetensors"
    if file_sha256(source) != encoder["model.safetensors"]:
        raise ValueError("Tomato source weights do not match the manifest")
    args.output.mkdir()
    (args.output / "base").mkdir()
    large = args.output / "large"
    large.mkdir()
    for name in ("training.json", "dinov2-license.txt", "base/config.json",
                 "base/model.safetensors", "large/config.json"):
        copyfile(args.source / name, args.output / name)

    torch.set_num_threads(2)
    with safe_open(source, framework="pt", device="cpu") as archive:
        keys = archive.keys()
        hashes = {}
        for offset in range(0, len(keys), TENSORS_PER_SHARD):
            tensors = {}
            for key in keys[offset:offset + TENSORS_PER_SHARD]:
                values = archive.get_tensor(key)
                if values.ndim == 2 and values.shape[-1] % GROUP_WIDTH == 0:
                    groups = values.reshape(values.shape[0], -1, GROUP_WIDTH)
                    scales = (groups.abs().amax(-1) / 127).clamp_min(1e-8)
                    quantized = (groups / scales.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
                    tensors[key] = quantized.reshape(values.shape)
                    tensors[key + ".scale"] = scales.half()
                else:
                    tensors[key] = values.half() if values.dtype == torch.float32 else values
            filename = f"weights-{offset // TENSORS_PER_SHARD + 1}.safetensors"
            save_file(tensors, large / filename)
            hashes[filename] = file_sha256(large / filename)

    del encoder["model.safetensors"]
    encoder["weights"] = hashes
    encoder["format"] = "int8-group-64"
    output_manifest = args.output / "models.json"
    write_json(output_manifest, manifest)
    if file_sha256(output_manifest) != COMPACT_SHA256:
        raise ValueError("Compact output differs from the pinned four-crop bundle")
    print(COMPACT_SHA256)


if __name__ == "__main__":
    main()
