"""Translate local or Hugging Face DINOv2 weights for the Sentinel encoder."""


def canopy_encoder_weights(state):
    # Lightning and distributed wrappers may prepend model. or module.
    for key in state:
        if key.endswith("patch_embed.proj.weight"):
            prefix = key.removesuffix("patch_embed.proj.weight")
            return {
                "pretrained." + name[len(prefix):]: value
                for name, value in state.items()
                if name.startswith(prefix)
                and name[len(prefix):].startswith(
                    ("blocks.", "patch_embed.", "norm.", "cls_token", "mask_token", "pos_embed")
                )
            }

    suffix = "embeddings.patch_embeddings.projection.weight"
    prefix = next((k.removesuffix(suffix) for k in state if k.endswith(suffix)), None)
    if prefix is None:
        raise ValueError(f"Unknown Canopy checkpoint format. Sample keys: {list(state)[:8]}")

    import torch

    names = {
        "embeddings.cls_token": "cls_token",
        "embeddings.mask_token": "mask_token",
        "embeddings.position_embeddings": "pos_embed",
        "embeddings.patch_embeddings.projection": "patch_embed.proj",
        "layernorm": "norm",
    }
    result = {}
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        stem, _, param = name.rpartition(".")
        if name in names:
            if name == "embeddings.mask_token":
                value = value.reshape(1, -1)
            dest = names[name]
        elif stem in names:
            dest = f"{names[stem]}.{param}"
        elif name.startswith("encoder.layer."):
            index, field = name.removeprefix("encoder.layer.").split(".", 1)
            if field.startswith("attention.attention."):
                if field != f"attention.attention.query.{param}":
                    continue
                base = f"{prefix}encoder.layer.{index}.attention.attention."
                value = torch.cat([state[f"{base}{p}.{param}"] for p in ("query", "key", "value")], dim=0)
                field = f"attn.qkv.{param}"
            field = field.replace("attention.output.dense.", "attn.proj.")
            field = field.replace("layer_scale1.lambda1", "ls1.gamma")
            field = field.replace("layer_scale2.lambda1", "ls2.gamma")
            dest = f"blocks.{index}.{field}"
        else:
            continue
        result["pretrained." + dest] = value
    return result
