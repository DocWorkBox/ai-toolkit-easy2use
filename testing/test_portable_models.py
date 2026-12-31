import ast
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "portable_models.json"
MODEL_UI_PATHS = (
    "extensions_built_in/diffusion_models/ui.tsx",
    "extensions_built_in/audio_models/ui.tsx",
    "extensions_built_in/llm_models/ui.tsx",
    "extensions_built_in/flex2/ui.tsx",
)


def _read(relative_path):
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _catalog():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def _model_ui():
    return "\n".join(_read(path) for path in MODEL_UI_PATHS)


def test_model_filters_match_trainer_and_caption_variants(tmp_path):
    from manager.models import scan_models

    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    filters = {f["id"]: f for f in report["filters"]}
    training = {k: f["label"] for k, f in filters.items() if not k.startswith("caption/")}
    assert training == dict(re.findall(r'^    name: "([^"]+)",\s*label: "([^"]+)"', _model_ui(), re.M))
    rows = {m["id"] for m in report["models"]}
    for f in filters.values():
        assert set(f["models"]) <= rows
        assert f["models"] or f.get("remote")
    assert "moss-image-edit-processor" not in filters["moss_image"]["models"]
    assert "moss-image-edit-processor" in filters["moss_image:base_edit"]["models"]
    assert "moss-image-sft" not in filters["moss_image:base_edit"]["models"]
    assert "minimax-h3-video-vae" in filters["minimax_h3_omni"]["models"]
    assert "minimax-h3-training-adapter-v3" not in filters["minimax_h3_omni"]["models"]
    captions = [f for f in filters.values() if f["group"] == "打标模型"]
    assert {f["id"].split("/")[1] for f in captions} == set(re.findall(
        r"^        name: '([^']+)'", _read("ui/src/helpers/captionOptions.ts"), re.M))
    qwen = [set(f["models"]) for f in captions if "/Qwen38Captioner/" in f["id"]]
    assert {"qwen38-w4a8", "qwen38-assets"} in qwen
    assert {"qwen38-bf16", "qwen38-assets"} in qwen
    assert filters["caption/RemoteAPICaptioner"]["remote"]


def test_portable_1193_training_and_caption_paths():
    catalog = _catalog()
    rows = {m["id"]: m for m in catalog["models"]}
    filters = {f["id"]: set(f["models"]) for f in catalog["filters"]}
    for arch, caption, weight, required in (
        ("qwen4", "Qwen4Captioner", "qwen4-w4a8", {"qwen4-w4a8", "qwen4-assets"}),
        ("muse_glimmer", "MuseGlimmerCaptioner", "muse-glimmer-w4a8", {"muse-glimmer-w4a8"}),
    ):
        assert filters[arch] == required
        assert required in [ids for name, ids in filters.items() if name.startswith("caption/" + caption)]
        path = rows[weight]["path"]
        assert path.startswith("./models/text_encoders/")
        assert path in _model_ui() and path in _read("ui/src/helpers/captionOptions.ts")
        assert path in _read(f"extensions_built_in/llm_models/{arch}.py")
    assert "tokenizer-compat/chat_template.jinja" in rows["qwen4-assets"]["required_all"]
    assert filters["ostris_mgit"] == {"mgit-checkpoint", "mgit-tokenizer", "mgit-siglip"}
    assert "moss_image:heal" not in filters and "moss-image-heal" not in rows


def test_model_scan_respects_root_env_and_overrides(monkeypatch, tmp_path):
    from manager.models import _configured_models_path
    import sqlite3

    monkeypatch.delenv("MODELS_PATH", raising=False)
    (tmp_path / ".env").write_text('export MODELS_PATH="./models parent" # default\n', encoding="utf-8")
    assert _configured_models_path(tmp_path) == tmp_path / "models parent"
    with sqlite3.connect(tmp_path / "aitk_db.db") as db:
        db.execute("CREATE TABLE Settings(key TEXT, value TEXT)")
        db.execute("INSERT INTO Settings VALUES('MODELS_PATH', ?)", (str(tmp_path / "models"),))
    assert _configured_models_path(tmp_path) == tmp_path / "models parent"
    with sqlite3.connect(tmp_path / "aitk_db.db") as db:
        db.execute("UPDATE Settings SET value = 'my-models'")
    assert _configured_models_path(tmp_path) == tmp_path / "my-models"
    monkeypatch.setenv("MODELS_PATH", "other")
    assert _configured_models_path(tmp_path) == tmp_path / "other"


def test_catalog_uses_local_paths_and_official_download_links():
    catalog = _catalog()

    assert catalog["schema"] == 1
    assert len(catalog["models"]) >= 50
    assert len({item["id"] for item in catalog["models"]}) == len(catalog["models"])

    for item in catalog["models"]:
        if item.get("root") == "configured_models":
            assert not item["path"].startswith(("/", "./models/")), item
        else:
            assert item["path"].startswith("./models/"), item
        assert "\\" not in item["path"], item
        assert item["kind"] in {"directory", "file"}, item
        assert item["download_url"].startswith(
            ("https://huggingface.co/", "https://modelscope.cn/models/")
        ), item


def test_h3_image_catalog_matches_loader_and_portable_adapter():
    catalog = _catalog()
    preset = next(f for f in catalog["filters"] if f["id"] == "minimax_h3_image")
    assert set(preset["models"]) == {
        "minimax-h3-image-transformer", "minimax-h3-image-encoder", "minimax-h3-image-vae",
        "minimax-h3-image-adapter", "minimax-h3-tokenizer", "minimax-h3-processor",
        "minimax-h3-text-encoder-config",
    }
    entries = {m["id"]: m for m in catalog["models"]}
    src = _read("extensions_built_in/diffusion_models/minimax_h3/minimax_h3_image.py")
    files = ast.literal_eval(next(n.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
                                  and any(isinstance(v, ast.Name) and v.id == "H3_IMAGE_FILES" for v in n.targets)))
    for component, key in (("dit", "transformer"), ("text_encoder", "encoder"), ("video_vae", "vae")):
        row = entries["minimax-h3-image-" + key]
        assert row["root"] == "configured_models"
        paths = {row["path"] + "/" + p.removeprefix("**/") for p in row.get("required_any", [])} or {row["path"]}
        assert paths == set(files[component])
    adapter = entries["minimax-h3-image-adapter"]["path"]
    assert adapter == "./models/loras/training_adapters/minimax_h3_image_training_adapter_v1.safetensors"
    assert adapter in _model_ui()


def test_current_training_adapters_use_shared_portable_directory():
    by_id = {item["id"]: item for item in _catalog()["models"]}
    adapters = {
        "minimax-h3-training-adapter-v3": "minimax_h3_training_adapter_v3.safetensors",
        "minimax-h3-ref2va-training-adapter-v2": "minimax_h3_ref2va_training_adapter_v2.safetensors",
        "fasth3-v2-training-adapter": "fastvideo_fasth3_8step_v2_training_adapter_v1.safetensors",
        "fasth3-omni-adapter": "fastvideo_fasth3_omni_training_adapter_v1.safetensors",
        "ph3-image-adapter": "p_h3_image_training_adapter_v1.safetensors",
        "qwen-image-2-turbo-training-adapter": "qwen_image_2_turbo_training_adapter_v1.safetensors",
        "ming-image-training-adapter": "ming_image_01_design_training_adapter_v1.safetensors",
    }
    options = _model_ui()
    for key, filename in adapters.items():
        expected = "./models/loras/training_adapters/" + filename
        assert key in by_id, key
        assert by_id[key]["path"] == expected
        assert "root" not in by_id[key]
        assert expected in options
    assert by_id["minimax-h3-ref2va-training-adapter-v1"]["path"] == (
        "./models/loras/training_adapters/minimax_h3_ref2va_training_adapter_v1.safetensors"
    )


def test_training_adapter_scan_uses_toolkit_root_not_external_models(tmp_path, monkeypatch):
    from manager.models import scan_models

    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "external-comfy-models"))
    filenames = (
        "minimax_h3_training_adapter_v3.safetensors",
        "minimax_h3_ref2va_training_adapter_v2.safetensors",
        "minimax_h3_ref2va_training_adapter_v1.safetensors",
        "fastvideo_fasth3_8step_v2_training_adapter_v1.safetensors",
        "qwen_image_2_turbo_training_adapter_v1.safetensors",
    )
    folder = tmp_path / "models" / "loras" / "training_adapters"
    folder.mkdir(parents=True)
    for filename in filenames:
        (folder / filename).write_bytes(b"weights")
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    for filename in filenames:
        matches = [item for item in report["models"] if item["path"].endswith("/" + filename)]
        if filename == "minimax_h3_ref2va_training_adapter_v1.safetensors":
            assert matches == []
            assert (folder / filename).read_bytes() == b"weights"
            continue
        assert len(matches) == 1, filename
        assert matches[0]["status"] == "ready", matches[0]
        assert matches[0]["absolute_path"] == str((folder / filename).resolve())


def test_only_current_trainer_adapter_versions_are_visible(tmp_path, monkeypatch):
    from manager.models import scan_models

    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "external"))
    old = tmp_path / "models/minimax_h3_training_adapter/minimax_h3_training_adapter_v1.safetensors"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"existing checkpoint")
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    visible = {
        row["path"] for row in report["models"]
        if row["category"] == "训练适配器" and "_training_adapter_" in row["path"]
    }
    trainer = set(re.findall(r"""['"](\./models/[^'"]+_training_adapter_[^'"]+\.safetensors)['"]""", _model_ui()))
    assert visible == trainer
    assert old.read_bytes() == b"existing checkpoint"
    assert not any(row["id"] == "unrecognized:minimax_h3_training_adapter" for row in report["models"])
    assert report["summary"]["total"] == len(report["models"])


def test_training_adapter_versions_are_numeric_and_variant_specific(tmp_path):
    from manager.models import scan_models

    def entry(stem, version):
        filename = f"{stem}_training_adapter_{version}.safetensors"
        return {"id": filename, "name": filename, "family": "Test", "category": "训练适配器",
                "path": f"./models/loras/training_adapters/{filename}", "kind": "file"}

    entries = [entry("fast_8step_v2", v) for v in ["v10", "alpha", "v2", "v1"]]
    entries.append(entry("fast_omni", "v1"))
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"schema": 1, "models": entries}), encoding="utf-8")
    report = scan_models(repo_root=tmp_path, catalog_path=catalog)
    assert {r["id"] for r in report["models"]} == {entries[0]["id"], entries[-1]["id"]}
    assert report["summary"]["missing"] == 2


def test_catalog_defines_special_component_layouts():
    by_id = {item["id"]: item for item in _catalog()["models"]}

    assert by_id["flux2-dev"]["path"] == "./models/FLUX.2-dev"
    assert by_id["flux2-dev"]["required_all"] == ["flux2-dev.safetensors"]
    assert by_id["flux2-mistral"]["path"] == "./models/Mistral-Small-3.1-24B-Instruct-2503"
    assert by_id["flux2-vae"]["path"] == "./models/flux2_vae/ae.safetensors"
    assert by_id["flux2-klein-4b-text-encoder"]["path"] == "./models/Qwen3-4B"
    assert by_id["flux2-klein-9b-text-encoder"]["path"] == "./models/Qwen3-8B"
    assert by_id["ltx2-text-encoder"]["path"] == "./models/gemma-3-12b-it-qat-q4_0-unquantized"
    assert by_id["ltx25-transformer"]["path"] == (
        "diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
    )
    assert by_id["ltx25-text-encoder"]["path"] == (
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
    )
    assert by_id["ltx25-video-vae"]["path"] == (
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    )
    assert by_id["ltx25-audio-vae"]["path"] == (
        "vae/ltx-2.5-audio-vae-bf16.safetensors"
    )
    assert by_id["wan-umt5"]["path"] == "./models/umt5_xxl_encoder"
    assert by_id["wan-vae"]["path"] == "./models/wan2.1-vae"
    assert by_id["qwen-image"]["path"] == "./models/Qwen-Image"


def test_catalog_groups_related_models_and_scans_minimax_from_models_path():
    by_id = {item["id"]: item for item in _catalog()["models"]}

    assert by_id["flux2-dev"]["family"] == "FLUX.2"
    assert by_id["flux2-mistral"]["family"] == "FLUX.2"
    assert by_id["flux2-vae"]["family"] == "FLUX.2"
    assert by_id["krea2-raw"]["family"] == "Krea 2"
    assert by_id["qwen-image-vae"]["family"] == "Krea 2"
    assert by_id["krea2-turbo-adapter"]["family"] == "Krea 2"

    minimax_weight_ids = {
        "minimax-h3-fl2va",
        "minimax-h3-ref2va",
        "minimax-h3-text-encoder",
        "minimax-h3-video-vae",
        "minimax-h3-audio-vae",
    }
    minimax_weights = [by_id[item_id] for item_id in minimax_weight_ids]
    assert {item["family"] for item in minimax_weights} == {"MiniMax-H3"}
    assert {item["root"] for item in minimax_weights} == {"configured_models"}
    assert {
        item["path"] for item in minimax_weights
    } == {
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    }

    metadata = {
        item_id: by_id[item_id]
        for item_id in {
            "minimax-h3-tokenizer",
            "minimax-h3-processor",
            "minimax-h3-text-encoder-config",
        }
    }
    assert {item["family"] for item in metadata.values()} == {"MiniMax-H3"}
    assert all("root" not in item for item in metadata.values())
    assert metadata["minimax-h3-tokenizer"]["path"] == (
        "./models/MiniMax-H3/FL2VA/tokenizer"
    )
    assert metadata["minimax-h3-tokenizer"]["required_all"] == [
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ]
    assert metadata["minimax-h3-processor"]["path"] == (
        "./models/MiniMax-H3/FL2VA/processor"
    )
    assert metadata["minimax-h3-processor"]["required_all"] == [
        "chat_template.json",
        "merges.txt",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
    ]
    assert metadata["minimax-h3-text-encoder-config"]["path"] == (
        "./models/MiniMax-H3/FL2VA/text_encoder"
    )
    assert metadata["minimax-h3-text-encoder-config"]["required_all"] == [
        "config.json"
    ]
    adapter = by_id["minimax-h3-training-adapter"]
    assert adapter["family"] == "MiniMax-H3"
    assert adapter["path"] == (
        "./models/minimax_h3_training_adapter/"
        "minimax_h3_training_adapter_alpha.safetensors"
    )
    adapter_v1 = by_id["minimax-h3-training-adapter-v1"]
    assert adapter_v1["family"] == "MiniMax-H3"
    assert adapter_v1["path"] == (
        "./models/minimax_h3_training_adapter/"
        "minimax_h3_training_adapter_v1.safetensors"
    )
    ref2va_adapter_v1 = by_id["minimax-h3-ref2va-training-adapter-v1"]
    assert ref2va_adapter_v1["family"] == "MiniMax-H3"
    assert ref2va_adapter_v1["path"] == (
        "./models/loras/training_adapters/"
        "minimax_h3_ref2va_training_adapter_v1.safetensors"
    )


def test_catalog_covers_qwen3_omni_checkpoints_and_local_metadata():
    by_id = {item["id"]: item for item in _catalog()["models"]}

    qwen25 = by_id["qwen25-omni-h3-prompt-rewriter"]
    assert qwen25["family"] == "Qwen2.5-Omni"
    assert qwen25["path"] == "./models/Qwen2.5-Omni-7B-H3-Prompt-Rewriter"
    assert qwen25["download_url"] == (
        "https://modelscope.cn/models/"
        "zhaoke1006/Qwen2.5-Omni-7B-H3-Prompt-Rewriter"
    )

    checkpoint_paths = {
        by_id["qwen3-omni-instruct"]["path"],
        by_id["qwen3-omni-thinking"]["path"],
        by_id["qwen3-omni-thinking-abliterated"]["path"],
    }
    assert checkpoint_paths == {
        "./models/text_encoders/qwen3_omni_30b_a3b_instruct_thinker_convrot8.safetensors",
        "./models/text_encoders/qwen3_omni_30b_a3b_thinking_convrot8.safetensors",
        "./models/text_encoders/huihui_qwen3_omni_30b_a3b_thinking_abliterated_convrot8.safetensors",
    }
    assert {
        by_id["qwen3-omni-instruct-metadata"]["path"],
        by_id["qwen3-omni-thinking-metadata"]["path"],
    } == {
        "./models/Qwen3-Omni-30B-A3B-Instruct",
        "./models/Qwen3-Omni-30B-A3B-Thinking",
    }
    assert {
        by_id["qwen3-omni-instruct"]["family"],
        by_id["qwen3-omni-thinking"]["family"],
        by_id["qwen3-omni-thinking-abliterated"]["family"],
        by_id["qwen3-omni-instruct-metadata"]["family"],
        by_id["qwen3-omni-thinking-metadata"]["family"],
    } == {"Qwen3-Omni"}


def test_catalog_covers_new_main_models_and_components():
    by_id = {item["id"]: item for item in _catalog()["models"]}

    assert {
        by_id[key]["root"]
        for key in (
            "qwen-image-21-transformer",
            "qwen-image-21-text-encoder",
            "qwen-image-21-vae",
        )
    } == {"configured_models"}
    assert by_id["qwen-image-21-transformer"]["path"] == (
        "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"
    )
    assert by_id["qwen-image-21-config"]["path"] == "./models/Qwen-Image-2.1"
    assert {
        by_id["qwen-image-21-config"]["family"],
        by_id["qwen-image-21-text-encoder"]["family"],
        by_id["qwen-image-21-vae"]["family"],
    } == {"Qwen Image 2.1"}
    assert by_id["yue2-checkpoint"]["path"] == (
        "./models/checkpoints/yue2_3b_int8_convrot.safetensors"
    )
    assert by_id["yue2-mert"]["path"] == "./models/MERT-v2-FullSong"
    assert by_id["yue2-semantic-tokenizer"]["path"] == (
        "./models/yue2-mothersuperior-realaudio-tokenizer-v4"
    )
    assert by_id["yue2-sheetsage-config"]["path"] == "./models/SheetSage2"
    assert by_id["yue2-sheetsage-weights"]["path"] == (
        "./models/audio_encoders/sheetsage2_bf16.safetensors"
    )
    assert by_id["qwen25-omni-checkpoint"]["path"] == (
        "./models/text_encoders/qwen2_5_omni_7b_convrot8.safetensors"
    )
    assert by_id["qwen25-omni-7b-metadata"]["path"] == (
        "./models/Qwen2.5-Omni-7B"
    )
    assert by_id["moss-music-captioner"]["path"] == (
        "./models/MOSS-Music-8B-Instruct"
    )


def test_comfy_weight_models_use_repo_default_to_resolve_configured_models_path():
    options = _model_ui()
    values = re.findall(
        r"[\"']config\.process\[0\]\.model\.(?:name_or_path|extras_name_or_path|assistant_lora_path|unconditional_lora_path)[\"']\s*:\s*\[\s*[\"']([^\"']+)[\"']",
        options,
    )

    remote_values = [value for value in values if not value.startswith("./models/")]
    assert remote_values
    assert set(remote_values) == {
        "Comfy-Org/MiniMax-H3",
        "Comfy-Org/MiniMax-H3-Image",
        "Comfy-Org/Qwen-Image-2.1",
        "Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
        "Comfy-Org/Ming-Image",
        "FastVideo/FastVideo-FastH3-Comfy",
        "FastVideo/FastH3-Omni-Comfy",
        "PrunaAI/P-H3-Image-Comfy",
        "Comfy-Org/Fibo-2.0",
        "black-forest-labs/flux-3-image-klein-base",
        "OpenMOSS-Team/MOSS-Image-SFT",
        "OpenMOSS-Team/MOSS-Image-Base",
        "ideogram-ai/Ideogram-4.6-dev",
        "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors",
        "Comfy-Org/SenseNova-U1",
        "Comfy-Org/Qwen3.5/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
    }

    minimax = _read("extensions_built_in/diffusion_models/minimax_h3/minimax_h3.py")
    assert 'COMFY_REPO = "Comfy-Org/MiniMax-H3"' in minimax
    assert 'ORIGINAL_REPO = "MiniMaxAI/MiniMax-H3"' in minimax


def test_caption_and_runtime_component_defaults_are_local():
    caption_options = _read("ui/src/helpers/captionOptions.ts")
    caption_job = _read("ui/src/helpers/captionJobConfig.ts")
    model_ui = _model_ui()
    flux2 = _read("extensions_built_in/diffusion_models/flux2/flux2_model.py")
    klein = _read("extensions_built_in/diffusion_models/flux2/flux2_klein_model.py")
    ltx2 = _read("extensions_built_in/diffusion_models/ltx2/ltx2.py")
    wan = _read("toolkit/models/wan21/wan21.py")
    wan22 = _read("extensions_built_in/diffusion_models/wan22/wan22_14b_model.py")
    qwen_image = _read("extensions_built_in/diffusion_models/qwen_image/qwen_image.py")
    qwen_image_2 = _read("extensions_built_in/diffusion_models/qwen_image_2/qwen_image_2.py")
    ideogram = _read("extensions_built_in/diffusion_models/ideogram4/ideogram4.py")
    moss = _read("toolkit/audio/moss_music/__init__.py")
    yue2_tokenizer = _read("extensions_built_in/audio_models/yue2/src/tokenizer.py")
    registry = _read("toolkit/models/registry.py")

    assert "ACE-Step/acestep-" not in caption_options
    assert "ACE-Step/acestep-" not in caption_job
    assert "Qwen/Qwen3-VL-" not in caption_options
    assert "ai-toolkit/Qwen3-Omni-" not in caption_options
    assert "zhaoke1006/Qwen2.5-Omni-7B-H3-Prompt-Rewriter" not in caption_options
    assert "./models/Qwen2.5-Omni-7B-H3-Prompt-Rewriter" in caption_options
    assert "./models/text_encoders/qwen3_omni_30b_a3b_thinking_convrot8.safetensors" in caption_job
    assert '"./models/Flex.1-alpha"' in model_ui
    assert 'MISTRAL_PATH = "./models/Mistral-Small-3.1-24B-Instruct-2503"' in flux2
    assert 'flux2_vae_path: str = "./models/flux2_vae/ae.safetensors"' in flux2
    assert 'flux2_vae_path: str = "./models/flux2_vae/ae.safetensors"' in klein
    assert 'flux2_klein_te_path: str = "./models/Qwen3-4B"' in klein
    assert 'flux2_klein_te_path: str = "./models/Qwen3-8B"' in klein
    assert 'base_te_path = "./models/gemma-3-12b-it-qat-q4_0-unquantized"' in ltx2
    assert 'te_path = "./models/umt5_xxl_encoder"' in wan
    assert '_wan_vae_path = "./models/wan2.1-vae"' in wan22
    assert 'base_model_path = "./models/Qwen-Image"' in qwen_image
    assert "QwenImageTransformer2DModel.load(" in qwen_image
    assert 'BASE_REPO = "./models/Qwen-Image-2.1"' in qwen_image_2
    assert 'QWEN3_VL_PATH = "./models/Qwen3-VL-8B-Instruct"' in ideogram
    assert 'HF_REPO = "./models/MOSS-Music-8B-Instruct"' in moss
    assert 'MERT_REPO = "./models/MERT-v2-FullSong"' in yue2_tokenizer
    assert 'HEAD_REPO = "./models/yue2-mothersuperior-realaudio-tokenizer-v4"' in yue2_tokenizer
    assert 'SHEETSAGE_REPO = "./models/SheetSage2"' in yue2_tokenizer
    assert 'SHEETSAGE_FILE = "./models/audio_encoders/sheetsage2_bf16.safetensors"' in yue2_tokenizer
    registry_paths = re.findall(r'"(?:name_or_path|extras_name_or_path)": "([^"]+)"', registry)
    assert registry_paths
    # These models keep repo selectors so their loaders can reuse Comfy weights
    # while caching only configs/tokenizers under the toolkit's models folder.
    comfy_selectors = {"black-forest-labs/flux-3-image-klein-base", "Comfy-Org/Fibo-2.0",
                       "OpenMOSS-Team/MOSS-Image-SFT", "OpenMOSS-Team/MOSS-Image-Base",
                       "ideogram-ai/Ideogram-4.6-dev"}
    assert all(path.startswith("./models/") or path in comfy_selectors
               for path in registry_paths)


def test_qwen3_omni_uses_local_checkpoint_and_processor_metadata():
    source = _read("extensions_built_in/captioner/Qwen3OmniCaptioner.py")

    assert '"base_repo": "./models/Qwen3-Omni-30B-A3B-Instruct"' in source
    assert '"base_repo": "./models/Qwen3-Omni-30B-A3B-Thinking"' in source
    assert 'if name_or_path.lower().endswith(".safetensors"):' in source
    assert "Qwen3-Omni checkpoint not found" in source
    assert "Qwen3-Omni processor metadata is incomplete" in source
    assert "AutoProcessor.from_pretrained(base_repo, local_files_only=True)" in source


def test_catalog_covers_every_portable_model_literal():
    catalog_paths = set()
    for item in _catalog()["models"]:
        catalog_path = item["path"].rstrip("/")
        catalog_paths.add(catalog_path)
        if item.get("root") == "configured_models":
            catalog_paths.add("./models/" + catalog_path)
    source_roots = [ROOT / "extensions_built_in", ROOT / "toolkit", ROOT / "ui" / "src"]
    model_literals = set()

    for source_root in source_roots:
        for source_path in source_root.rglob("*"):
            if source_path.suffix not in {".py", ".ts", ".tsx"}:
                continue
            for line in source_path.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith(("#", "//")):
                    continue
                model_literals.update(
                        value.rstrip("/")
                        for value in re.findall(r"[\"'](\./models/[^\"']+)[\"']", line)
                        if value != "./models/"
                        and "{" not in value
                        and not value.endswith("/dummy-ltx2")
                )

    uncovered = sorted(
        literal
        for literal in model_literals
        if not any(
            literal == catalog_path
            or literal.startswith(catalog_path + "/")
            or catalog_path.startswith(literal + "/")
            for catalog_path in catalog_paths
        )
    )
    assert uncovered == []


def test_windows_launcher_packaging_copies_model_catalog():
    build_script = _read("scripts/build_windows_launcher.ps1")

    assert "portable_models.json" in build_script
    assert "model catalog" in build_script
    assert "$repositoryLauncher = Join-Path $repoRoot 'AI Toolkit Launcher.exe'" in build_script
    assert "Copy-Item -LiteralPath $launcher -Destination $repositoryLauncher -Force" in build_script


def test_model_scanner_reports_ready_incomplete_misplaced_and_unknown(tmp_path):
    from manager.models import scan_models

    catalog = {
        "schema": 1,
        "models": [
            {
                "id": "ready",
                "name": "Ready model",
                "category": "training",
                "path": "./models/Ready",
                "kind": "directory",
                "required_all": ["config.json"],
                "required_any": ["*.safetensors"],
                "download_url": "https://huggingface.co/example/Ready",
            },
            {
                "id": "missing",
                "name": "Missing file",
                "category": "component",
                "path": "./models/Expected/model.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/Expected/blob/main/model.safetensors",
            },
            {
                "id": "incomplete",
                "name": "Incomplete model",
                "category": "training",
                "path": "./models/Incomplete",
                "kind": "directory",
                "required_all": ["config.json", "model.safetensors"],
                "download_url": "https://huggingface.co/example/Incomplete",
            },
        ],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    (tmp_path / "models" / "Ready").mkdir(parents=True)
    (tmp_path / "models" / "Ready" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "models" / "Ready" / "weights.safetensors").write_bytes(b"weights")
    (tmp_path / "models" / "Incomplete").mkdir()
    (tmp_path / "models" / "Incomplete" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "models" / "Elsewhere").mkdir()
    (tmp_path / "models" / "Elsewhere" / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "models" / "CustomModel").mkdir()

    report = scan_models(repo_root=tmp_path, catalog_path=catalog_path)
    by_id = {item["id"]: item for item in report["models"]}

    assert by_id["ready"]["status"] == "ready"
    assert by_id["missing"]["status"] == "misplaced"
    assert by_id["missing"]["download_url"].endswith("model.safetensors")
    assert "Expected" in by_id["missing"]["detail"]
    assert by_id["incomplete"]["status"] == "incomplete"
    assert "model.safetensors" in by_id["incomplete"]["detail"]
    assert any(item["status"] == "unrecognized" and item["name"] == "CustomModel" for item in report["models"])
    assert report["summary"] == {
        "ready": 1,
        "issues": 2,
        "missing": 0,
        "unrecognized": 1,
        "total": 4,
    }


def test_model_scanner_keeps_related_family_entries_together(tmp_path):
    from manager.models import scan_models

    catalog = {
        "schema": 1,
        "models": [
            {
                "id": "family-model",
                "name": "Family model",
                "family": "Family A",
                "category": "训练模型",
                "path": "./models/family-model.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/family-model",
            },
            {
                "id": "other-model",
                "name": "Other model",
                "category": "训练模型",
                "path": "./models/other-model.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/other-model",
            },
            {
                "id": "family-component",
                "name": "Family component",
                "family": "Family A",
                "category": "模型组件",
                "path": "./models/family-component.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/family-component",
            },
            {
                "id": "family-adapter",
                "name": "Family adapter",
                "family": "Family A",
                "category": "训练适配器",
                "path": "./models/family-adapter.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/family-adapter",
            },
            {
                "id": "family-helper",
                "name": "Family helper",
                "family": "Family A",
                "category": "辅助模型",
                "path": "./models/family-helper.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/family-helper",
            },
        ],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    models_root = tmp_path / "models"
    models_root.mkdir()
    for item in catalog["models"]:
        (tmp_path / item["path"][2:]).write_bytes(b"weights")

    report = scan_models(repo_root=tmp_path, catalog_path=catalog_path)

    assert [item["id"] for item in report["models"]] == [
        "family-model",
        "family-component",
        "family-adapter",
        "family-helper",
        "other-model",
    ]


def test_model_scanner_uses_configured_models_path_for_minimax(tmp_path):
    import sqlite3

    from manager.models import scan_models

    configured_root = tmp_path / "ComfyUI" / "models"
    configured_root.mkdir(parents=True)
    database = sqlite3.connect(tmp_path / "aitk_db.db")
    database.execute(
        'CREATE TABLE "Settings" ("id" INTEGER PRIMARY KEY, "key" TEXT UNIQUE, "value" TEXT)'
    )
    database.execute(
        'INSERT INTO "Settings" ("key", "value") VALUES (?, ?)',
        ("MODELS_PATH", str(configured_root)),
    )
    database.commit()
    database.close()

    catalog = {
        "schema": 1,
        "models_root": "./models",
        "models": [
            {
                "id": "minimax-h3-fl2va",
                "name": "MiniMax-H3 FL2VA Transformer",
                "family": "MiniMax-H3",
                "category": "训练模型",
                "root": "configured_models",
                "path": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3",
            },
            {
                "id": "minimax-h3-video-vae",
                "name": "MiniMax-H3 Video VAE",
                "family": "MiniMax-H3",
                "category": "模型组件",
                "root": "configured_models",
                "path": "vae/minimax_h3_video_vae_fp16.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/Comfy-Org/MiniMax-H3",
            },
        ],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    transformer = (
        configured_root
        / "diffusion_models"
        / "shared"
        / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    )
    transformer.parent.mkdir(parents=True)
    transformer.write_bytes(b"weights")

    report = scan_models(repo_root=tmp_path, catalog_path=catalog_path)
    by_id = {item["id"]: item for item in report["models"]}

    assert report["configured_models_root"] == str(configured_root.resolve())
    assert by_id["minimax-h3-fl2va"]["status"] == "ready"
    assert by_id["minimax-h3-fl2va"]["absolute_path"] == str(transformer.resolve())
    assert by_id["minimax-h3-fl2va"]["path"].startswith("<MODELS_PATH>/")
    assert by_id["minimax-h3-video-vae"]["status"] == "missing"
    assert "ComfyUI" in by_id["minimax-h3-video-vae"]["detail"]
    assert "MODELS_PATH" in by_id["minimax-h3-video-vae"]["detail"]


def test_qwen_image_21_scans_comfy_weights_and_portable_configs(tmp_path, monkeypatch):
    from manager.models import scan_models

    configured_root = tmp_path / "ComfyUI" / "models"
    monkeypatch.setenv("MODELS_PATH", str(configured_root))
    entries = {
        item["id"]: item
        for item in _catalog()["models"]
        if item["id"].startswith("qwen-image-21-")
    }
    for key in (
        "qwen-image-21-transformer",
        "qwen-image-21-text-encoder",
        "qwen-image-21-vae",
    ):
        weight = configured_root / entries[key]["path"]
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"weight")

    config = tmp_path / "models" / "Qwen-Image-2.1"
    for relative in entries["qwen-image-21-config"]["required_all"]:
        target = config / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}", encoding="utf-8")

    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    results = {item["id"]: item for item in report["models"]}

    for key in entries.keys() - {"qwen-image-21-turbo-transformer"}:
        assert results[key]["status"] == "ready"
    assert results["qwen-image-21-transformer"]["path"].startswith("<MODELS_PATH>/")
    assert results["qwen-image-21-config"]["absolute_path"] == str(config.resolve())


def test_flux3_catalog_separates_portable_assets_from_configured_weights():
    entries = {item['id']: item for item in _catalog()['models'] if item['id'].startswith('flux3-')}
    assert len(entries) == 5
    assert {item['family'] for item in entries.values()} == {'FLUX.3 Image Klein'}
    assert entries['flux3-config']['path'] == './models/flux-3-image-klein-base'
    assert entries['flux3-text-assets']['path'] == './models/Qwen3-VL-4B-Instruct'
    for name in ('flux3-config', 'flux3-text-assets'):
        assert 'root' not in entries[name]
    for name in ('flux3-transformer', 'flux3-text-encoder', 'flux3-vae'):
        assert entries[name]['root'] == 'configured_models'
    transformer = entries['flux3-transformer']['required_any']
    assert '**/flux3_image_klein_int8_convrot.safetensors' in transformer
    assert '**/flux3_image_klein_bf16.safetensors' in transformer
    assert not any('_sd_' in name for name in transformer)


def test_flux3_scan_keeps_small_assets_under_toolkit_root(tmp_path, monkeypatch):
    from manager.models import scan_models

    external = tmp_path / 'external-comfy/models'
    monkeypatch.setenv('MODELS_PATH', str(external))
    entries = {item['id']: item for item in _catalog()['models'] if item['id'].startswith('flux3-')}
    assert len(entries) == 5
    for key in ('flux3-config', 'flux3-text-assets'):
        folder = tmp_path / entries[key]['path']
        folder.mkdir(parents=True)
        for name in entries[key]['required_all']:
            (folder / name).write_text('{}', encoding='utf-8')
    for relative in ('diffusion_models/subfolder/flux3_image_klein_int8_convrot.safetensors',
                     'text_encoders/qwen3vl_4b_fp8_scaled.safetensors', 'vae/flux2-vae.safetensors'):
        weight = external / relative
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b'weight fixture')
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    selected = [item for item in report['models'] if item['id'] in entries]
    assert all(item['status'] == 'ready' for item in selected), selected
    assert len(selected) == 5
    positions = [report['models'].index(item) for item in selected]
    assert positions == list(range(positions[0], positions[0] + 5))
    (tmp_path / entries['flux3-text-assets']['path'] / 'tokenizer.json').unlink()
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    assets = next(item for item in report['models'] if item['id'] == 'flux3-text-assets')
    assert assets['status'] == 'incomplete'
    assert 'tokenizer.json' in assets['detail']


def test_flux3_catalog_tracks_current_loader_filenames():
    source = ast.parse(_read("extensions_built_in/diffusion_models/flux3/src/checkpoints.py"))
    candidates = next(ast.literal_eval(node.value) for node in source.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "COMFY_TRANSFORMER_FILES"
                              for target in node.targets))
    entry = next(item for item in _catalog()["models"] if item["id"] == "flux3-transformer")
    assert set(entry["required_any"]) == {"**/" + name.split("/", 1)[1] for name in candidates}


def test_moss_catalog_keeps_weights_and_small_assets_in_loader_locations():
    entries = {item["id"]: item for item in _catalog()["models"] if item["id"].startswith("moss-image-")}
    assert len(entries) == 8
    assert {item["family"] for item in entries.values()} == {"MOSS-Image"}
    for name in ("sft", "base", "text-encoder", "vae"):
        assert entries["moss-image-" + name]["root"] == "configured_models"
    assert entries["moss-image-vae"]["path"] == "vae/flux2-vae.safetensors"
    for variant in ("sft", "base"):
        entry = entries["moss-image-" + variant + "-tokenizer"]
        assert "root" not in entry
        assert entry["path"] == "./models/OpenMOSS-Team/MOSS-Image-" + variant.title().replace("Sft", "SFT")
        assert set(entry["required_all"]) == {"tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                                              "tokenizer/chat_template.jinja"}
    config = entries["moss-image-text-config"]
    assert config["path"] == "./models/Qwen/Qwen3.5-9B"
    assert config["required_all"] == ["config.json"]
    processor = entries["moss-image-edit-processor"]
    assert processor["path"] == config["path"]
    assert processor["required_all"] == ["preprocessor_config.json"]
    assert "仅 Edit 必需" in processor["name"]
    assert "root" not in config and "root" not in processor


def test_moss_scan_separates_basic_config_from_edit_processor(tmp_path, monkeypatch):
    from manager.models import scan_models

    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "external-comfy"))
    folder = tmp_path / "models/Qwen/Qwen3.5-9B"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    by_id = {item["id"]: item for item in report["models"]}
    assert by_id["moss-image-text-config"]["status"] == "ready"
    assert by_id["moss-image-edit-processor"]["status"] == "incomplete"
    assert "preprocessor_config.json" in by_id["moss-image-edit-processor"]["detail"]
    ordered_ids = [item["id"] for item in report["models"]]
    assert ordered_ids.index("moss-image-edit-processor") == ordered_ids.index("moss-image-text-config") + 1

    (folder / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    by_id = {item["id"]: item for item in report["models"]}
    assert by_id["moss-image-text-config"]["status"] == "ready"
    assert by_id["moss-image-edit-processor"]["status"] == "ready"

    (folder / "config.json").unlink()
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    by_id = {item["id"]: item for item in report["models"]}
    assert by_id["moss-image-text-config"]["status"] == "incomplete"
    assert by_id["moss-image-edit-processor"]["status"] == "ready"


def test_moss_scan_accepts_current_and_legacy_names_and_groups_assets(tmp_path, monkeypatch):
    from manager.models import scan_models

    entries = {item["id"]: item for item in _catalog()["models"] if item["id"].startswith("moss-image-")}
    assert len(entries) == 8
    external = tmp_path / "comfy/models"
    monkeypatch.setenv("MODELS_PATH", str(external))
    for entry in entries.values():
        if entry.get("root") != "configured_models":
            for name in entry["required_all"]:
                path = tmp_path / entry["path"] / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
    for relative in ("diffusion_models/moss_image_base_int8_convrot.safetensors",
                     "diffusion_models/moss_image_sft_int8_convrot.safetensors",
                     "text_encoders/qwen3.5_9b_int8_convrot.safetensors", "vae/flux2-vae.safetensors"):
        path = external / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weight fixture")
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    selected = {item["id"]: item for item in report["models"] if item["id"] in entries}
    assert selected["moss-image-sft"]["status"] == "ready"
    assert selected["moss-image-base"]["status"] == "ready"
    for variant in ("sft", "base"):
        current = external / f"diffusion_models/moss_image_{variant}_int8_convrot.safetensors"
        current.rename(current.with_name(f"moss_image_{variant}_int8_convrot_attn.safetensors"))
    report = scan_models(repo_root=tmp_path, catalog_path=CATALOG_PATH)
    selected = [item for item in report["models"] if item["id"] in entries]
    assert all(item["status"] == "ready" for item in selected)
    positions = [report["models"].index(item) for item in selected]
    assert positions == list(range(positions[0], positions[0] + len(entries)))


def test_model_scanner_detects_lfs_pointer_as_incomplete(tmp_path):
    from manager.models import scan_models

    catalog = {
        "schema": 1,
        "models": [
            {
                "id": "lfs",
                "name": "LFS model",
                "category": "training",
                "path": "./models/LFS/model.safetensors",
                "kind": "file",
                "download_url": "https://huggingface.co/example/LFS/blob/main/model.safetensors",
            }
        ],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    target = tmp_path / "models" / "LFS" / "model.safetensors"
    target.parent.mkdir(parents=True)
    target.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 999\n",
        encoding="utf-8",
    )

    report = scan_models(repo_root=tmp_path, catalog_path=catalog_path)

    assert report["models"][0]["status"] == "incomplete"
    assert "Git LFS" in report["models"][0]["detail"]
