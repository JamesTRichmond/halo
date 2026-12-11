"""Local text inference using the pinned Gemma 4 multimodal checkpoint."""
import hashlib
import json
import warnings

MODEL = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
ATTENTION = {
    "": "sdpa",
    "text_config": "sdpa",
    "vision_config": "sdpa",
    "audio_config": "eager",
}
DECODING = {
    "do_sample": True, "temperature": 1.0, "top_k": 64, "top_p": 0.95,
    "max_new_tokens": 512, "num_beams": 1, "num_return_sequences": 1,
    "bos_token_id": 2, "pad_token_id": 0, "eos_token_id": [1, 106, 50],
    "use_cache": True, "return_dict_in_generate": False,
}


class GemmaBackend:
    def __init__(self, adapter, device, local_files_only, *, cache_dir=None):
        import peft
        import torch
        import transformers
        from transformers import AutoModelForMultimodalLM, AutoTokenizer, GenerationConfig

        self.adapter = adapter.resolve()
        config_path = self.adapter / "adapter_config.json"
        weights_path = self.adapter / "adapter_model.safetensors"
        with config_path.open("rb") as stream:
            config_bytes = stream.read()
        config = json.loads(config_bytes)
        if config.get("base_model_name_or_path") != MODEL:
            raise ValueError(f"adapter base_model_name_or_path must be {MODEL}")
        if config.get("revision") not in (None, REVISION):
            raise ValueError(f"adapter declares a different base revision: {config['revision']!r}")
        weights_hash = hashlib.sha256()
        with weights_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                weights_hash.update(chunk)

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use an existing CUDA allocation or --device cpu.")
        if device == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device lacks BF16 support")
        torch_device = torch.device(device)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        load_options = {"revision": REVISION, "local_files_only": local_files_only,
                        "trust_remote_code": False, "token": False}
        if cache_dir is not None:
            load_options["cache_dir"] = str(cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **load_options)
        template = self.tokenizer.chat_template
        if not isinstance(template, str) or not template.strip():
            raise ValueError("the pinned tokenizer did not load its bundled chat template")
        self.model = AutoModelForMultimodalLM.from_pretrained(
            MODEL, **load_options, dtype=dtype, device_map={"": torch_device},
            attn_implementation=ATTENTION, use_safetensors=True,
        ).eval()
        self.device = self.model.device
        self.generation_config = GenerationConfig(**DECODING)
        self.model.generation_config = self.generation_config
        self.torch = torch
        self.set_seed = transformers.set_seed
        self.peft_model = peft.PeftModel
        self.context_length = self.model.config.text_config.max_position_embeddings
        self.provenance = {
            "name": "transformers", "device": device, "dtype": str(dtype),
            "attention": ATTENTION, "torch": str(torch.__version__),
            "cuda": torch.version.cuda if device == "cuda" else None,
            "gpu": torch.cuda.get_device_name(torch_device) if device == "cuda" else None,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "adapter_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "adapter_weights_sha256": weights_hash.hexdigest(),
        }

    def attach_adapter(self):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r".*Found missing adapter keys.*")
                self.model = self.peft_model.from_pretrained(
                    self.model, str(self.adapter), is_trainable=False, local_files_only=True,
                ).eval()
        except UserWarning as exc:
            raise ValueError(str(exc)) from exc

    def encode(self, messages):
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False,
        ).to(self.device)
        if inputs["input_ids"].shape[-1] + DECODING["max_new_tokens"] > self.context_length:
            raise ValueError("prompt plus generation budget exceeds model context length")
        return inputs

    def complete(self, inputs, seed):
        self.set_seed(seed)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=self.generation_config)
        generated = output[0, inputs["input_ids"].shape[-1]:].tolist()
        raw = self.tokenizer.decode(generated, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        answer = self.tokenizer.decode(generated, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        clipped = (len(generated) == DECODING["max_new_tokens"]
                   and generated[-1] not in DECODING["eos_token_id"])
        return answer.strip(), raw, "length" if clipped else "stop"
