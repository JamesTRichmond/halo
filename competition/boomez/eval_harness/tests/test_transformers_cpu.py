"""Exercise real Transformers and PEFT with fabricated weights and tokenizer."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from boomez_eval import DECODING, MODEL, REVISION
from gemma_backend import GemmaBackend


HAS_DEPS = all(importlib.util.find_spec(name) for name in ("torch", "peft", "transformers", "tokenizers"))


@unittest.skipUnless(HAS_DEPS, "install inference dependencies for the real CPU backend test")
class TransformersCPUTest(unittest.TestCase):
    def test_synthetic_model_and_adapter(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (
            AutoModelForMultimodalLM, AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration,
            Gemma4TextConfig, PreTrainedTokenizerFast,
        )

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(21)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path, adapter_path = root / "model", root / "adapter"
            config = Gemma4Config(text_config=Gemma4TextConfig(
                vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=8,
                layer_types=["sliding_attention", "full_attention"], sliding_window=32,
                hidden_size_per_layer_input=0, max_position_embeddings=1024,
            ))
            model = Gemma4ForConditionalGeneration(config)
            model.save_pretrained(model_path)
            model.name_or_path = MODEL
            tuned = get_peft_model(model, LoraConfig(
                r=2, lora_alpha=4, task_type="CAUSAL_LM", target_modules=["q_proj"],
                init_lora_weights=False, revision=REVISION,
            ))
            tuned.save_pretrained(adapter_path, save_embedding_layers=False)

            vocabulary = {f"word{i}": i for i in range(128)}
            for token, index in {"[PAD]": 0, "[EOS]": 1, "[BOS]": 2, "[UNK]": 3,
                                 "system": 4, "user": 5, "model": 6, "test": 7}.items():
                del vocabulary[f"word{index}"]
                vocabulary[token] = index
            tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            template = "{{ bos_token }} {% for message in messages %}{{ message.role }} " \
                       "{{ message.content }} {% endfor %}{% if add_generation_prompt %}model{% endif %}"
            PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, bos_token="[BOS]", eos_token="[EOS]",
                unk_token="[UNK]", pad_token="[PAD]", chat_template=template,
            ).save_pretrained(model_path)

            real_model, real_tokenizer = AutoModelForMultimodalLM.from_pretrained, AutoTokenizer.from_pretrained

            def local_load(loader, requested, **kwargs):
                self.assertEqual(requested, MODEL)
                self.assertEqual(kwargs["revision"], REVISION)
                self.assertTrue(kwargs["local_files_only"])
                self.assertFalse(kwargs["token"])
                return loader(model_path, **kwargs)

            with patch.object(AutoModelForMultimodalLM, "from_pretrained",
                              side_effect=lambda *args, **kwargs: local_load(real_model, *args, **kwargs)), \
                 patch.object(AutoTokenizer, "from_pretrained",
                              side_effect=lambda *args, **kwargs: local_load(real_tokenizer, *args, **kwargs)), \
                 patch.dict(DECODING, max_new_tokens=8):
                backend = GemmaBackend(adapter_path, "cpu", True)
                self.assertEqual(backend.tokenizer.chat_template, template)
                inputs = backend.encode([{"role": "system", "content": "test"},
                                         {"role": "user", "content": "test"}])
                self.assertEqual(inputs["input_ids"].tolist(), [[2, 4, 7, 5, 7, 6]])
                first = backend.complete(inputs, 17)
                self.assertEqual(backend.complete(inputs, 17), first)
                self.assertIsInstance(first[1], str)
                with torch.inference_mode():
                    base_logits = backend.model(**inputs).logits
                backend.attach_adapter()
                self.assertIsInstance(backend.model, PeftModel)
                with torch.inference_mode():
                    tuned_logits = backend.model(**inputs).logits
                self.assertFalse(torch.allclose(tuned_logits, base_logits))
                tuned_first = backend.complete(inputs, 17)
                self.assertEqual(backend.complete(inputs, 17), tuned_first)
