"""Offline checks for WriteProperlyHfVannify and the other transformers call paths.

A tiny randomly initialised T5 (config-built, with a tiny word-level tokenizer)
is saved to a temporary directory and loaded through the real
``from_pretrained`` calls, so no model is downloaded.
"""
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from english_improvement_agent import WriteProperlyHfVannify as vannify_module
from english_improvement_agent.WriteProperlyHfCoedit import WriteProperlyHfCoedit
from english_improvement_agent.WriteProperlyHfVannify import (
    GENERATE_KWARGS,
    WriteProperlyHfVannify,
)
from english_improvement_agent.WriteSummaryT5 import WriteSummaryT5

# happytransformer 3.0.0: TTSettings defaults, overridden with
# num_beams=5 and min_length=1 by the old WriteProperlyHfVannify.
HAPPYTRANSFORMER_EXPECTED = dict(
    min_length=1,
    max_length=50,
    do_sample=False,
    early_stopping=False,
    num_beams=5,
    temperature=1,
    top_k=50,
    no_repeat_ngram_size=0,
    top_p=1,
)

CORPUS = ("grammar fix grammatical errors in this sentence summarize text "
          "they was happy to receive the award were . , the a is of to").split()


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_t5")
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.WordLevelTrainer(
        special_tokens=["<pad>", "</s>", "<unk>"], vocab_size=64)
    tok.train_from_iterator([" ".join(CORPUS)], trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", tok.token_to_id("</s>"))])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="</s>",
        unk_token="<unk>")
    fast.save_pretrained(path)

    torch.manual_seed(0)
    config = T5Config(
        vocab_size=len(fast), d_model=16, d_kv=4, d_ff=32, num_layers=2,
        num_heads=2, decoder_start_token_id=0, pad_token_id=0,
        eos_token_id=1)
    T5ForConditionalGeneration(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def redirect_to_tiny(monkeypatch, tiny_model_dir):
    """Make every from_pretrained call in the repo load the tiny model."""
    def redirect(original):
        def wrapper(name, *args, **kwargs):
            return original(tiny_model_dir, *args, **kwargs)
        return wrapper

    for cls in (AutoTokenizer, AutoModelForSeq2SeqLM, T5ForConditionalGeneration):
        monkeypatch.setattr(cls, "from_pretrained", redirect(cls.from_pretrained))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_vannify_settings_equal_happytransformer_defaults():
    assert GENERATE_KWARGS == HAPPYTRANSFORMER_EXPECTED
    assert vannify_module.MODEL_ID == "vennify/t5-base-grammar-correction"


def test_vannify_generate_arguments_and_prompt(redirect_to_tiny, monkeypatch):
    agent = WriteProperlyHfVannify()
    calls = []
    original = agent.model.generate

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(agent.model, "generate", spy)
    result = agent.write_properly("they was happy", max_length=256)

    assert isinstance(result, str)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ()
    extra = set(kwargs) - set(HAPPYTRANSFORMER_EXPECTED)
    assert extra <= {"input_ids", "attention_mask"}
    assert {k: v for k, v in kwargs.items() if k in HAPPYTRANSFORMER_EXPECTED} \
        == HAPPYTRANSFORMER_EXPECTED
    # The prompt prefix and trailing full stop are unchanged, and the
    # max_length argument of write_properly is still ignored.
    expected_ids = agent.tokenizer("grammar: they was happy.", return_tensors="pt").input_ids
    assert torch.equal(kwargs["input_ids"], expected_ids)
    assert kwargs["max_length"] == 50


def test_vannify_output_is_string_and_deterministic(redirect_to_tiny):
    agent = WriteProperlyHfVannify()
    first = agent.write_properly("they was happy to receive the award")
    assert isinstance(first, str)
    assert first == agent.write_properly("they was happy to receive the award")


def test_coedit_call_path(redirect_to_tiny):
    out = WriteProperlyHfCoedit().write_properly("they was happy", max_length=8)
    assert isinstance(out, str)


def test_summary_t5_call_path(redirect_to_tiny):
    out = WriteSummaryT5().summary("they was happy to receive the award", max_length=8)
    assert isinstance(out, str)
