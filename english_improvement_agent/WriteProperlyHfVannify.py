import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from english_improvement_agent.EnglishAgentInterface import EnglishAgentInterface

MODEL_ID = "vennify/t5-base-grammar-correction"

# These are the settings the former happytransformer wrapper passed to
# generate(): its TTSettings defaults, with num_beams=5 and min_length=1
# overridden by this class. They are kept explicit so the behaviour does not
# depend on the defaults of the installed transformers release.
GENERATE_KWARGS = dict(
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


def _pick_device():
    """Same device order happytransformer used: Apple GPU, then CUDA, then CPU."""
    device = "cpu"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = "mps"
    if torch.cuda.is_available():
        device = "cuda:0"
    return torch.device(device)


class WriteProperlyHfVannify(EnglishAgentInterface):

    def __init__(self):
        """
        vennify/t5-base-grammar-correction: This model generates a revised version of inputted text
        with the goal of containing fewer grammatical errors. It was trained with Happy Transformer
        using a dataset called JFLEG. Here's a full article on how to train a similar model.
        """
        super().__init__()
        self.args = dict(GENERATE_KWARGS)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
        self.device = _pick_device()
        self.model.to(self.device)
        self.model.eval()

    def write_properly(self, input_text, max_length=256):
        # max_length is accepted for interface compatibility only: the old
        # implementation ignored it and always generated at most 50 tokens.
        input_text = f"grammar: {input_text}."
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **self.args)
        edited_text = self.tokenizer.decode(
            outputs[0], skip_special_tokens=True,
            clean_up_tokenization_spaces=False)

        return edited_text
