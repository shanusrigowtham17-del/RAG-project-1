"""Optional CPU generation with a small coding model."""

from functools import lru_cache
from threading import Lock

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
_model_lock = Lock()


@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def complete(system, context):
    import torch

    # Avoid concurrent model downloads and keep peak CPU memory predictable.
    with _model_lock:
        tokenizer, model = load_model()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": context},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=90,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
