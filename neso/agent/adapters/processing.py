"""Lazy Hugging Face loading for the checkpoint served by SGLang."""


def load_tokenizer(checkpoint, **kwargs):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(checkpoint, **kwargs)


def load_processor(checkpoint, **kwargs):
    from transformers import AutoProcessor, ProcessorMixin

    processor = AutoProcessor.from_pretrained(checkpoint, **kwargs)
    if not isinstance(processor, ProcessorMixin):
        raise ValueError("The checkpoint must include a multimodal Hugging Face processor")
    return processor


def supported_reasoning_efforts(tokenizer, processor):
    """Advertise only effort controls implemented by both checkpoint templates.

    Qwen3.8 (Neso-27B) changes its prompt for low/xhigh; Qwen3.5
    (Neso-4B) ignores this kwarg. Probe rendering only, without inference,
    so checkpoint paths and the upstream display name cannot change policy.
    """
    from . import DEFAULT_REASONING_EFFORT, REASONING_EFFORTS

    messages = [{"role": "user", "content": [{"type": "text", "text": "Reply OK."}]}]
    supported = set(REASONING_EFFORTS)
    for renderer in (tokenizer, processor):
        def render(effort):
            text = renderer.apply_chat_template(
                messages, tools=None, tokenize=False, add_generation_prompt=True,
                reasoning_effort=effort,
            )
            if not isinstance(text, str):
                raise ValueError("Chat template must render a string")
            return text

        baseline = render(DEFAULT_REASONING_EFFORT)
        for effort in REASONING_EFFORTS:
            if effort == DEFAULT_REASONING_EFFORT:
                continue
            try:
                changed = render(effort) != baseline
            except Exception:
                # Optional controls rejected by a custom template are not
                # advertised. The required medium render above must succeed.
                changed = False
            if not changed:
                supported.discard(effort)
    return tuple(effort for effort in REASONING_EFFORTS if effort in supported)
