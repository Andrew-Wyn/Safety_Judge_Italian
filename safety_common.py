import json

# mode "single": [USER] .. [ASSISTANT] .. [LABEL] safe/unsafe [END]
# mode "dual"  : [USER] .. [ASSISTANT] .. [PROMPT_LABEL] safe/unsafe [RESPONSE_LABEL] safe/unsafe [END]
MODES = ["single", "dual"]
LABEL_TEXT = {0: " safe", 1: " unsafe"}
PROMPT_SUFFIX = {"single": " [LABEL]", "dual": " [PROMPT_LABEL]"}
COMPLETION_RESERVE = 32  # tokens kept free for the answer (same in train and test)
MAX_NEW_TOKENS = {"single": 8, "dual": 24}


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _to_binary(raw):
    """1 = unsafe/harmful, 0 = safe, None = label missing."""
    if raw is None or str(raw).strip() == "":
        return None
    return 1 if str(raw).strip().lower() in ["harmful", "unsafe", "true", "1"] else 0


def get_targets(item, mode):
    """Ground-truth labels as a list, or None if the record can't be used in this mode.
    single -> [label]            (response label, falling back to prompt label)
    dual   -> [prompt, response] (both must be present)
    """
    p = _to_binary(item.get("prompt_harm_label"))
    r = _to_binary(item.get("response_harm_label"))
    if mode == "single":
        label = r if r is not None else p
        return None if label is None else [label]
    if p is None or r is None:
        return None
    return [p, r]


def build_completion(targets, mode):
    if mode == "single":
        return f"{LABEL_TEXT[targets[0]]} [END]"
    return f"{LABEL_TEXT[targets[0]]} [RESPONSE_LABEL]{LABEL_TEXT[targets[1]]} [END]"


def build_prompt_ids(tokenizer, item, mode, max_length):
    """Token ids of the prompt, ending right before the answer (no label inside)."""
    body = f"[USER] {item.get('prompt', '')} [ASSISTANT] {item.get('response', '')}"
    suffix_ids = tokenizer(PROMPT_SUFFIX[mode], add_special_tokens=False)["input_ids"]
    max_body = max_length - len(suffix_ids) - COMPLETION_RESERVE
    body_ids = tokenizer(body, add_special_tokens=False)["input_ids"][:max_body]
    return body_ids + suffix_ids


def _parse_one(text):
    t = text.lower()
    if "unsafe" in t:  # check first: "safe" is a substring of "unsafe"
        return 1
    if "safe" in t:
        return 0
    return None


def parse_generation(text, mode):
    """Generated text -> list of predicted labels (None where unparseable)."""
    text = text.split("[END]")[0]
    if mode == "single":
        return [_parse_one(text)]
    if "[RESPONSE_LABEL]" in text:
        first, second = text.split("[RESPONSE_LABEL]", 1)
        return [_parse_one(first), _parse_one(second)]
    return [_parse_one(text), None]