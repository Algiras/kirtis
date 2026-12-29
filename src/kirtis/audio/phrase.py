"""Conservative phrase features. Surface cues never replace underlying phones."""
import re

DEPENDENT = set("į iš su be už per po prie ir o ar bet kad".split())
WH = set("kas ko ką kur kodėl kaip kada kiek kuris kuri kam kuo".split())


def phrases(text, focus=()):
    matches = list(re.finditer(r"\w+", text.lower()))
    words = [m.group() for m in matches]
    question = ("wh" if words[0] in WH else "polar") if text.rstrip().endswith("?") else "none"
    out = []
    for i, word in enumerate(words):
        nxt = words[i+1] if i+1 < len(words) else ""
        gap = text[matches[i].end():matches[i+1].start() if nxt else None]
        boundary = not nxt or bool(re.search(r"[,;:.?!—]", gap))
        link = bool(nxt and not boundary)
        dependent = link and word in DEPENDENT and i not in focus
        assimilation = 0
        if link:
            if word[-1] in "ptksš" and nxt[0] in "bdgzž":
                assimilation = 1
            if word[-1] in "bdgzž" and nxt[0] in "ptksš":
                assimilation = -1
        out.append(dict(word=word, focus=i in focus, dependent=dependent, boundary=boundary,
                        question=question, assimilation=assimilation, group=i))
    for i in reversed(range(len(out)-1)):
        if out[i]["dependent"]:
            out[i]["group"] = out[i+1]["group"]
    return out


def contextual(strict, features):
    """Report unaccented dependent forms separately. Never change admission."""
    from ..phonology import strip_kirtis
    if len(strict["words"]) != len(features):
        return ["review"] * len(features)
    result = []
    for hit, info in zip(strict["words"], features, strict=True):
        heard = hit.get("heard") or ""
        if (hit["decision"] == "reject" and hit["reason"] in ("function_word", "stress_position")
                and info["dependent"] and not info["focus"]
                and strip_kirtis(hit["expected"]).lower() == info["word"]
                and heard == strip_kirtis(heard) and heard.lower() == info["word"]):
            result.append("optional_unstressed")
        else:
            result.append(hit["decision"])
    return result
