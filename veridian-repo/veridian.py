"""veridian.py - load a trained Veridian probe and score an LLM live.

Usage:
    from veridian import Veridian
    v = Veridian("veridian_probe.joblib")
    for token, conf, ema in v.stream("Who wrote Hamlet?"):
        print(token, round(ema, 2))
    print(v.ask("Which river flows through Ulm?", mode="retrieve"))

The probe only works with the model it was trained on (Qwen2.5-1.5B-Instruct)
and needs a scikit-learn version compatible with the one used for training.
"""
import json
import urllib.parse
import urllib.request

import joblib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "Answer in one short factual sentence."


class Veridian:
    def __init__(self, probe_path, model_name="Qwen/Qwen2.5-1.5B-Instruct",
                 device="cuda", alpha=0.5):
        saved = joblib.load(probe_path)
        self.probe, self.platt = saved["probe"], saved["platt"]
        self.layer = saved["best_layer"]
        self.thr, self.patience = saved["thr"], saved["patience"]
        self.alpha, self.device = alpha, device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.eos.add(self.tok.eos_token_id)
        self.eos.discard(None)

    def _inputs(self, user, system=SYSTEM):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        return self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True).to(self.device)

    def confidence(self, h):
        """h: numpy activation vector at the probe layer -> P(answer correct)."""
        s = self.probe.decision_function(h.reshape(1, -1))
        return float(self.platt.predict_proba(s.reshape(-1, 1))[0, 1])

    @torch.no_grad()
    def stream(self, question, max_new=40):
        """Yield (token_text, raw_confidence, smoothed_confidence) per token."""
        cur = self._inputs(question)["input_ids"]
        past, ema = None, None
        for _ in range(max_new):
            out = self.model(input_ids=cur, past_key_values=past,
                             use_cache=True, output_hidden_states=True)
            past = out.past_key_values
            nxt = out.logits[0, -1].argmax().view(1, 1)
            if nxt.item() in self.eos:
                break
            h = out.hidden_states[self.layer][0, -1].float().cpu().numpy()
            c = self.confidence(h)
            ema = c if ema is None else self.alpha * c + (1 - self.alpha) * ema
            yield self.tok.decode(nxt[0]), c, ema
            cur = nxt

    def ask(self, question, mode="abstain"):
        """Answer, stopping early if confidence stays low.

        mode: "abstain" -> say "I'm not sure"; "retrieve" -> use Wikipedia.
        Returns a dict: answer, stopped (bool), trace (list of smoothed scores).
        """
        pieces, trace, low = [], [], 0
        for tok_text, _, ema in self.stream(question):
            pieces.append(tok_text)
            trace.append(ema)
            low = low + 1 if ema < self.thr else 0
            if low >= self.patience:
                if mode == "retrieve":
                    ctx = self._wiki(question)
                    if ctx:
                        return {"answer": self._answer_with(question, ctx),
                                "stopped": True, "trace": trace}
                return {"answer": "I'm not sure about this one.",
                        "stopped": True, "trace": trace}
        return {"answer": "".join(pieces), "stopped": False, "trace": trace}

    @staticmethod
    def _wiki(q):
        hdr = {"User-Agent": "Veridian/0.1 (student project)"}
        try:
            u = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
                {"action": "query", "list": "search", "srsearch": q,
                 "format": "json", "srlimit": 1})
            r = json.load(urllib.request.urlopen(
                urllib.request.Request(u, headers=hdr), timeout=10))
            title = r["query"]["search"][0]["title"].replace(" ", "_")
            u2 = ("https://en.wikipedia.org/api/rest_v1/page/summary/"
                  + urllib.parse.quote(title))
            s = json.load(urllib.request.urlopen(
                urllib.request.Request(u2, headers=hdr), timeout=10))
            return s.get("extract", "")
        except Exception:
            return ""

    @torch.no_grad()
    def _answer_with(self, q, ctx, max_new=40):
        ids = self._inputs(
            f"Context: {ctx}\n\nQuestion: {q}",
            system="Answer in one short factual sentence. "
                   "Use the context if it is relevant.")
        out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:],
                               skip_special_tokens=True)
