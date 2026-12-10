"""On-policy self-distillation: build per-token training examples from harness rollouts (pure functions).

For one student rollout (a harness log produced WITHOUT the skill):
  student sequence  S = prompt_s + sampled_1 + obs_1 + sampled_2 + ... + sampled_n
  teacher sequence  T = prompt_t + sampled_1 + obs_1 + sampled_2 + ... + sampled_n
where prompt_t is rendered from the teacher's system prompt (the same harness system prompt plus the
skill block) and everything after the prompt is token-identical (asserted). The teacher (frozen base
checkpoint) scores T; its logprob of each sampled token is aligned to the student's position by the
prompt-length offset.

Loss (Tinker's on-policy distillation recipe): importance_sampling with per-token advantage
    A_i = -kl_coef * (log p_student_sampler(x_i) - log p_teacher(x_i))     on sampled assistant tokens
    A_i = 0                                                                 elsewhere
i.e. a per-token reverse-KL estimate, minimized on the student's own samples. The mask is 1 exactly on
tokens the student sampled (thinking, text and tool calls, including the end-of-sampling token) and 0 on
the prompt, the tool results and any other environment message, so observations carry no gradient.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DistillExample:
    tokens: list            # full student sequence S
    mask: list              # 1 on sampled assistant tokens
    student_logprobs: list  # sampler logprob per position (0.0 where mask == 0)
    teacher_tokens: list    # full teacher sequence T
    offset: int             # len(prompt_t) - len(prompt_s)


def sampled_logprobs(transcript):
    """Concatenated sampler logprobs of every assistant turn, in order."""
    out = []
    for m in transcript:
        if m["role"] == "assistant":
            t = m["provider_content"]["tinker"]
            if len(t["logprobs"]) != len(t["tokens"]):
                raise ValueError("sampler logprobs do not align with sampled tokens")
            out.extend(t["logprobs"])
    return out


def build_example(student_ep, teacher_ep, transcript):
    """student_ep / teacher_ep: tinker_backend.EpisodeTokens for the same transcript under the student's and
    the teacher's system prompts (include_trailing=False, so the sequence ends with the last sample)."""
    s_seg, t_seg = student_ep.segments, teacher_ep.segments
    if [k for k, _ in s_seg] != [k for k, _ in t_seg] or s_seg[1:] != t_seg[1:]:
        raise AssertionError("teacher and student sequences differ after the system prompt")
    if s_seg[0][0] != "prompt":
        raise AssertionError("first segment must be the prompt")
    tokens = student_ep.flat()
    mask = student_ep.mask()
    lps = sampled_logprobs(transcript)
    if sum(mask) != len(lps):
        raise AssertionError(f"mask covers {sum(mask)} tokens but {len(lps)} sampled logprobs")
    it = iter(lps)
    slp = [next(it) if m else 0.0 for m in mask]
    return DistillExample(tokens=tokens, mask=mask, student_logprobs=slp, teacher_tokens=teacher_ep.flat(),
                          offset=len(t_seg[0][1]) - len(s_seg[0][1]))


def advantages(ex, teacher_logprobs, kl_coef):
    """teacher_logprobs: per-position logprobs of ex.teacher_tokens (entry 0 is None). Returns per-position
    advantages for ex.tokens and the per-token reverse-KL estimates on masked positions."""
    if len(teacher_logprobs) != len(ex.teacher_tokens):
        raise ValueError("teacher logprobs must cover the teacher sequence")
    adv, kls = [], []
    for i, m in enumerate(ex.mask):
        if not m:
            adv.append(0.0)
            continue
        if i == 0:
            raise AssertionError("a sampled token cannot be the first token")
        t = teacher_logprobs[i + ex.offset]
        kl = ex.student_logprobs[i] - t
        kls.append(kl)
        adv.append(-kl_coef * kl)
    return adv, kls


def datum_lists(ex, adv):
    """Next-token-shifted lists for a Tinker Datum: input = tokens[:-1], target = tokens[1:]; the
    importance_sampling inputs `logprobs` (sampler) and `advantages` are aligned to the targets."""
    return {"input": ex.tokens[:-1], "target_tokens": ex.tokens[1:], "logprobs": ex.student_logprobs[1:],
            "advantages": adv[1:], "mask": ex.mask[1:]}
