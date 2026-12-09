# Adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/nanochat/loss_eval.py   (bits-per-byte evaluation)
#   https://github.com/karpathy/nanochat/blob/master/nanochat/core_eval.py   (the CORE / DCLM harness)
"""
Evaluation helpers for base models.

Two metric families live here:

1. `evaluate_loss_metrics` — single forward pass over a batch stream that returns
   per-token mean cross-entropy (nats), canonical perplexity (`exp(loss)`), and —
   when `token_bytes` is provided — bits-per-byte. Both PPL and BPB use the same
   valid-token mask so they remain mutually consistent. `evaluate_bpb` is a thin
   wrapper for the bits-per-byte case.

2. CORE metric (DCLM, https://arxiv.org/abs/2406.11794) — multi-task zero/few-shot
   eval covering multiple_choice, schema, and language_modeling tasks. This file
   contains the prompt-rendering, batching, and per-example machinery; the task
   registry and dataset loading are in `scripts/base_eval.py` (`evaluate_core`).

PPL is tokenizer-dependent (different vocabularies → different per-token loss
on the same text). BPB is the comparable-across-tokenizers analog. Report both
when comparing models that share a tokenizer; report BPB-only across tokenizers.

Known discrepancy: squad scores ~31% here vs ~37% in the reference implementation. Every
model is scored by this same harness, so paired comparisons share it.
"""
import math
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
from jinja2 import Template


# -----------------------------------------------------------------------------
# loss metrics: perplexity (PPL) and bits-per-byte (BPB)

@torch.no_grad()
def evaluate_loss_metrics(model, batches, steps, token_bytes=None):
    """
    Single forward pass over `steps` batches. Returns a dict:
      - 'loss': mean cross-entropy in nats per non-ignored target token.
      - 'ppl' : exp(loss) — canonical perplexity. Tokenizer-dependent.
      - 'bpb' : nats / (ln(2) * total target bytes). Tokenizer-INdependent.
                Only present when `token_bytes` is provided.

    Valid-token mask:
      Targets with `ignore_index` (< 0) are always skipped.
      When `token_bytes` is given, tokens whose entry is 0 (e.g. `<|bos|>`) are
      also skipped — so PPL and BPB stay mutually consistent (same numerator,
      compatible denominators).

    `token_bytes`: 1D tensor of shape (vocab_size,) giving the byte length of
    each token id (0 for tokens to exclude from both loss and byte counts).
    """
    device = next(model.parameters()).device
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=device)
    total_tokens = torch.tensor(0, dtype=torch.int64, device=device)
    total_bytes = torch.tensor(0, dtype=torch.int64, device=device)

    batch_iter = iter(batches)
    for _ in range(steps):
        # Loaders may yield (x, y) or (x, y, state_dict); keep only x, y.
        x, y, *_ = next(batch_iter)
        logits = model(x)  # [B, T, V], float32 after softcap
        B, T, V = logits.shape
        loss2d = F.cross_entropy(
            logits.view(B * T, V),
            y.view(B * T),
            reduction='none',
            ignore_index=-1,
        ).view(-1)
        y_flat = y.view(-1)
        valid = y_flat >= 0

        if token_bytes is not None:
            # Index token_bytes with safe (clamped) ids so ignored positions
            # don't read out-of-range; the mask below zeros them anyway.
            y_safe = torch.where(valid, y_flat, torch.zeros_like(y_flat))
            num_bytes = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y_flat, dtype=token_bytes.dtype),
            )
            mask = num_bytes > 0
            total_bytes += num_bytes.sum()
        else:
            mask = valid

        total_nats += (loss2d * mask).sum()
        total_tokens += mask.sum()

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
        if token_bytes is not None:
            dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)

    nats = total_nats.item()
    tokens = total_tokens.item()
    out: dict = {}
    if tokens == 0:
        out['loss'] = float('inf')
        out['ppl'] = float('inf')
    else:
        mean_loss = nats / tokens
        out['loss'] = mean_loss
        # Guard against overflow in `exp` for very large losses (untrained models).
        out['ppl'] = math.exp(mean_loss) if mean_loss < 700 else float('inf')
    if token_bytes is not None:
        bytes_total = total_bytes.item()
        out['bpb'] = float('inf') if bytes_total == 0 else nats / (math.log(2) * bytes_total)
    return out


def evaluate_bpb(model, batches, steps, token_bytes):
    """Convenience wrapper around `evaluate_loss_metrics` returning only BPB."""
    return evaluate_loss_metrics(model, batches, steps, token_bytes)['bpb']


# -----------------------------------------------------------------------------
# CORE metric — prompt rendering utilities

def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(choice=choice, **context) for choice in item['choices']]
    return prompts


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """
    Render complete prompt for a language modeling task.
    We manually trim the context because some datasets have trailing whitespace
    that would otherwise get absorbed into the next token on the continuation side.
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompt_without = template.render(include_continuation=False, **context).strip()
    prompt_with = template.render(include_continuation=True, **context)
    return [prompt_without, prompt_with]


# -----------------------------------------------------------------------------
# CORE metric — batching utilities

def find_common_length(token_sequences, direction='left'):
    """Length of the common prefix ('left') or suffix ('right') across token sequences."""
    min_len = min(len(seq) for seq in token_sequences)
    indices = {
        'left': range(min_len),
        'right': range(-1, -min_len - 1, -1),
    }[direction]
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id):
    """Stack a list of token sequences, right-padded to the longest."""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def batch_sequences_mc(tokenizer, prompts):
    # Multiple choice: contexts are identical, continuations differ (common prefix).
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    answer_start_idx = find_common_length(tokens, direction='left')
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts):
    # Schema: contexts differ, continuation is identical (common suffix).
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    suffix_length = find_common_length(tokens, direction='right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    # LM: two prompts (without / with continuation); only `with` is forwarded.
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    return [tokens_with], [start_idx], [end_idx]


# -----------------------------------------------------------------------------
# CORE metric — model forward and per-example scoring

@torch.no_grad()
def forward_model(model, input_ids):
    """
    Take a [B, T] tensor of token ids, return ([B, T] losses, [B, T] argmax predictions).
    The last column of losses is nan since there is no autoregressive target there.
    """
    batch_size, seq_len = input_ids.size()
    logits = model(input_ids)
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    losses = F.cross_entropy(
        logits.view(batch_size * seq_len, -1),
        target_ids.view(batch_size * seq_len),
        reduction='none',
    ).view(batch_size, seq_len)
    losses[:, -1] = float('nan')
    predictions = logits.argmax(dim=-1)
    return losses, predictions


@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta):
    """Evaluate a single example, return True if correct, False otherwise."""
    item = data[idx]
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    fewshot_examples = []
    if num_fewshot > 0:
        rng = random.Random(1234 + idx)
        available_indices = [i for i in range(len(data)) if i != idx]
        # Clamp so smoke-test runs with --max-per-task < num_fewshot still work.
        k = min(num_fewshot, len(available_indices))
        fewshot_indices = rng.sample(available_indices, k)
        fewshot_examples = [data[i] for i in fewshot_indices]

    if task_type == 'multiple_choice':
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == 'schema':
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == 'language_modeling':
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Truncate sequences to the model's seq_len, shifting indices accordingly.
    max_tokens = getattr(getattr(model, 'config', None), 'seq_len', None)
    if max_tokens is not None:
        new_tokens, new_start_idxs, new_end_idxs = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_tokens:
                num_to_crop = len(t) - max_tokens
                new_tokens.append(t[-max_tokens:])
                new_start_idxs.append(s - num_to_crop)
                new_end_idxs.append(e - num_to_crop)
                assert s - num_to_crop >= 0 and e - num_to_crop >= 0, \
                    "continuation span fell outside the truncated window"
            else:
                new_tokens.append(t)
                new_start_idxs.append(s)
                new_end_idxs.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

    pad_token_id = tokenizer.get_bos_token_id()  # BOS works fine as pad here
    input_ids = stack_sequences(tokens, pad_token_id).to(device)

    losses, predictions = forward_model(model, input_ids)

    if task_type == 'language_modeling':
        si, ei = start_idxs[0], end_idxs[0]
        # predictions[i] predict input_ids[i+1] autoregressively
        predicted_tokens = predictions[0, si - 1:ei - 1]
        actual_tokens = input_ids[0, si:ei]
        is_correct = torch.all(predicted_tokens == actual_tokens).item()
    elif task_type in ('multiple_choice', 'schema'):
        mean_losses = [losses[i, si - 1:ei - 1].mean().item()
                       for i, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
        pred_idx = mean_losses.index(min(mean_losses))
        is_correct = pred_idx == item['gold']
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    return is_correct


def evaluate_task(model, tokenizer, data, device, task_meta):
    """
    Evaluate one task across all examples in `data`. Work is striped across ranks
    when run under torchrun; results are all-reduced at the end.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    correct = torch.zeros(len(data), dtype=torch.float32, device=device)
    for idx in range(rank, len(data), world_size):
        correct[idx] = float(evaluate_example(idx, model, tokenizer, data, device, task_meta))
    if world_size > 1:
        dist.barrier()
        dist.all_reduce(correct, op=dist.ReduceOp.SUM)
    return correct.mean().item()
