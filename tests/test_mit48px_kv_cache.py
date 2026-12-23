import doctest
from typing import List, Tuple
import unittest

import einops
import torch

from ballontranslator.modules.ocr import mit48px
from ballontranslator.modules.ocr.mit48px import (
    OCR,
    XPOS,
    XposMultiheadAttention,
    rotate_every_two,
)


def _reference_infer_beam_batch_tensor(
    model: OCR,
    img: torch.FloatTensor,
    img_widths: List[int],
    beams_k: int = 5,
    start_tok: int = 1,
    end_tok: int = 2,
    max_finished_hypos: int = 2,
    max_seq_length: int = 40,
) -> List[Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Uncached reference beam search using OCR.decoder_forward for parity tests."""
    N, C, H, _ = img.shape
    assert H == 48 and C == 3

    memory = model.backbone(img)
    memory = einops.rearrange(memory, "N C 1 W -> N W C")
    valid_feats_length = [(x + 3) // 4 + 2 for x in img_widths]
    input_mask = torch.zeros(N, memory.size(1), dtype=torch.bool, device=img.device)
    for i, length in enumerate(valid_feats_length):
        input_mask[i, length:] = True
    memory = model.encoders(memory, input_mask)

    out_idx = torch.full((N, 1), start_tok, dtype=torch.long, device=img.device)
    cached_activations = torch.zeros(
        N, len(model.decoders) + 1, max_seq_length, memory.size(-1), device=img.device, dtype=memory.dtype
    )
    idx_embedded = model.embd(out_idx[:, -1:])

    decoded, cached_activations = model.decoder_forward(
        idx_embedded, cached_activations, memory, input_mask, 0
    )
    pred_char_logprob = model.pred(model.pred1(decoded)).log_softmax(-1)
    pred_chars_values, pred_chars_index = torch.topk(pred_char_logprob, beams_k, dim=1)

    out_idx = torch.cat(
        [out_idx.unsqueeze(1).expand(-1, beams_k, -1), pred_chars_index.unsqueeze(-1)],
        dim=-1,
    ).reshape(-1, 2)
    log_probs = pred_chars_values.view(-1, 1)
    memory = memory.repeat_interleave(beams_k, dim=0)
    input_mask = input_mask.repeat_interleave(beams_k, dim=0)
    cached_activations = cached_activations.repeat_interleave(beams_k, dim=0)
    batch_index = torch.arange(N, device=img.device).repeat_interleave(beams_k, dim=0)

    finished_hypos = {}
    N_remaining = N
    completed_steps = 1

    for step in range(1, max_seq_length):
        idx_embedded = model.embd(out_idx[:, -1:])
        decoded, cached_activations = model.decoder_forward(
            idx_embedded, cached_activations, memory, input_mask, step
        )
        completed_steps = step + 1
        pred_char_logprob = model.pred(model.pred1(decoded)).log_softmax(-1)
        pred_chars_values, pred_chars_index = torch.topk(pred_char_logprob, beams_k, dim=1)

        finished = out_idx[:, -1] == end_tok
        pred_chars_values[finished] = 0
        pred_chars_index[finished] = end_tok

        new_out_idx = out_idx.unsqueeze(1).expand(-1, beams_k, -1)
        new_out_idx = torch.cat([new_out_idx, pred_chars_index.unsqueeze(-1)], dim=-1)
        new_out_idx = new_out_idx.view(N_remaining, -1, step + 2)
        new_log_probs = (
            log_probs.unsqueeze(1).expand(-1, beams_k, -1) + pred_chars_values.unsqueeze(-1)
        ).view(N_remaining, -1)

        batch_topk_log_probs, batch_topk_indices = new_log_probs.topk(beams_k, dim=1)
        expanded_topk_indices = batch_topk_indices.unsqueeze(-1).expand(-1, -1, new_out_idx.shape[-1])
        out_idx = torch.gather(new_out_idx, 1, expanded_topk_indices).reshape(-1, step + 2)
        log_probs = batch_topk_log_probs.view(-1, 1)

        finished_counts = (out_idx[:, -1] == end_tok).view(N_remaining, beams_k).sum(dim=1)
        finished_batch_indices = (finished_counts >= max_finished_hypos).nonzero(as_tuple=False).view(-1)
        if finished_batch_indices.numel() == 0:
            continue

        finished_list = finished_batch_indices.tolist()
        for idx in finished_list:
            batch_log_probs = batch_topk_log_probs[idx]
            best_beam_idx = int(batch_log_probs.argmax().item())
            beam_row = idx * beams_k + best_beam_idx
            finished_hypos[batch_index[beams_k * idx].item()] = (
                out_idx[beam_row],
                torch.exp(batch_log_probs[best_beam_idx]).item(),
                cached_activations[beam_row, -1, :completed_steps].clone(),
            )

        remaining_indexs = [
            i * beams_k + j
            for i in range(N_remaining)
            if i not in finished_list
            for j in range(beams_k)
        ]
        if not remaining_indexs:
            break

        N_remaining = len(remaining_indexs) // beams_k
        sel = torch.tensor(remaining_indexs, dtype=torch.long, device=img.device)
        out_idx = out_idx.index_select(0, sel)
        log_probs = log_probs.index_select(0, sel)
        memory = memory.index_select(0, sel)
        cached_activations = cached_activations.index_select(0, sel)
        input_mask = input_mask.index_select(0, sel)
        batch_index = batch_index.index_select(0, sel)

    if len(finished_hypos) < N:
        active_log_probs = log_probs.view(N_remaining, beams_k)
        for active_idx in range(N_remaining):
            original_idx = batch_index[active_idx * beams_k].item()
            if original_idx in finished_hypos:
                continue
            best_beam_idx = int(active_log_probs[active_idx].argmax().item())
            beam_idx = active_idx * beams_k + best_beam_idx
            final_idx = out_idx[beam_idx]
            seq_len = max(final_idx.numel() - 1, 1)
            finished_hypos[original_idx] = (
                final_idx,
                torch.exp(log_probs[beam_idx] / seq_len).item(),
                cached_activations[beam_idx, -1, :completed_steps],
            )

    result = []
    for i in range(N):
        final_idx, prob, decoded = finished_hypos[i]
        color_feats = model.color_pred1(decoded.unsqueeze(0))
        result.append(
            (
                final_idx[1:],
                prob,
                model.color_pred_fg(color_feats)[0],
                model.color_pred_bg(color_feats)[0],
                model.color_pred_fg_ind(color_feats)[0],
                model.color_pred_bg_ind(color_feats)[0],
            )
        )
    return result


class Mit48pxKVCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)

    def test_xpos_precomputed_tables_match_forward(self) -> None:
        head_dim = 80
        scale_base = 320
        max_steps = 40
        xpos = XPOS(head_dim=head_dim, scale_base=scale_base)
        sq_sin, sq_cos, sk_sin, sk_cos, cq_sin, cq_cos = xpos.precompute_step_tables(
            max_steps, torch.device("cpu"), torch.float32
        )

        # Self-attention: q · k must match across every decode step despite min_pos shifts.
        q_seq = torch.randn(4, max_steps, head_dim)
        k_seq = torch.randn(4, max_steps, head_dim)
        cached_k = torch.empty_like(k_seq)
        for step in range(max_steps):
            k_step = k_seq[:, step : step + 1, :]
            cached_k[:, step : step + 1, :] = (
                k_step * sk_cos[step] + rotate_every_two(k_step) * sk_sin[step]
            )
            q_step = q_seq[:, step : step + 1, :]
            q_cached = q_step * sq_cos[step] + rotate_every_two(q_step) * sq_sin[step]
            scores_cached = torch.bmm(q_cached, cached_k[:, : step + 1, :].transpose(1, 2))

            q_ref = xpos(q_step, offset=step, downscale=False)
            k_ref = xpos(k_seq[:, : step + 1, :], offset=0, downscale=True)
            scores_ref = torch.bmm(q_ref, k_ref.transpose(1, 2))
            torch.testing.assert_close(scores_cached, scores_ref, atol=1e-5, rtol=1e-5)

        # Cross-attention: query step rotation must match exact XPOS.forward(offset=step).
        for mem_len in (7, 16, 33):
            k_mem = torch.randn(4, mem_len, head_dim)
            k_mem_ref = xpos(k_mem, offset=0, downscale=True)
            for step in range(max_steps):
                q_step = q_seq[:, step : step + 1, :]
                q_cached = q_step * cq_cos[step] + rotate_every_two(q_step) * cq_sin[step]
                q_ref = xpos(q_step, offset=step, downscale=False)
                torch.testing.assert_close(q_cached, q_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(
                    torch.bmm(q_cached, k_mem_ref.transpose(1, 2)),
                    torch.bmm(q_ref, k_mem_ref.transpose(1, 2)),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_attention_cached_self_and_cross_match_uncached_forward(self) -> None:
        embed_dim = 64
        num_heads = 4
        steps = 12
        bsz = 2
        beams_k = 3
        mem_len = 15

        self_attn = XposMultiheadAttention(embed_dim, num_heads, self_attention=True).eval()
        cross_attn = XposMultiheadAttention(embed_dim, num_heads, encoder_decoder_attention=True).eval()

        sq_sin, sq_cos, sk_sin, sk_cos, _, _ = self_attn.xpos.precompute_step_tables(
            steps, torch.device("cpu"), torch.float32
        )
        _, _, _, _, cq_sin, cq_cos = cross_attn.xpos.precompute_step_tables(
            steps, torch.device("cpu"), torch.float32
        )

        seq = torch.randn(bsz * beams_k, steps, embed_dim)
        memory = torch.randn(bsz, mem_len, embed_dim)
        memory_mask = torch.zeros(bsz, mem_len, dtype=torch.bool)
        memory_mask[0, 11:] = True
        memory_mask[1, 14:] = True

        k_cache = torch.empty(bsz * beams_k, num_heads, steps, embed_dim // num_heads)
        v_cache = torch.empty_like(k_cache)
        cross_k, cross_v = cross_attn.project_cross_kv(memory)
        memory_rep = memory.repeat_interleave(beams_k, dim=0)
        mask_rep = memory_mask.repeat_interleave(beams_k, dim=0)

        with torch.no_grad():
            for step in range(steps):
                x_step = seq[:, step : step + 1, :]
                out_self_cached = self_attn.forward_cached_self(
                    x_step,
                    k_cache,
                    v_cache,
                    step,
                    sq_sin[step],
                    sq_cos[step],
                    sk_sin[step],
                    sk_cos[step],
                )
                prefix = seq[:, : step + 1, :]
                out_self_ref, _ = self_attn(x_step, prefix, prefix, q_offset=step)
                torch.testing.assert_close(out_self_cached, out_self_ref, atol=1e-5, rtol=1e-5)

                out_cross_cached = cross_attn.forward_cached_cross(
                    x_step,
                    cross_k,
                    cross_v,
                    memory_mask,
                    cq_sin[step],
                    cq_cos[step],
                    beams_k=beams_k,
                )
                out_cross_ref, _ = cross_attn(
                    x_step,
                    memory_rep,
                    memory_rep,
                    key_padding_mask=mask_rep,
                    q_offset=step,
                )
                torch.testing.assert_close(out_cross_cached, out_cross_ref, atol=1e-5, rtol=1e-5)

    def _build_small_ocr(self) -> OCR:
        dictionary = ["<PAD>", "<S>", "</S>", "<SP>", "a", "b", "c", "d", "e", "f", "g", "h"]
        model = OCR(dictionary, max_len=64)
        model.eval()
        return model

    def _assert_beam_results_close(self, got, expected) -> None:
        self.assertEqual(len(got), len(expected))
        for (g_ids, g_prob, g_fg, g_bg, g_fgi, g_bgi), (
            e_ids, e_prob, e_fg, e_bg, e_fgi, e_bgi
        ) in zip(got, expected):
            self.assertEqual(g_ids.tolist(), e_ids.tolist())
            self.assertAlmostEqual(g_prob, e_prob, places=5)
            torch.testing.assert_close(g_fg, e_fg, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(g_bg, e_bg, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(g_fgi, e_fgi, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(g_bgi, e_bgi, atol=1e-5, rtol=1e-5)

    def test_infer_beam_batch_tensor_matches_reference_across_cache_growth_and_pruning(self) -> None:
        model = self._build_small_ocr()
        img = torch.randn(3, 3, 48, 96)
        widths = [48, 72, 92]

        with torch.no_grad():
            # Cross the 32-step initial cache growth boundary and test non-terminating fallback.
            got_grow = model.infer_beam_batch_tensor(
                img, widths, beams_k=3, end_tok=999, max_finished_hypos=2, max_seq_length=36
            )
            ref_grow = _reference_infer_beam_batch_tensor(
                model, img, widths, beams_k=3, end_tok=999, max_finished_hypos=2, max_seq_length=36
            )
            self._assert_beam_results_close(got_grow, ref_grow)

            # Edge cases: single step and single beam.
            got_one_step = model.infer_beam_batch_tensor(
                img[:2], widths[:2], beams_k=2, max_seq_length=1
            )
            ref_one_step = _reference_infer_beam_batch_tensor(
                model, img[:2], widths[:2], beams_k=2, max_seq_length=1
            )
            self._assert_beam_results_close(got_one_step, ref_one_step)

            got_one_beam = model.infer_beam_batch_tensor(
                img[:2], widths[:2], beams_k=1, max_finished_hypos=1, max_seq_length=10
            )
            ref_one_beam = _reference_infer_beam_batch_tensor(
                model, img[:2], widths[:2], beams_k=1, max_finished_hypos=1, max_seq_length=10
            )
            self._assert_beam_results_close(got_one_beam, ref_one_beam)

            # Staggered termination: sample 0 finishes early, sample 1 mid-run,
            # and sample 2 hits max_seq_length fallback, exercising batch pruning.
            orig_pred = model.pred

            class _StagedPred(torch.nn.Module):
                def __init__(self, base_pred: torch.nn.Module) -> None:
                    super().__init__()
                    self.base_pred = base_pred
                    self.step_idx = 0

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    logits = self.base_pred(x).clone()
                    idx = self.step_idx
                    self.step_idx += 1
                    logits[:, 2] = -20.0
                    if idx >= 2 and logits.size(0) == 9:
                        logits[:3, 2] = 20.0
                    elif idx >= 5 and logits.size(0) == 6:
                        logits[:3, 2] = 20.0
                    return logits

            def _run_with_staggered_eos(runner):
                model.pred = _StagedPred(orig_pred)
                try:
                    return runner()
                finally:
                    model.pred = orig_pred

            got_staggered = _run_with_staggered_eos(
                lambda: model.infer_beam_batch_tensor(
                    img, widths, beams_k=3, end_tok=2, max_finished_hypos=2, max_seq_length=12
                )
            )
            ref_staggered = _run_with_staggered_eos(
                lambda: _reference_infer_beam_batch_tensor(
                    model, img, widths, beams_k=3, end_tok=2, max_finished_hypos=2, max_seq_length=12
                )
            )
            self._assert_beam_results_close(got_staggered, ref_staggered)
            self.assertLess(got_staggered[0][0].numel(), got_staggered[1][0].numel())
            self.assertLess(got_staggered[1][0].numel(), got_staggered[2][0].numel())

    def test_xpos_doctest(self) -> None:
        failures, attempted = doctest.testmod(mit48px, verbose=False)
        self.assertGreater(attempted, 0)
        self.assertEqual(failures, 0)


if __name__ == "__main__":
    unittest.main()
