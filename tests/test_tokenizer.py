from __future__ import annotations

import torch

from dlm.tokenizer import build_sentencepiece_luts, ce_to_bpb, token_byte_count


class FakeSentencePiece:
    pieces = ["<unk>", "▁a", "b", "▁cd"]

    def vocab_size(self):
        return len(self.pieces)

    def is_control(self, token_id):
        return False

    def is_unknown(self, token_id):
        return token_id == 0

    def is_unused(self, token_id):
        return False

    def is_byte(self, token_id):
        return False

    def id_to_piece(self, token_id):
        return self.pieces[token_id]


def test_sentencepiece_luts_and_bpb_proxy():
    luts = build_sentencepiece_luts(FakeSentencePiece(), vocab_size=4, device=torch.device("cpu"))
    prev = torch.tensor([1, 2])
    target = torch.tensor([2, 3])
    byte_count = token_byte_count(prev, target, *luts)
    assert byte_count.tolist() == [1, 3]
    bpb = ce_to_bpb(1.0, prev, target, luts)
    assert bpb is not None
    assert bpb > 0
