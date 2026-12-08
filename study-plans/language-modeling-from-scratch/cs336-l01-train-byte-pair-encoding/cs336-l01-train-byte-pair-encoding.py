def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    seqs = [list(s.encode("utf-8")) for s in corpus]      # new lists: corpus untouched
    vocab = {i: bytes([i]) for i in range(256)}           # id -> bytes
    learned, merges = [], []
    new_id = 256
    while new_id < vocab_size:
        counts = {}
        for seq in seqs:                                  # never across strings
            for pair in zip(seq, seq[1:]):                # overlapping pairs
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break                                         # nothing left to merge
        a, b = max(counts, key=lambda p: (counts[p], vocab[p[0]], vocab[p[1]]))
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append([a, b, new_id])
        learned.append([new_id, list(vocab[new_id])])
        for k, seq in enumerate(seqs):                    # replace left->right, no overlap
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                    out.append(new_id); i += 2
                else:
                    out.append(seq[i]); i += 1
            seqs[k] = out
        new_id += 1
    return {"vocab": learned, "merges": merges}
