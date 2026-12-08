def encode(text: str, merges: list[list[int]]) -> list[int]:
    """
    Returns token IDs after applying the ordered merge rules.
    """
    def merge(ids, a, b, new):
        res = []
        i = 0
        while i < (len(ids) -1 ):
            if ids[i] != a or ids[i+1] != b:
                res.append(ids[i])
                i += 1
            # elif ids[i] == a and ids[i+1] ==b:
            else:
                res.append(new)
                i += 2
    
        if i + 1 == len(ids):
            res.append(ids[i])
    
        return res
    
    tex_lis = list(text.encode("utf-8"))
    for a, b , new in merges:
        tex_lis = merge(tex_lis, a,b,new)

    return tex_lis

def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
    """
    Returns the text reconstructed from the token bytes.
    """
    res = []
    for num in ids:
        if num in vocab:
            for i in vocab[num]:
                res.append(i)

    text = bytes(res).decode("utf-8", errors="replace")

    return text
