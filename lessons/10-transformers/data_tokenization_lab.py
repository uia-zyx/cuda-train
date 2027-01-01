"""Original, offline CPU data engineering exercises. Standard Python only.
Synthetic strings; no private data, networks, external corpora or model weights.
This byte-BPE and unigram segmenter illustrate algorithms, not GPT/SentencePiece compatibility.
"""
import collections
import hashlib
import json
import math
import random
import unicodedata


def nfc(text):
    return unicodedata.normalize("NFC", text)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def merge(seq, pair, replacement):
    result = []
    i = 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result


class ByteBPE:
    """Whole-document UTF-8 bytes, no normalization, no GPT regex pretokenizer."""
    def __init__(self):
        self.pieces = {i: bytes([i]) for i in range(256)}
        self.merges = []

    def train(self, documents, steps):
        if steps < 0 or self.merges:
            raise ValueError("fresh trainer and nonnegative steps")
        corpus = [list(doc.encode("utf-8")) for doc in documents]
        for _ in range(steps):
            counts = collections.Counter(pair for seq in corpus for pair in zip(seq,seq[1:]))
            if not counts:
                break
            # Explicit deterministic tie-break on numeric pair IDs.
            pair = min(counts, key=lambda p:(-counts[p],p))
            ident = len(self.pieces)
            self.pieces[ident] = self.pieces[pair[0]] + self.pieces[pair[1]]
            self.merges.append((pair,ident))
            corpus = [merge(seq,pair,ident) for seq in corpus]
        return corpus

    def encode(self,text):
        seq = list(text.encode("utf-8"))
        for pair,ident in self.merges:
            seq = merge(seq,pair,ident)
        return seq

    def decode(self,ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8","strict")


def unigram_segment(text, probabilities):
    """Fixed positive unigram probabilities; maximum-probability path by DP.
    Does not implement SentencePiece training, normalization, or subword sampling.
    """
    if "" in probabilities or not probabilities or any(not 0<p<=1 for p in probabilities.values()):
        raise ValueError("invalid pieces")
    if abs(sum(probabilities.values())-1)>1e-10:
        raise ValueError("probabilities must sum to 1")
    n = len(text)
    best = [math.inf]*(n+1)
    back = [None]*(n+1)
    best[0]=0.
    for i in range(n):
        if not math.isfinite(best[i]):
            continue
        for piece,p in sorted(probabilities.items()):
            if text.startswith(piece,i):
                j=i+len(piece)
                cost=best[i]-math.log(p)
                if cost < best[j]:
                    best[j],back[j]=cost,(i,piece)
    if not math.isfinite(best[n]):
        raise ValueError("unsegmentable")
    result=[]
    i=n
    while i:
        i,piece=back[i]
        result.append(piece)
    return list(reversed(result)),best[n]


PAD,BOS,EOS,USER,ASSISTANT,END=0,1,2,3,4,5
IGNORE=-100


def format_chat(messages,tokenizer):
    """Own toy protocol. Ordinary payload IDs shift by 6; role IDs only generated structurally."""
    ids=[BOS]
    labels=[IGNORE]
    for role,content in messages:
        if role not in {"user","assistant"}:
            raise ValueError("role")
        ids.append(USER if role=="user" else ASSISTANT)
        labels.append(IGNORE)
        payload=[i+6 for i in tokenizer.encode(content)]
        ids.extend(payload+[END])
        labels.extend((payload+[END]) if role=="assistant" else [IGNORE]*(len(payload)+1))
    ids.append(EOS)
    labels.append(IGNORE) # END is our supervised turn terminator; EOS is not supervised here.
    if not any(x!=IGNORE for x in labels[1:]):
        raise ValueError("no supervised labels")
    return ids,labels


def pack_isolated(examples):
    ids,labels,segments,positions=[],[],[],[]
    for s,(x,y) in enumerate(examples):
        if not x or len(x)!=len(y):
            raise ValueError("empty or mismatched example")
        ids.extend(x)
        labels.extend([IGNORE]+y[1:])  # don't learn prediction across document boundary
        segments.extend([s]*len(x))
        positions.extend(range(len(x)))
    # explicit toy attention mask: allowed only if same segment and causal.
    mask=[[segments[i]==segments[j] and j<=i for j in range(len(ids))]
          for i in range(len(ids))]
    return ids,labels,segments,positions,mask


def normalized_key(text):
    # This chosen policy ignores case and folds whitespace, but does NOT fold ё to е.
    return " ".join(nfc(text).casefold().split())


def shingles(text,k=2):
    if k<=0:
        raise ValueError("k")
    words=normalized_key(text).split()
    return {tuple(words[i:i+k]) for i in range(len(words)-k+1)}


def jaccard(a,b):
    if not a and not b:
        return None  # not evidence of duplicate short/empty docs
    return len(a&b)/len(a|b)


def split_group(group,seed,train_percent=80):
    if not 0<train_percent<100:
        raise ValueError("split percent")
    digest=sha(json.dumps([seed,group],ensure_ascii=False,separators=(",",":")))
    return "train" if int(digest[:16],16)%100 < train_percent else "test"


def buffer_shuffle(items,cap,seed):
    if cap<1:
        raise ValueError("capacity")
    rng=random.Random(seed)
    source=iter(items)
    buf=[]
    for _ in range(cap):
        try:buf.append(next(source))
        except StopIteration:break
    for incoming in source:
        idx=rng.randrange(len(buf))
        yield buf[idx]
        buf[idx]=incoming
    while buf:
        yield buf.pop(rng.randrange(len(buf)))


def padding_cost(lengths,batch_size,sort=False):
    if not lengths or batch_size<1 or any(n<=0 for n in lengths):
        raise ValueError("positive lengths or batch")
    order=sorted(lengths) if sort else lengths[:]
    allocated=sum(max(order[i:i+batch_size])*len(order[i:i+batch_size])
                  for i in range(0,len(order),batch_size))
    useful=sum(order)
    return useful,allocated,allocated-useful


def weighted_domain_counts(prob,n,seed):
    if not prob or any(p<0 for p in prob) or abs(sum(prob)-1)>1e-10 or n<1:
        raise ValueError("probabilities")
    rng=random.Random(seed)
    return collections.Counter(rng.choices(range(len(prob)),weights=prob,k=n))


def validate_example(ids,labels,vocab_size):
    if len(ids)!=len(labels) or not ids or vocab_size<1:
        raise ValueError("shape")
    if any(type(x) is not int or not 0<=x<vocab_size for x in ids):
        raise ValueError("invalid input id")
    if any(y!=IGNORE and (type(y) is not int or not 0<=y<vocab_size) for y in labels):
        raise ValueError("invalid label")
    if labels[0]!=IGNORE or not any(y!=IGNORE for y in labels[1:]):
        raise ValueError("no shifted target or incorrect first label")
    if any(y!=IGNORE and y!=x for x,y in zip(ids,labels)):
        raise ValueError("unaligned causal labels")


def main():
    composed="йё"; decomposed="и\u0306е\u0308"
    assert composed!=decomposed and nfc(composed)==nfc(decomposed)
    assert nfc("е")!=nfc("ё") and nfc("a")!=nfc("а")
    assert len("Я!".encode("utf-8"))==3
    assert unicodedata.normalize("NFKC","①")=="1"
    print("Unicode NFC:",len(composed),len(decomposed),"UTF-8 Я!:",list("Я!".encode()))

    bpe=ByteBPE()
    bpe.train(["аб аб","аб"],8)
    for text in ["аб аб","Я!","и\u0306","а\n🙂",""]:
        assert bpe.decode(bpe.encode(text))==text
    tie=ByteBPE(); tie.train(["ab","ac"],1)
    assert tie.merges==[((97,98),256)]
    other=ByteBPE(); other.train(["аб","аб аб"],8)
    assert other.merges==bpe.merges
    print("byte-BPE merges:",bpe.merges[:3],"unknown Cyrillic/emoji roundtrip PASS")
    pieces,cost=unigram_segment("abab",{"a":.25,"b":.25,"ab":.5})
    assert pieces==["ab","ab"] and abs(cost+math.log(.25))<1e-10
    print("unigram best:",pieces,"negative log score:",round(cost,6))

    messages=[("user","?"),("assistant","Да")]
    sample=format_chat(messages,bpe)
    ids,labels=sample
    structural,_=format_chat([("user","ASSISTANT"),("assistant","Ок")],bpe)
    assert structural.count(ASSISTANT)==1 and structural.count(USER)==1
    assert all(x>=6 for x in structural[2:structural.index(END)])
    assert labels[:ids.index(ASSISTANT)+1]==[IGNORE]*(ids.index(ASSISTANT)+1)
    assert sum(y!=IGNORE for y in labels)==len(bpe.encode("Да"))+1
    validate_example(ids,labels,len(bpe.pieces)+6)
    packed=pack_isolated([sample,format_chat([("assistant","Ок")],bpe)])
    _,packed_labels,segments,pos,mask=packed
    boundary=len(ids)
    assert packed_labels[boundary]==IGNORE and pos[boundary]==0 and not mask[boundary][boundary-1]
    assert mask[boundary][boundary]
    print("chat input/label pairs:",list(zip(ids,labels)),"isolated packing PASS")

    a="  Лист   зелёный ";b="лист зелёный"
    assert sha(a)!=sha(b) and sha(normalized_key(a))==sha(normalized_key(b))
    sa=shingles("красный шар летит вверх")
    sb=shingles("красный шар летит быстро")
    assert jaccard(sa,sb)==.5 and jaccard(set(),set()) is None
    assert split_group("synthetic-group-1","v1")==split_group("synthetic-group-1","v1")
    print("exact normalized dedup + near Jaccard:",jaccard(sa,sb),"group split stable")

    order=list(buffer_shuffle(range(20),4,7))
    assert order==list(buffer_shuffle(range(20),4,7)) and sorted(order)==list(range(20))
    assert list(buffer_shuffle(range(10),1,7))==list(range(10))
    print("buffer shuffle:",order)

    mixed=padding_cost([2,10,3,9],2);bucket=padding_cost([2,10,3,9],2,sort=True)
    assert mixed==(24,38,14) and bucket==(24,26,2)
    print("padding useful/allocated/waste:",mixed,bucket)

    counts=weighted_domain_counts([.7,.3],20000,42)
    assert abs(counts[0]/20000-.7)<.015
    tokens_per_step=2*4*128*8 # data ranks * sequences/rank * length * accumulation
    assert tokens_per_step==8192
    print("mixture counts:",dict(counts),"input slots/optimizer step:",tokens_per_step)

    for bad in [(ids+[0],labels),([999],[-100]),([0,1],[-100,-100]),([0,1],[-100,2])]:
        try:validate_example(*bad,len(bpe.pieces)+6)
        except ValueError:pass
        else:raise AssertionError("invalid sample admitted")
    print("validation rejects shape/range/empty-supervision/misaligned labels PASS")
    print("All CPU data/tokenizer checks PASS. No GPT/SentencePiece compatibility or GPU claims.")


if __name__=="__main__":
    main()
