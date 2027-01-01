"""Educational CPU-only multimodal arithmetic, not a model processor/inference engine.
All data is synthetic; Python standard library only.
"""
import cmath
from dataclasses import dataclass
from math import ceil, exp, hypot, isfinite, log, pi, sqrt
from hashlib import sha256
import json
import unittest


def total_positions(text, visual, special, output_reserve, limit):
    if any(v < 0 for v in (text, visual, special, output_reserve)) or limit <= 0:
        raise ValueError("invalid token budget")
    count = text + visual + special + output_reserve
    return count, count <= limit


def normalize_rgb(pixel, mean, std, *, order="RGB"):
    if order not in ("RGB", "BGR") or not len(pixel)==len(mean)==len(std)==3:
        raise ValueError("expected three channels and RGB/BGR order")
    if any(not 0<=v<=255 for v in pixel) or any(v<=0 or not isfinite(v) for v in std):
        raise ValueError("invalid pixel or std")
    rgb = pixel if order=="RGB" else tuple(reversed(pixel))
    return tuple((v/255.0-m)/s for v,m,s in zip(rgb,mean,std))


def hwc_to_chw(image):
    if not image or not image[0]:
        raise ValueError("empty image")
    h,w=len(image),len(image[0])
    if any(len(row)!=w or any(len(pixel)!=3 for pixel in row) for row in image):
        raise ValueError("ragged or non-RGB image")
    return [[[image[y][x][c] for x in range(w)] for y in range(h)] for c in range(3)]


@dataclass(frozen=True)
class Letterbox:
    sx: float
    sy: float
    left: int
    top: int

    def map(self, point):
        x,y=point
        return x*self.sx+self.left,y*self.sy+self.top

    def inverse(self, point):
        x,y=point
        return (x-self.left)/self.sx,(y-self.top)/self.sy


def letterbox(width,height,target_w,target_h):
    if min(width,height,target_w,target_h)<=0:
        raise ValueError("positive dimensions required")
    s=min(target_w/width,target_h/height)
    new_w=max(1,min(target_w,round(width*s)))
    new_h=max(1,min(target_h,round(height*s)))
    return Letterbox(new_w/width,new_h/height,(target_w-new_w)//2,(target_h-new_h)//2)


def bilinear(a,b,c,d,tx,ty):
    if not (0<=tx<=1 and 0<=ty<=1):
        raise ValueError("interpolation weights outside range")
    return (1-ty)*((1-tx)*a+tx*b)+ty*((1-tx)*c+tx*d)


def patch_grid(width,height,size,merge=1):
    if min(width,height,size,merge)<=0:
        raise ValueError("positive dimensions required")
    cols=(width+size-1)//size
    rows=(height+size-1)//size
    # Teaching assumption: pad image and padded patch grid to merge size.
    return cols*rows, ((cols+merge-1)//merge)*((rows+merge-1)//merge)


def project(x,weights):
    if len(x)!=len(weights) or not weights or not weights[0]:
        raise ValueError("incompatible dimensions")
    cols=len(weights[0])
    if any(len(row)!=cols for row in weights):
        raise ValueError("ragged matrix")
    return [sum(x[i]*weights[i][j] for i in range(len(x))) for j in range(cols)]


def dot(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError("nonempty vectors of equal dimensions required")
    return sum(x*y for x,y in zip(a,b))


def cross_attention(q,keys,values):
    if not keys or len(keys)!=len(values) or not values[0]:
        raise ValueError("incompatible keys and values")
    if any(len(v)!=len(values[0]) for v in values):
        raise ValueError("ragged values")
    scores=[dot(q,k)/sqrt(len(q)) for k in keys]
    exps=[exp(s-max(scores)) for s in scores]
    z=sum(exps)
    weights=[x/z for x in exps]
    return weights,[sum(w*v[j] for w,v in zip(weights,values)) for j in range(len(values[0]))]


def cosine(a,b):
    product=dot(a,b)
    norm=sqrt(dot(a,a)*dot(b,b))
    if norm==0:
        raise ValueError("undefined for zero vector")
    return product/norm


def typed_media_order(messages):
    """Teaching validator, not a tokenizer/chat template."""
    order=[]
    for msg in messages:
        if msg.get("role") not in {"user","assistant","system"}:
            raise ValueError("unknown role")
        for item in msg["content"]:
            kind=item["type"]
            if kind=="text":
                if not isinstance(item.get("text"),str):
                    raise ValueError("text required")
            elif kind in {"image","audio","video"}:
                if not isinstance(item.get("id"),str):
                    raise ValueError("media id required")
                order.append((kind,item["id"]))
            else:
                raise ValueError("unsupported modality")
    return order


def tile_starts(length,size,step):
    if not 0<step<=size or length<=0:
        raise ValueError("invalid tiling")
    last=max(0,length-size)
    positions=list(range(0,last+1,step))
    if positions[-1]!=last:
        positions.append(last)
    return positions


def tiles(width,height,size,step):
    return [(x,y,min(x+size,width),min(y+size,height))
            for y in tile_starts(height,size,step)
            for x in tile_starts(width,size,step)]


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]


def cer(reference,prediction):
    if not reference:
        raise ValueError("empty reference excluded by this lab's policy")
    return edit_distance(reference,prediction)/len(reference)


def iou(a,b):
    def area(x):
        if x[2]<x[0] or x[3]<x[1]:
            raise ValueError("inverted box")
        return (x[2]-x[0])*(x[3]-x[1])
    aa,bb=area(a),area(b)
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=aa+bb-inter
    return inter/union if union else 0.0


def pcm_bytes(seconds,sample_rate,channels,bytes_per_sample):
    if min(seconds,sample_rate,channels,bytes_per_sample)<0:
        raise ValueError("negative audio dimensions")
    if not sample_rate or not channels or not bytes_per_sample:
        raise ValueError("invalid rate/channels/dtype")
    return round(seconds*sample_rate)*channels*bytes_per_sample


def dft_power(samples):
    """Direct O(N²) DFT with rectangular window (not Whisper STFT)."""
    if not samples:
        raise ValueError("empty audio window")
    n=len(samples)
    return [abs(sum(sample*cmath.exp(-2j*pi*k*i/n) for i,sample in enumerate(samples)))**2
            for k in range(n//2+1)]


def log_band(power,weights,eps=1e-10):
    if eps<=0 or len(power)!=len(weights) or not power or any(x<0 for x in power+weights):
        raise ValueError("invalid band")
    return log(max(eps,dot(power,weights)))


def uniform_timestamps(duration,fps):
    """Ideal scheduled timestamps on [0,duration), not video decoding."""
    if duration<0 or fps<=0:
        raise ValueError("invalid video timing")
    return [i/fps for i in range(ceil(duration*fps)) if i/fps<duration]


def nearest_frame(pts,target):
    # Deterministic tie break earlier timestamp. Real decoder uses actual PTS.
    if not pts or any(b<a for a,b in zip(pts,pts[1:])):
        raise ValueError("nonempty ordered timestamps required")
    return min(range(len(pts)),key=lambda i:(abs(pts[i]-target),pts[i]))


def padding_cost(lengths):
    if not lengths or min(lengths)<0:
        raise ValueError("invalid lengths")
    slots=len(lengths)*max(lengths)
    return slots,slots-sum(lengths)


def tensor_bytes(shape,dtype_bytes):
    if dtype_bytes<=0 or any(d<0 for d in shape):
        raise ValueError("invalid tensor layout")
    result=dtype_bytes
    for d in shape:
        result*=d
    return result


def self_attention_kv_bytes(positions,layers,heads,head_dim,dtype_bytes):
    return tensor_bytes([2,positions,layers,heads,head_dim],dtype_bytes)


def media_cache_key(tenant,acl,content,processor,model,settings):
    """Verified tenant is supplied by caller. Hashing does not anonymize."""
    payload={"tenant":tenant,"acl":acl,"media_sha256":sha256(content).hexdigest(),
             "processor":processor,"model":model,"settings":settings}
    encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def validate_decoded_sizes(images, max_images=2, individual=1_000_000, total=1_500_000):
    """Metadata-arithmetic demonstration. Real decoder must enforce actual bounds."""
    if len(images)>max_images:
        return False
    if any(type(w) is not int or type(h) is not int or min(w,h)<=0 or w*h>individual
           for w,h in images):
        return False
    return sum(w*h for w,h in images)<=total


class Tests(unittest.TestCase):
    def test_context(self):
        self.assertEqual(total_positions(100,196,4,128,512),(428,True))
        self.assertEqual(total_positions(100,784,4,128,512),(1016,False))

    def test_color_and_layout(self):
        pixel = normalize_rgb((0,0,255),(.5,.5,.5),(.25,.25,.25),order="BGR")
        self.assertEqual(pixel,(2,-2,-2))
        self.assertAlmostEqual(normalize_rgb((191,0,0),(.5,0,0),(.25,1,1))[0],.996078,places=5)
        image=[[(1,2,3),(4,5,6)]]
        self.assertEqual(hwc_to_chw(image),[[[1,4]],[[2,5]],[[3,6]]])

    def test_resize_geometry(self):
        box=letterbox(800,400,400,400)
        self.assertEqual(box.map((200,80)),(100,140))
        self.assertEqual(box.inverse((100,140)),(200,80))
        other=letterbox(7,3,5,5)
        for actual,expected in zip(other.inverse(other.map((4,2))),(4,2)):
            self.assertAlmostEqual(actual,expected)
        self.assertEqual(bilinear(0,255,0,255,.5,.5),127.5)

    def test_patches(self):
        self.assertEqual(patch_grid(224,224,16),(196,196))
        self.assertEqual(patch_grid(448,448,16,2),(784,196))
        self.assertEqual(patch_grid(17,17,16,2),(4,1))

    def test_projection_attention(self):
        self.assertEqual(project([2,3],[[1,0,1],[0,2,1]]),[2,6,5])
        weights,output=cross_attention([1,0],[[1,0],[0,1]],[[10,0],[0,20]])
        self.assertAlmostEqual(sum(weights),1)
        self.assertAlmostEqual(output[0],6.6976,places=3)
        self.assertAlmostEqual(output[1],6.6048,places=3)
        with self.assertRaises(ValueError):
            project([1,2],[[1]])

    def test_clip(self):
        self.assertAlmostEqual(cosine([3,4],[0,2]),.8)
        self.assertAlmostEqual(cosine([3,4],[4,0]),.6)
        with self.assertRaises(ValueError):
            cosine([0,0],[1,1])

    def test_media_order(self):
        message=[{"role":"user","content":[{"type":"image","id":"a"},{"type":"text","text":"compare"},
                    {"type":"image","id":"b"},{"type":"audio","id":"c"}]}]
        self.assertEqual(typed_media_order(message),[("image","a"),("image","b"),("audio","c")])
        with self.assertRaises(ValueError):
            typed_media_order([{"role":"user","content":[{"type":"unknown"}]}])

    def test_tiling(self):
        rects=tiles(800,400,300,250)
        self.assertEqual(len(rects),6)
        self.assertIn((500,100,800,400),rects)
        for x in range(800):
            for y in (0,99,100,299,399):
                self.assertTrue(any(x0<=x<x1 and y0<=y<y1 for x0,y0,x1,y1 in rects))
        self.assertEqual(tiles(100,50,300,250),[(0,0,100,50)])

    def test_ocr_grounding(self):
        self.assertEqual(cer("1234","1235"),.25)
        self.assertGreater(cer("1","1234"),1)
        self.assertAlmostEqual(iou((0,0,4,4),(2,0,6,4)),1/3)
        self.assertEqual(iou((0,0,4,4),(5,5,6,6)),0)
        with self.assertRaises(ValueError):
            cer("","1")

    def test_audio(self):
        self.assertEqual(pcm_bytes(3,16000,1,2),96000)
        spectrum=dft_power([0,1,0,-1])
        self.assertAlmostEqual(spectrum[1],4)
        self.assertAlmostEqual(spectrum[0],0)
        self.assertAlmostEqual(log_band([4,8],[.25,.75]),log(7))
        self.assertTrue(isfinite(log_band([0,0],[.5,.5])))

    def test_video(self):
        ts=uniform_timestamps(10,2)
        self.assertEqual((len(ts),ts[-1]),(20,9.5))
        self.assertFalse(any(.25<=t<=.35 for t in ts))
        self.assertTrue(any(.25<=t<=.35 for t in uniform_timestamps(10,10)))
        self.assertEqual(nearest_frame([0,.12,.48,.51],.50),3)

    def test_batch(self):
        self.assertEqual(padding_cost([64,128,512]),(1536,832))

    def test_memory_and_isolation(self):
        self.assertEqual(tensor_bytes([3,448,448],4),2408448)
        self.assertEqual(tensor_bytes([196,4096],2),1605632)
        self.assertEqual(self_attention_kv_bytes(196,24,8,64,2),9633792)
        key=media_cache_key("tenantA","acl1",b"synthetic","p1","m1",{"fps":2})
        self.assertEqual(key,media_cache_key("tenantA","acl1",b"synthetic","p1","m1",{"fps":2}))
        self.assertNotEqual(key,media_cache_key("tenantB","acl1",b"synthetic","p1","m1",{"fps":2}))
        self.assertNotEqual(key,media_cache_key("tenantA","acl1",b"synthetic","p1","m1",{"fps":4}))

    def test_limits(self):
        self.assertTrue(validate_decoded_sizes([(1000,1000),(500,1000)]))
        self.assertFalse(validate_decoded_sizes([(1000,1000),(1000,1000)]))
        self.assertFalse(validate_decoded_sizes([(1001,1000)]))
        self.assertFalse(validate_decoded_sizes([(1,1)]*3))
        self.assertFalse(validate_decoded_sizes([(0,2)]))


if __name__=="__main__":
    unittest.main(verbosity=2)
