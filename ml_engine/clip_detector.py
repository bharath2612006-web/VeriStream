"""CLIP ViT-L/14 face detector in the layout of the published GenD (CLIP) weights.

Yermakov et al., "Deepfake Detection that Generalizes Across Benchmarks", https://arxiv.org/abs/2508.06248
The network is rebuilt here from the published description, so no downloaded code is executed.
"""
import torch
from torch import nn
from torch.nn import functional as F

MEAN = (0.48145466,0.4578275,0.40821073)
STD = (0.26862954,0.26130258,0.27577711)
# VeriStream crops are 1.4 times the face box. The published model was trained at 1.3.
CENTRE = 1.3/1.4


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.self_attn = nn.ModuleDict({k:nn.Linear(width,width) for k in ("q_proj","k_proj","v_proj","out_proj")})
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(width,4*width),fc2=nn.Linear(4*width,width)))

    def forward(self, x):
        n, t, c = x.shape
        y, a = self.layer_norm1(x), self.self_attn
        q, k, v = (a[p](y).view(n,t,self.heads,-1).transpose(1,2) for p in ("q_proj","k_proj","v_proj"))
        x = x+a["out_proj"](F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,c))
        y = self.mlp["fc1"](self.layer_norm2(x))
        return x+self.mlp["fc2"](y*torch.sigmoid(1.702*y))


class ClipDetector(nn.Module):
    def __init__(self, width=1024, heads=16, depth=24):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.patch_embedding = nn.Conv2d(3,width,14,14,bias=False)
        self.position_embedding = nn.Embedding(257,width)
        self.pre_layrnorm = nn.LayerNorm(width)
        self.layers = nn.ModuleList(Block(width,heads) for _ in range(depth))
        self.post_layernorm = nn.LayerNorm(width)
        self.head = nn.Linear(width,2)

    def features(self, x):
        x = self.patch_embedding(x).flatten(2).transpose(1,2)
        x = torch.cat([self.class_embedding.expand(len(x),1,-1).to(x.dtype),x],1)+self.position_embedding.weight
        x = self.pre_layrnorm(x)
        for layer in self.layers:
            x = layer(x)
        return F.normalize(self.post_layernorm(x[:,0]).float(),dim=1)

    def forward(self, x):
        return self.head(self.features(x))

    def tune_norms(self):
        """Train only layer normalization and the classifier. Returns the names of the trained tensors."""
        self.requires_grad_(False)
        for m in self.modules():
            if isinstance(m,nn.LayerNorm):
                m.requires_grad_(True)
        self.head.requires_grad_(True)
        return [n for n,p in self.named_parameters() if p.requires_grad]


def clip_input(frames, device="cpu"):
    """uint8 N,H,W,3 square face crops to normalized N,3,224,224."""
    x = torch.as_tensor(frames).to(device).permute(0,3,1,2).float()/255
    n = x.shape[-1]
    k = round(n*CENTRE)
    a = (n-k)//2
    x = F.interpolate(x[...,a:a+k,a:a+k],(224,224),mode="bicubic",antialias=True,align_corners=False).clamp(0,1)
    return (x-x.new_tensor(MEAN).view(3,1,1))/x.new_tensor(STD).view(3,1,1)


def published_state(state):
    """Map published GenD (CLIP) tensor names to this module. Unknown or missing names raise in load_state_dict."""
    result = {}
    for k,v in state.items():
        if k.startswith("feature_extractor.visual_projection.") or k.endswith("position_ids"):
            continue
        for old,new in (("feature_extractor.vision_model.",""),("embeddings.",""),("encoder.",""),("model.linear.","head.")):
            if k.startswith(old):
                k = new+k[len(old):]
        result[k] = v
    return result
