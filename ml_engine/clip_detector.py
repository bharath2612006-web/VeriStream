"""CLIP ViT-L/14 face detector in the layout of the published GenD (CLIP) weights.

Yermakov et al., "Deepfake Detection that Generalizes Across Benchmarks", https://arxiv.org/abs/2508.06248
The network is rebuilt here from the published description, so no downloaded code is executed.
"""
import torch
from torch.nn import functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel

MEAN = (0.48145466,0.4578275,0.40821073)
STD = (0.26862954,0.26130258,0.27577711)
# VeriStream crops are 1.4 times the face box. The published model was trained at 1.3.
CENTRE = 1.3/1.4


class ClipDetector(torch.nn.Module):
    def __init__(self, **small):
        super().__init__()
        size = dict(hidden_size=1024,intermediate_size=4096,num_attention_heads=16,num_hidden_layers=24,
                    patch_size=14,image_size=224,hidden_act="quick_gelu")
        self.encoder = CLIPVisionModel(CLIPVisionConfig(**{**size,**small}))
        self.head = torch.nn.Linear(self.encoder.config.hidden_size,2)

    def forward(self, x):
        return self.head(F.normalize(self.encoder(x).pooler_output,dim=1))


def clip_input(frames):
    """uint8 N,H,W,3 square face crops to normalized N,3,224,224."""
    x = torch.as_tensor(frames).permute(0,3,1,2).float()/255
    n = x.shape[-1]
    k = round(n*CENTRE)
    a = (n-k)//2
    x = F.interpolate(x[...,a:a+k,a:a+k],(224,224),mode="bicubic",antialias=True,align_corners=False).clamp(0,1)
    return (x-x.new_tensor(MEAN).view(3,1,1))/x.new_tensor(STD).view(3,1,1)


def published_state(state):
    """Map published GenD (CLIP) tensor names to this module. Unknown or missing names raise in load_state_dict."""
    result = {}
    for k,v in state.items():
        if k.startswith("feature_extractor.vision_model."):
            if not k.endswith("position_ids"):
                result["encoder."+k.removeprefix("feature_extractor.")] = v
        elif k.startswith("model.linear."):
            result["head."+k.removeprefix("model.linear.")] = v
        elif not k.startswith("feature_extractor.visual_projection."):
            result[k] = v
    return result
