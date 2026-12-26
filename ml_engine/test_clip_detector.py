import unittest

import numpy as np
import torch

from clip_detector import ClipDetector, clip_input, published_state


def tiny():
    torch.manual_seed(0)
    return ClipDetector(16,2,2).eval()


class ClipDetectorTest(unittest.TestCase):
    def test_input_shape_and_range(self):
        x = clip_input(np.full((2,320,320,3),255,np.uint8))
        self.assertEqual(tuple(x.shape),(2,3,224,224))
        self.assertAlmostEqual(x[0,0,0,0].item(),(1-0.48145466)/0.26862954,places=4)

    def test_published_names_load_and_reproduce_output(self):
        a, b = tiny(), tiny()
        torch.nn.init.ones_(b.head.weight)
        names = {}
        for k,v in a.state_dict().items():
            root = k.split(".")[0]
            prefix = dict(head="",layers="feature_extractor.vision_model.encoder.",
                          class_embedding="feature_extractor.vision_model.embeddings.",
                          patch_embedding="feature_extractor.vision_model.embeddings.",
                          position_embedding="feature_extractor.vision_model.embeddings.").get(root,"feature_extractor.vision_model.")
            names[prefix+k.replace("head.","model.linear.")] = v
        names["feature_extractor.visual_projection.weight"] = torch.zeros(1)
        b.load_state_dict(published_state(names))
        x = torch.randn(2,3,224,224)
        self.assertTrue(torch.equal(a(x),b(x)))

    def test_unknown_names_are_rejected(self):
        with self.assertRaises(RuntimeError):
            tiny().load_state_dict(published_state({"other":torch.zeros(1)}))

    def test_only_norms_and_head_train(self):
        m = tiny()
        names = m.tune_norms()
        self.assertEqual(len(names),2*(2+2*2)+2)
        self.assertTrue(all("norm" in n or "head" in n or "layrnorm" in n for n in names))
        m(torch.randn(2,3,224,224)).sum().backward()
        self.assertIsNone(m.patch_embedding.weight.grad)
        self.assertIsNotNone(m.pre_layrnorm.weight.grad)


if __name__=="__main__":
    unittest.main()
