import unittest

import numpy as np
import torch

from clip_detector import ClipDetector, clip_input, published_state


def tiny():
    torch.manual_seed(0)
    return ClipDetector(hidden_size=16,intermediate_size=32,num_attention_heads=2,num_hidden_layers=2).eval()


class ClipDetectorTest(unittest.TestCase):
    def test_input_shape_and_range(self):
        x = clip_input(np.full((2,320,320,3),255,np.uint8))
        self.assertEqual(tuple(x.shape),(2,3,224,224))
        self.assertAlmostEqual(x[0,0,0,0].item(),(1-0.48145466)/0.26862954,places=4)

    def test_published_names_load_and_reproduce_output(self):
        a, b = tiny(), tiny()
        torch.nn.init.ones_(b.head.weight)
        names = {("feature_extractor."+k.removeprefix("encoder.") if k.startswith("encoder.")
                  else "model.linear."+k.removeprefix("head.")):v for k,v in a.state_dict().items()}
        names["feature_extractor.visual_projection.weight"] = torch.zeros(1)
        b.load_state_dict(published_state(names))
        x = torch.randn(2,3,224,224)
        self.assertTrue(torch.equal(a(x),b(x)))

    def test_unknown_names_are_rejected(self):
        with self.assertRaises(RuntimeError):
            tiny().load_state_dict(published_state({"other":torch.zeros(1)}))


if __name__=="__main__":
    unittest.main()
