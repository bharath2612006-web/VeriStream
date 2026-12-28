import math
import unittest

from phase320 import CUTOFF, decisions, fuse, report


def row(label, a, b, actor="1"):
    return dict(label=label,margin39=a,margin_clip=b,actor=actor)


class Phase320Test(unittest.TestCase):
    def test_frozen_rule(self):
        self.assertAlmostEqual(fuse(8,2.8),2)
        self.assertEqual(CUTOFF,.45)
        # Phase 3.9 alone flags this clip. The confident second model overrules it.
        self.assertEqual(decisions(row(0,4,-2.8)),(True,False))
        self.assertTrue(decisions(row(0,math.log(.48/.52),0))[0])

    def test_report_counts_and_paired_change(self):
        rows = [r for k in "1234" for r in (row(0,4,-2.8,k),row(0,-8,-2.8,k),row(1,8,2.8,k),row(1,-1,-2.8,k))]
        r = report(rows,50)
        self.assertEqual(r["phase39"]["counts"],dict(caught=[4,8],flagged_real=[4,8]))
        self.assertEqual(r["average"]["counts"],dict(caught=[4,8],flagged_real=[0,8]))
        self.assertEqual(r["change_95"]["flagged_real"],[-.5,-.5])
        self.assertEqual(r["change_95"]["caught"],[0,0])


if __name__=="__main__":
    unittest.main()
