import unittest

import audio_sources as s


class AudioSourcesTest(unittest.TestCase):
    def test_related_tools_stay_together(self):
        for a,b in (("Chatterbox","Kartoffelbox"),("suno_bark","suno_bark-small"),("Nari Dia-1.6B","Nari Dia2"),("FishTTS","Openaudio-S1-Mini"),
                    ("Veena","orpheus-tts-0.1-finetune"),("MeloTTS","OpenVoiceV2"),("facebook_mms-tts-deu","facebook_mms-tts-eng")):
            self.assertEqual(s.family(a),s.family(b))
            self.assertEqual(s.tool_part(a),s.tool_part(b))
        self.assertNotEqual(s.family("RVC"),s.family("Mars5"))

    def test_readers(self):
        self.assertEqual(s.reader("piratesofersatz_01_leinster_64kb_f000004.wav"),"elliot_miller")
        self.assertEqual(s.reader("wives_and_daughters_60_f000357.wav"),"elizabeth_klett")
        with self.assertRaises(ValueError):
            s.reader("unknown_book_01_f000001.wav")

    def test_asv5_sides_share_no_speaker_or_attack(self):
        lines = [f"D_{i%40:04d} D_{i:010d} F - - - AC1 {'A%02d'%(9+i%8) if i%3 else 'bonafide'} {'spoof' if i%3 else 'bonafide'} -" for i in range(4000)]
        names = {f"flac_D/D_{i:010d}.flac" for i in range(3900)}
        tune, test = (s.asv5(lines,names,p) for p in ("tune","test"))
        for key in ("speaker","path"):
            self.assertFalse({r[key] for r in tune}&{r[key] for r in test})
        self.assertFalse({r["system"] for r in tune if r["label"]}&{r["system"] for r in test if r["label"]})
        self.assertTrue(tune and test and all(r["path"] in names for r in tune+test))
        self.assertEqual({r["label"] for r in tune},{0,1})
        self.assertEqual(tune,s.asv5(lines[::-1],names,"tune"))

    def test_too_short_clip_is_left_out(self):
        clip = next(iter(s.TOO_SHORT))
        line = lambda c:f"D_2245 {c} F - - - AC1 A13 spoof -"
        lines = [line("D_0000669250"),line("D_0000000001")]
        self.assertEqual([r["path"] for r in s.asv5(lines,{clip,"flac_D/D_0000000001.flac"},"test")],["flac_D/D_0000000001.flac"])


if __name__=="__main__":
    unittest.main()
