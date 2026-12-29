"""Phase 4.2: clip lists from many more speech generators, with tools kept apart between training and testing.

MLAAD-tiny supplies 69 speech tools with real audiobook recordings. ASVspoof 5 supplies many real speakers.
Related tools share a family, and one family never appears on two sides. Splits were fixed before any scoring.
"""
import hashlib
import tarfile
from pathlib import Path

PARTS = ("train","tune","test")
SETS = tuple(f"{s}-{p}" for s in ("mlaad","asv5") for p in PARTS)+("mlaad-de",)
# A tool belongs to the first family whose word its folder name contains, or else forms its own.
FAMILIES = {"chatterbox":("chatterbox","kartoffelbox","resemble"),"fish":("fishtts","openaudio"),"xtts":("xtts","vixtts"),
            "orpheus":("orpheus","veena","maya1"),"f5":("f5-tts","e2-tts"),"kitten":("kitten",),"llasa":("llasa",),
            "vibevoice":("vibevoice",),"dia":("nari dia",),"parler":("parler",),"bark":("suno_bark",),"voxcpm":("voxcpm",),
            "mms":("mms-tts",),"minimax":("minimax",),"indextts":("index-tts",),"melotts":("melotts","openvoice")}
# M-AILABS English readers by book. The fourth reader is only heard in testing.
READERS = {"elliot_miller":("hunters_space","pink_fairy_book","piratesofersatz","poisoned_pen","silent_bullet"),
           "judy_bieber":("dorothy_and_wizard_oz","emerald_city_of_oz","ozma_of_oz","rinkitink","skyisland","sky_island","the_master_key","the_sea_fairies"),
           "mary_ann":("midnight_passenger","northandsouth"),"elizabeth_klett":("jane_eyre","wives_and_daughters")}
# A test fake of 0.085 seconds, below the 0.1 second minimum of the detector. Left out before any test score existed.
TOO_SHORT = {"flac_D/D_0000669250.flac"}
READER_PART = dict(elliot_miller="train",judy_bieber="train",mary_ann="tune",elizabeth_klett="test")


def digest(text):
    return hashlib.sha256(text.encode()).digest()[0]


def family(tool):
    name = tool.lower()
    return next((f for f,words in FAMILIES.items() if any(w in name for w in words)),name)


def tool_part(tool):
    """Half of the families train, a quarter tune and a quarter test."""
    return ("test","tune","train","train")[digest("phase42:"+family(tool))%4]


def reader(clip):
    found = [r for r,books in READERS.items() if clip.startswith(books)]
    if len(found)!=1:
        raise ValueError("Unknown recording: "+clip)
    return found[0]


class Folder:
    """Reads clips by relative path, like an archive."""
    def __init__(self, root):
        self.root = Path(root)

    def read(self, path):
        return (self.root/path).read_bytes()


class Tar:
    def __init__(self, path):
        self.file = tarfile.open(path)
        self.members = {m.name:m for m in self.file if m.isfile()}

    def read(self, path):
        return self.file.extractfile(self.members[path]).read()


def mlaad(root, part):
    items = []
    for path in sorted(root.glob("*/*/**/*.wav")):
        relative = path.relative_to(root).as_posix()
        kind, language, *middle, clip = relative.split("/")
        fake = kind=="fake"
        if (language=="de")!=(part=="de"):
            continue
        # Every German clip is kept apart as an unheard language.
        if part!="de" and (tool_part(middle[0]) if fake else READER_PART[reader(clip)])!=part:
            continue
        name = clip.rsplit("_",2)[0] if part=="de" else "" if fake else reader(clip)
        items.append(dict(path=relative,label=int(fake),speaker=f"mlaad:{middle[0] if fake else name}",system=middle[0] if fake else ""))
    return items


def asv5(lines, names, part):
    """Training attacks A01 to A08. Development attacks and speakers are divided between tuning and testing."""
    pools = {}
    for line in lines:
        speaker, clip, *_, system, key, _ = line.split()
        path = f"flac_{clip[0]}/{clip}.flac"
        if path not in names:
            continue
        side = "train" if clip[0]=="T" else ("tune","test")[digest("phase42:"+speaker)%2]
        if key=="spoof" and side!="train" and side!=("tune" if system in ("A09","A10","A11","A12") else "test"):
            continue
        if side==part:
            pools.setdefault(system if key=="spoof" else "",[]).append(dict(path=path,label=int(key=="spoof"),speaker=speaker,system=system if key=="spoof" else ""))
    most = dict(train=(4000,400),tune=(2000,500),test=(2000,500))[part]
    # A fixed hash order picks the same clips every time.
    pick = lambda s,p:sorted(p,key=lambda r:hashlib.sha256(r["path"].encode()).digest())[:most[bool(s)]]
    return sorted((r for s,p in pools.items() for r in pick(s,p) if r["path"] not in TOO_SHORT),key=lambda r:r["path"])


def clips(audio, name):
    """Archive and clip list of one set."""
    source, part = name.split("-")
    if source=="mlaad":
        return Folder(audio/"mlaad-tiny"), mlaad(audio/"mlaad-tiny",part)
    root = audio/"asvspoof5"
    side = ("T","train") if part=="train" else ("D","dev.track_1")
    archive = Tar(root/f"flac_{side[0]}_aa.tar")
    with tarfile.open(root/"ASVspoof5_protocols.tar") as t:
        member = next(m for m in t if m.name.endswith(f"ASVspoof5.{side[1]}.tsv"))
        lines = t.extractfile(member).read().decode().splitlines()
    return archive, asv5(lines,archive.members,part)
