"""Ranks candidate channels for 'a single author': speaks in the first person singular and has a name that
doesn't sound like an institution."""
import glob, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIRST_PERSON = {"en": r"\b(i|i'm|i've|my|me|myself)\b",
                "fr": r"\b(je|j'|moi|mon|ma|mes)\b|\bj'",
                "es": r"\b(yo|mi|mis|me|conmigo|estoy|soy)\b"}
INSTITUTION = re.compile(r"\b(tv|news|noticias|canal|radio|universit|univ|institut|school|college|conf|media|"
                         r"press|prensa|gr[aá]fica|diario|journal|france \d|bnf|biblioth|soci[eé]t[eé]|engineering|"
                         r"extension|official|oficial|notimex|telenord|informe|info)\b|tv\b", re.I)


def load():
    df = pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/texts*/*.parquet"))).drop_duplicates("video_id")
    return df[(df.word_count >= 150) & (df.word_count <= 3000)]


def main():
    df = load()
    rows = []
    for (c, l), g in df.groupby(["channel_id", "original_language"]):
        if len(g) < 20 or l not in FIRST_PERSON:
            continue
        txt = " ".join(g.text.str.lower())
        n = len(txt.split())
        first_person = len(re.findall(FIRST_PERSON[l], txt)) / max(n, 1)
        music = txt.count("[music") + txt.count("[musique") + txt.count("[música")
        rows.append(dict(channel=c, language=l, name=g.channel.iloc[0], videos=len(g),
                         first_person=round(first_person * 100, 2), institution=bool(INSTITUTION.search(g.channel.iloc[0])),
                         music_per_video=round(music / len(g), 1), titles=" || ".join(t[:50] for t in g.title.head(3))))
    r = pd.DataFrame(rows).sort_values(["language", "first_person"], ascending=[True, False])
    r.to_csv(ROOT / "data/prefilter.csv", index=False)
    return r


if __name__ == "__main__":
    r = main()
    for l, g in r[~r.institution].groupby("language"):
        print("=====", l, len(g))
        for _, x in g.head(22).iterrows():
            print(f"{x.first_person:5} {x.videos:3} {x.music_per_video:4} {x['name'][:28]:28} | {x.titles[:120]}")
