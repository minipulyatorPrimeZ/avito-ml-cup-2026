"""23.11: выгрузка чата участников (Telegram JSON) -> простой текст для чтения: дата | автор | ответ на | текст."""
import glob
import json
import os

SRC = r"D:\avitoTech\chat_export"
OUT = r"D:\avitoTech\tmp\chat_txt"
os.makedirs(OUT, exist_ok=True)


def text_of(m):
    t = m.get("text", "")
    if isinstance(t, list):
        t = "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return t.replace("\n", " / ")


for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    ms = d["messages"]
    byid = {m["id"]: m for m in ms}
    lines = []
    for m in ms:
        if m.get("type") != "message":
            continue
        date = m.get("date", "")
        if "Персональное" not in f and date < "2026-10-20":
            continue
        t = text_of(m)
        extra = ""
        if m.get("photo") or m.get("file") or m.get("media_type"):
            extra = " [вложение]"
        if not t and not extra:
            continue
        rep = ""
        if m.get("reply_to_message_id") in byid:
            r = byid[m["reply_to_message_id"]]
            rep = f" ↪ {r.get('from', '?')}: «{text_of(r)[:80]}»"
        lines.append(f"{date[5:16]} | {m.get('from', '?')}{rep} | {t}{extra}")
    name = os.path.basename(f).replace("Тема - ", "").replace(".json", "")
    p = os.path.join(OUT, name + ".txt")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print(name, len(lines), "сообщений,", sum(len(x) for x in lines), "символов")
