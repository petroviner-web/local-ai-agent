"""Serbian Cyrillic -> Latin. Serbian Wikipedia and Whisper often write Cyrillic; the user,
the knowledge base and the eval use Latin, and mixing both would split the same word in two."""

_CYR = "АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШабвгдђежзијклљмнњопрстћуфхцчџш"
_LAT = ["A", "B", "V", "G", "D", "Đ", "E", "Ž", "Z", "I", "J", "K", "L", "Lj", "M", "N", "Nj", "O", "P", "R", "S",
        "T", "Ć", "U", "F", "H", "C", "Č", "Dž", "Š",
        "a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p", "r", "s",
        "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]
_MAP = dict(zip(_CYR, _LAT, strict=True))   # 60 letters each: a missing one would shift all others


def to_latin(text: str) -> str:
    return "".join(_MAP.get(ch, ch) for ch in text)
