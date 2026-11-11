def slugify(s):
    out = ""
    for ch in s.lower():
        out += ch if ch.isalnum() else "-"
    return out
