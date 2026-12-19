"""Minimal AGS4 reader: returns {group: (header, list_of_row_dicts)}."""
import csv


def read_ags(path, encoding="latin-1"):
    groups = {}
    cur = None
    with open(path, encoding=encoding) as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if not line.startswith('"'):
                continue
            row = next(csv.reader([line]))
            tag = row[0]
            if tag == "GROUP":
                cur = row[1]
                groups.setdefault(cur, {"hdr": None, "rows": []})
            elif cur is None:
                continue
            elif tag == "HEADING":
                groups[cur]["hdr"] = row[1:]
            elif tag == "DATA":
                hdr = groups[cur]["hdr"] or []
                groups[cur]["rows"].append(dict(zip(hdr, row[1:])))
    return groups
