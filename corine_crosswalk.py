"""CORINE crosswalk for land-cover segmentation schemes.

Maps a source model's native classes onto the CORINE Land Cover (CLC)
nomenclature. Level 1 (5 classes) is the confident mapping; Level 2 is an
approximate best-fit single code and should be treated as indicative.

Supported source schemes:
  "oem"    - OpenEarthMap 8-class (exact name match). Kept for a future
             OEM-trained model; ids 0 bg .. 8 building.
  "ade20k" - ADE20K 150-class (keyword/substring rules). Used as a turnkey
             STAND-IN to prove the pipeline; ADE20K is ground-level training
             data, so accuracy on overhead imagery is poor -- swap for a
             domain model once available.

Pixels whose source class does not map to any CLC class (sky, person, indoor
objects, ...) are excluded from the coverage denominator.
"""

__version__ = "1"
__build__ = "2"

# CORINE Level 1 (confident).
CLC_L1 = {
    "1": "Artificial surfaces",
    "2": "Agricultural areas",
    "3": "Forest and semi-natural areas",
    "4": "Wetlands",
    "5": "Water bodies",
}

# OpenEarthMap: exact source-name -> (CLC L1, CLC L2 code, CLC L2 label).
OEM_MAP = {
    "bareland":    ("3", "333", "Sparsely vegetated areas"),
    "rangeland":   ("3", "321", "Natural grassland"),
    "developed":   ("1", "121", "Industrial/commercial units"),
    "road":        ("1", "122", "Road and rail networks"),
    "tree":        ("3", "311", "Forests"),
    "water":       ("5", "512", "Water bodies"),
    "agriculture": ("2", "211", "Arable land"),
    "building":    ("1", "112", "Discontinuous urban fabric"),
}

# ADE20K: ordered (keyword, CLC L1, CLC L2 code, CLC L2 label).
# First keyword found as a substring of the lowercased label wins.
ADE_RULES = [
    ("skyscraper",  "1", "121", "Industrial/commercial units"),
    ("build",       "1", "112", "Discontinuous urban fabric"),
    ("house",       "1", "112", "Discontinuous urban fabric"),
    ("hovel",       "1", "112", "Discontinuous urban fabric"),
    ("road",        "1", "122", "Road and rail networks"),
    ("sidewalk",    "1", "122", "Road and rail networks"),
    ("pavement",    "1", "122", "Road and rail networks"),
    ("runway",      "1", "122", "Road and rail networks"),
    ("bridge",      "1", "122", "Road and rail networks"),
    ("path",        "1", "122", "Road and rail networks"),
    ("tree",        "3", "311", "Forests"),
    ("palm",        "3", "311", "Forests"),
    ("plant",       "3", "321", "Natural grassland"),
    ("flower",      "3", "321", "Natural grassland"),
    ("grass",       "3", "321", "Natural grassland"),
    ("field",       "2", "211", "Arable land"),
    ("sand",        "3", "331", "Beaches, dunes, sands"),
    ("earth",       "3", "333", "Sparsely vegetated areas"),
    ("ground",      "3", "333", "Sparsely vegetated areas"),
    ("soil",        "3", "333", "Sparsely vegetated areas"),
    ("dirt",        "3", "333", "Sparsely vegetated areas"),
    ("rock",        "3", "332", "Bare rocks"),
    ("stone",       "3", "332", "Bare rocks"),
    ("mountain",    "3", "333", "Sparsely vegetated areas"),
    ("hill",        "3", "321", "Natural grassland"),
    ("land",        "3", "333", "Sparsely vegetated areas"),
    ("sea",         "5", "523", "Sea and ocean"),
    ("river",       "5", "511", "Water courses"),
    ("lake",        "5", "512", "Water bodies"),
    ("pool",        "5", "512", "Water bodies"),
    ("waterfall",   "5", "511", "Water courses"),
    ("water",       "5", "512", "Water bodies"),
]

# Satlas / ESA WorldCover land-cover classes (exact names). Index 0 "invalid"
# is unmapped. Covers all five CLC Level-1 classes (incl. Wetlands).
SATLAS_MAP = {
    "water":     ("5", "512", "Water bodies"),
    "developed": ("1", "112", "Discontinuous urban fabric"),
    "tree":      ("3", "311", "Forests"),
    "shrub":     ("3", "322", "Moors and heathland"),
    "grass":     ("3", "321", "Natural grassland"),
    "crop":      ("2", "211", "Arable land"),
    "bare":      ("3", "333", "Sparsely vegetated areas"),
    "snow":      ("3", "335", "Glaciers and perpetual snow"),
    "wetland":   ("4", "411", "Inland marshes"),
    "mangroves": ("4", "421", "Salt marshes"),
    "moss":      ("3", "322", "Moors and heathland"),
}

SCHEMES = {
    "oem": ("exact", OEM_MAP),
    "ade20k": ("rules", ADE_RULES),
    "satlas": ("exact", SATLAS_MAP),
}


def map_label(scheme, name):
    """Return (L1, L2code, L2label) for a source class name, or None if unmapped."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme: {scheme}")
    kind, m = SCHEMES[scheme]
    nl = str(name).lower()
    if kind == "exact":
        return m.get(nl)
    for kw, l1, l2, lab in m:
        if kw in nl:
            return l1, l2, lab
    return None


def rollup(counts_by_name, scheme, level="L1"):
    """Aggregate {source_class_name: pixel_count} into CORINE coverage rows.

    Unmapped classes are dropped (not counted in the denominator).
    Returns [{"code","label","pixels","pct"}] sorted by coverage desc.
    """
    agg = {}  # code -> [label, pixels]
    total = 0
    for name, px in counts_by_name.items():
        if px <= 0:
            continue
        r = map_label(scheme, name)
        if not r:
            continue
        l1, l2, l2label = r
        total += px
        if level == "L1":
            code, label = l1, CLC_L1[l1]
        else:
            code, label = l2, l2label
        row = agg.setdefault(code, [label, 0])
        row[1] += px
    if total <= 0:
        return []
    rows = [
        {"code": c, "label": lbl, "pixels": px, "pct": round(100.0 * px / total, 2)}
        for c, (lbl, px) in agg.items()
    ]
    rows.sort(key=lambda r: r["pixels"], reverse=True)
    return rows
