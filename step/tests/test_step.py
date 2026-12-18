"""Off-host tests for the Land Cover Segmentation pipeline step.

Run (from the step/ dir, with an interpreter that has numpy + Pillow):
    python tests/test_step.py

Covers: info() emits valid JSON via HQ's `info` subcommand (not swallowed by
--check), the service-response -> Voyager-field mapping, slugging, and the
decimated-read -> RGBA-PNG path with a nodata mask. No HQ or live service needed.
"""
import io
import os
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STEP_DIR = os.path.dirname(HERE)
STEP_FILE = os.path.join(STEP_DIR, "landcover_step_v1_b1.py")
sys.path.insert(0, STEP_DIR)

import landcover_step_v1_b1 as step  # noqa: E402

_passed = 0
_failed = 0


def check(name, cond):
    global _passed, _failed
    if cond:
        _passed += 1
        print("  PASS  %s" % name)
    else:
        _failed += 1
        print("  FAIL  %s" % name)


def test_slug():
    check("slug forest", step._slug("Forest and semi-natural areas") == "forest_and_semi_natural_areas")
    check("slug water", step._slug("Water bodies") == "water_bodies")
    check("slug empty", step._slug("") == "unknown")


def test_to_voyager_fields():
    # Mirrors the real service /segment 'fields' output (OEM model).
    seg = {
        "landcover_classes": ["Forest and semi-natural areas", "Artificial surfaces",
                              "Water bodies", "Agricultural areas"],
        "landcover_codes": ["321", "121", "311", "512", "122", "112", "333", "211"],
        "landcover_coverage": {"Forest and semi-natural areas": 60.91,
                               "Artificial surfaces": 27.43,
                               "Water bodies": 11.56,
                               "Agricultural areas": 0.1},
        "landcover_dominant": "Forest and semi-natural areas",
        "landcover_desc": "Forest and semi-natural areas 61%, Artificial surfaces 27%, "
                          "Water bodies 12%, Agricultural areas 0%",
    }
    out = step.to_voyager_fields(seg, dict(step.DEFAULTS))
    check("class multi", out.get("fss_landcover_class") == seg["landcover_classes"])
    check("code multi", out.get("fss_landcover_code") == seg["landcover_codes"])
    check("dominant", out.get("fs_landcover_dominant") == "Forest and semi-natural areas")
    check("desc", out.get("fs_landcover_desc", "").startswith("Forest and semi-natural areas 61%"))
    check("pct forest", abs(out.get("fu_landcover_pct_forest_and_semi_natural_areas", 0) - 60.91) < 1e-6)
    check("pct artificial", abs(out.get("fu_landcover_pct_artificial_surfaces", 0) - 27.43) < 1e-6)
    check("pct water", abs(out.get("fu_landcover_pct_water_bodies", 0) - 11.56) < 1e-6)
    check("pct all double", all(isinstance(v, float) for k, v in out.items() if k.startswith("fu_")))
    # write_pct_fields off -> no fu_ fields
    cfg = dict(step.DEFAULTS); cfg[step.PARAMS.WRITE_PCT_FIELDS] = False
    out2 = step.to_voyager_fields(seg, cfg)
    check("pct fields suppressible", not any(k.startswith("fu_") for k in out2))


def test_empty_response():
    empty = {"landcover_classes": [], "landcover_codes": [], "landcover_coverage": {},
             "landcover_dominant": None, "landcover_desc": "No land cover detected."}
    out = step.to_voyager_fields(empty, dict(step.DEFAULTS))
    check("empty -> desc only", list(out.keys()) == ["fs_landcover_desc"])


def test_read_to_png():
    try:
        from PIL import Image
        import numpy as np
    except Exception as e:
        print("  SKIP  read_to_png (no PIL/numpy: %s)" % e)
        return
    # Synthetic 300x200 RGB with a black (nodata) left quarter.
    arr = np.zeros((200, 300, 3), dtype=np.uint8)
    arr[:, 75:, 0] = 40; arr[:, 75:, 1] = 120; arr[:, 75:, 2] = 30  # green-ish valid area
    p = os.path.join(HERE, "_synthetic.png")
    Image.fromarray(arr).save(p)
    try:
        cfg = dict(step.DEFAULTS)
        png, valid_pct = step.read_to_png(p, cfg)
        check("png produced", isinstance(png, (bytes, bytearray)) and len(png) > 0)
        # left quarter is black fill -> dropped -> ~75% valid
        check("nodata dropped (valid<90%)", 60.0 < valid_pct < 90.0)
        im = Image.open(io.BytesIO(png))
        check("png is RGBA", im.mode == "RGBA")
        check("png decimated <= target", max(im.size) <= cfg[step.PARAMS.TARGET_PX])
    finally:
        if os.path.exists(p):
            os.remove(p)


def test_info_dispatch_subprocess():
    # HQ loads the step via `<python> step.py info` and expects JSON. The tests/
    # voyager stub prints info() as JSON; --check must NOT hijack `info`.
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, STEP_FILE, "info"],
                         capture_output=True, text=True, env=env, cwd=HERE)
    ok = False
    try:
        info = json.loads(out.stdout.strip())
        ok = ("Land Cover Segmentation" in info.get("name", "")) and isinstance(info.get("params"), list)
    except Exception:
        ok = False
    check("info emits valid JSON", ok)
    if not ok:
        print("    stdout=%r stderr=%r" % (out.stdout[:300], out.stderr[:300]))


if __name__ == "__main__":
    print("Land Cover Segmentation step -- off-host tests")
    test_slug()
    test_to_voyager_fields()
    test_empty_response()
    test_read_to_png()
    test_info_dispatch_subprocess()
    print("\n%d passed, %d failed" % (_passed, _failed))
    sys.exit(1 if _failed else 0)
