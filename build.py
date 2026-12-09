#!/usr/bin/env python3
"""בניית מפת משקעים מצטברת ל-90 שעות מנתוני השמ"ט, ודף אתר ב-site/"""
import argparse, bz2, datetime as dt, os, re, shutil, sys, tempfile
from pathlib import Path
from urllib.parse import urljoin, unquote
import numpy as np, requests

BASE = os.getenv("IMS_URL", "https://data.israel-meteo-service.org/ims/IMS_ICON/")
PATTERN = os.getenv("FILE_PATTERN", "")  # regex לסינון קבצים, אם צריך
HOURS = int(os.getenv("HOURS", "90"))
OUT = Path("site")
CITIES = {"Zefat":(35.50,32.96),"Haifa":(34.99,32.79),"Zemach":(35.59,32.70),
 "Hadera":(34.92,32.44),"TelAviv":(34.78,32.08),"Ashdod":(34.65,31.80),
 "Jerusalem":(35.21,31.77),"Ashkelon":(34.57,31.67),"BeerSheva":(34.79,31.25),
 "Sedom":(35.40,31.03),"MitzpeRamon":(34.80,30.61),"Paran":(35.15,30.36),"Eilat":(34.95,29.56)}
LEVELS = [0.1,0.5,1,3,5,10,15,20,30,40,60,80,100,150,200]
COLORS = ["#1ee6e6","#0a9be6","#0505e6","#05f505","#05c305","#0a8c0a","#faf50a",
 "#e6be0a","#fa9605","#fa0505","#cd0505","#af0505","#fa05fa","#9650c3"]

def crawl(url, depth=3):
    r = requests.get(url, timeout=60); r.raise_for_status()
    for href in re.findall(r'href="([^"]+)"', r.text, re.I):
        u = urljoin(url, href)
        if not u.startswith(url) or u == url: continue
        if u.endswith("/"):
            if depth: yield from crawl(u, depth-1)
        else: yield u

def latest_run_files():
    files = [u for u in crawl(BASE) if re.search(r"(grib2?|grb2?)(\.bz2)?$", u, re.I)
             and re.search(PATTERN, unquote(u), re.I)]
    if not files: sys.exit("לא נמצאו קובצי GRIB. הריצו: python build.py --list")
    prec = [u for u in files if re.search(r"tot_?prec|[_/]tp[_.]", u, re.I)]
    files = prec or files
    def run_key(u):
        m = re.search(r"20\d{6}[_T/-]?(00|06|12|18)", unquote(u))
        return re.sub(r"\D", "", m.group()) if m else u.rsplit("/",1)[0]
    runs = {}
    for u in files: runs.setdefault(run_key(u), []).append(u)
    # מהריצה החדשה לישנה; קבצים ששמם מכיל את שעת היעד נבדקים קודם
    return [sorted(runs[k], key=lambda u: (not re.search(rf"[_f+]0?{HOURS}\D", u), u))
            for k in sorted(runs, reverse=True)[:3]]

def read_field(path):
    import eccodes as ec
    with open(path, "rb") as f:
        while (g := ec.codes_grib_new_from_file(f)) is not None:
            try:
                if ec.codes_get(g, "shortName").lower() not in ("tp", "tot_prec"): continue
                ec.codes_set(g, "stepUnits", "h")
                if (ec.codes_get_long(g,"startStep"), ec.codes_get_long(g,"endStep")) != (0, HOURS): continue
                lat = ec.codes_get_array(g, "latitudes"); lon = ec.codes_get_array(g, "longitudes")
                val = ec.codes_get_values(g)
                if ec.codes_get(g, "units") == "m": val = val * 1000
                run = dt.datetime.strptime(f'{ec.codes_get(g,"dataDate")}{ec.codes_get_long(g,"dataTime"):04d}', "%Y%m%d%H%M")
                return lon, lat, val, run
            finally: ec.codes_release(g)

def fetch():
    for urls in latest_run_files():
        for u in urls:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/"a.grib"
                with requests.get(u, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    src = bz2.BZ2File(r.raw) if u.endswith(".bz2") else r.raw
                    with open(p, "wb") as f: shutil.copyfileobj(src, f)
                print("בודק", u)
                if (res := read_field(p)): return res
    sys.exit(f"לא נמצא שדה משקעים מצטבר 0-{HOURS} שעות")

def draw(lon, lat, val, run):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, cartopy.crs as ccrs, cartopy.feature as cf
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from scipy.spatial import cKDTree
    gx, gy = np.meshgrid(np.arange(33.5,36.7,0.02), np.arange(29,34,0.02))
    dist, i = cKDTree(np.c_[lon, lat]).query(np.c_[gx.ravel(), gy.ravel()])
    z = np.ma.masked_where((dist > 0.1), val[i]).reshape(gx.shape)
    cmap = ListedColormap(COLORS); cmap.set_under("white"); cmap.set_over("#646464")
    fig = plt.figure(figsize=(8,10), dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree()); ax.set_extent([33.5,36.7,29,34])
    m = ax.pcolormesh(gx, gy, z, cmap=cmap, norm=BoundaryNorm(LEVELS, cmap.N), shading="nearest")
    ax.coastlines("10m", linewidth=1); ax.add_feature(cf.BORDERS.with_scale("10m"), linewidth=1)
    for n,(x,y) in CITIES.items():
        ax.plot(x, y, "k.", ms=3); ax.text(x, y, n, fontsize=9)
    gl = ax.gridlines(draw_labels=True, linestyle=":", color="gray")
    gl.top_labels = gl.right_labels = False
    plt.colorbar(m, ax=ax, ticks=LEVELS, extend="both", shrink=0.75, spacing="uniform", label="mm")
    ax.set_title(f"acc. TP to +{HOURS}h: {run:%a %d %b %HZ}".upper().replace("ACC. TP TO","acc. TP to").replace(f"+{HOURS}H",f"+{HOURS}h"), fontsize=15, family="monospace")
    fig.text(0.5, 0.04, "Data: Israel Meteorological Service (unofficial map)", ha="center", fontsize=8)
    fig.savefig(OUT/"map.png", bbox_inches="tight")

PAGE = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="1800"><title>משקעים מצטברים ל-{h} שעות</title>
<style>body{{margin:0 auto;max-width:820px;padding:16px;font-family:system-ui,sans-serif;background:#eef3f7;color:#102a43}}
img{{width:100%;background:#fff}}</style>
<h1>משקעים מצטברים ל-{h} שעות</h1>
<p>ריצת המודל: <bdi>{run:%d/%m/%Y %H}Z</bdi></p>
<a href="map.png?v={v}"><img src="map.png?v={v}" alt="מפת משקעים מצטברים"></a>
<p>מקור הנתונים: השירות המטאורולוגי הישראלי. זו אינה מפה רשמית.</p></html>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true")
    if ap.parse_args().list:
        for n,u in enumerate(crawl(BASE)):
            print(u)
            if n >= 60: break
        sys.exit()
    OUT.mkdir(exist_ok=True)
    data = fetch(); draw(*data)
    (OUT/"index.html").write_text(PAGE.format(h=HOURS, run=data[3], v=f"{data[3]:%Y%m%d%H}"), encoding="utf-8")
    print("נוצר: site/index.html")
