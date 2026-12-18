"""The HTML report of a speed run."""

import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from railvo.viz.speed_figures import travel_scatter

# What each clip shows, by scene number.
SCENES = {
    11: "Gentle right curve into a station, then a slow stop at the end of the track.",
    12: "Speeding up through a station on almost straight track.",
    18: "The high-speed clip: straight track in dim light, with visible motion blur.",
    21: "Straight past freight sidings, then a left curve and a stop at a road crossing.",
}

# Why a clip of the RAIL-BENCH test is above 1 km/h.
BENCHMARK_NOTES = {15: "just over the line"}
DEV_SCENES = (11, 12, 18, 21)  # looked at while building the method

SEGFORMER = "https://arxiv.org/abs/2105.15203"
RAILSEM19 = "https://www.wilddash.cc/railsem19"
HERO_SCENE = 21  # the clip at the top of the page

STYLE = """
body{font:17px/1.55 system-ui,sans-serif;max-width:1320px;margin:40px auto;padding:0 20px;
color:#191919;background:#fff}
img,video{width:100%;border-radius:6px;display:block} h1{margin-bottom:4px} h2{margin-top:56px}
h3{margin:28px 0 4px} p,ul{max-width:800px} .scroll{overflow-x:auto}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:28px 22px;margin-top:20px}
.grid h3{margin:0} .grid p{margin:0 0 8px;color:#444;font-size:15px}
.chart{max-width:800px}
.hero p{font-size:17px;color:#191919} .hero>div{display:flex;flex-direction:column}
.hero img,.hero video{margin-top:auto}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:7px 10px;border-bottom:1px solid #e4e4e4;text-align:right;vertical-align:bottom}
td:first-child,th:first-child{text-align:left} th{color:#444;font-weight:600}
td.note,th.note{text-align:left}
"""

NETWORK = """
<h2 id="network">The neural network that finds the rails</h2>
<p>Everything else builds on this step. The network is SegFormer with its mid-size encoder, MiT-B2.
It gives every pixel one of ten classes, and the speed measurement uses the rail pixels.</p>

<h3>What it learned from: RailSem19</h3>
<p>RailSem19 is a set of 8,500 labeled images taken from the front of trains and trams.</p>
<img class="chart" src="class_share.png" alt="Share of pixels per class; rails cover about 3%">
<p>Because rails are so rare, a mistake on a rail pixel counts five times as much as one on
vegetation. The labels are partly machine-made, so they contain errors too.</p>

<h3>Why SegFormer</h3>
<img src="network.png" alt="The network: image, encoder at four scales, decoder, class map">
<p>Rails are thin but run through the whole picture, and SegFormer looks at fine detail and
the whole scene together. The colorful pictures are its real internal signals for this image:
similar colors mean the network sees similar things.</p>
<p>We also tested SAM3 and Mask R-CNN, but their accuracy was poor and they took very long to
process an image. Of the SegFormer sizes we tested, MiT-B2 gave the best results.</p>

<h3>How well it works</h3>
<img src="training.png" alt="Validation score during training and test score per class">
<p>The score levels off after about 16,000 steps, so longer training wouldn't help. Rail scores only
0.68 because one extra pixel of width costs a lot on something so thin. Its position, which is what
we need, is accurate: the typical error is 9 mm on the train's own track close to the camera.</p>
<img src="predictions.png" alt="Four test images, each next to its predicted classes">
<p>Four test images the network never trained on, each with its prediction on the right.</p>
"""


def benchmark_text(bench: pd.DataFrame, frozen: pd.DataFrame | None = None) -> str:
    """The test on the camera A clips with ground truth. `frozen`: the same before the fixes."""
    n = bench.scene.str[6:8].astype(int)
    below = (bench.rmse_kmh <= 1) & (bench.coverage >= 0.95)
    before = (frozen.set_index("scene").rmse_kmh if frozen is not None else bench.rmse_kmh).reindex(
        bench.scene
    )
    changed = (before.to_numpy() - bench.rmse_kmh.to_numpy()) ** 2 > 0.01**2
    rows = "".join(
        f"<tr><td>{k}{'*' if k in DEV_SCENES else ''}</td>"
        f"<td>{r.true_min_kmh:.0f}&ndash;{r.true_max_kmh:.0f}</td><td>{r.rmse_kmh:.2f}</td>"
        f"<td>{f'{b:.2f}' if c else ''}</td>"
        f"<td>{r.worst_kmh:.1f}</td><td>{r.distance_m:.0f} / {r.distance_true_m:.0f}</td>"
        f"<td>{'below' if ok else '<b>above</b>'}</td>"
        f"<td class='note'>{BENCHMARK_NOTES.get(k, '') if not ok else ''}</td></tr>"
        for k, r, ok, b, c in zip(n, bench.itertuples(), below, before, changed, strict=True)
    )
    new = ~n.isin(DEV_SCENES)
    err = (bench.distance_m / bench.distance_true_m - 1) * 100
    return f"""
<h2 id="benchmark">{len(bench)} RAIL-BENCH clips</h2>
<p>RAIL-BENCH has 30 clips with true positions, from two cameras. We test on the {len(bench)} from
the camera that takes 12-megapixel images 10 times a second (scenes 1&ndash;{n.max()}):
{bench.seconds.sum() / 60:.0f} minutes and {bench.distance_true_m.sum() / 1000:.1f} km of track at
0&ndash;99 km/h. The other 8 clips come from a camera that takes only 4.6 images a second. At that
rate the train moves several sleepers between images, which this method is not built for, so we
leave them out.</p>
<p>We first ran the clips without changing any setting. The bar was set before the first new clip
was run: a typical error of at most 1 km/h, with a speed in at least 95% of frames. Since then we
have made one fix: the method now also looks for backward movement, for reversing trains. The chart
and table show the results with that fix; the table also lists the errors from before it.</p>
<img class="chart" src="benchmark.png" alt="Typical error of each clip against its speed">
<ul>
<li><b>{below.sum()} of {len(bench)} clips are below 1 km/h</b>, and {below[new].sum()} of the
{new.sum()} we had never looked at. The one above, scene 15, misses the line by 0.07 km/h.</li>
<li><b>Measured distances are within {err.abs().max():.1f}% of the truth</b> on every clip.</li>
<li><b>Reversing works.</b> In scenes 6 and 8 the train runs backwards for the whole clip. Before
the fix the method only looked for forward movement; the errors dropped from 3.65 to 0.17 km/h and
from 11.5 to 0.24 km/h. Driving forwards, every clip gives the same result as before, apart from
scene 21: when the train stops, the filter now briefly reads up to 2 km/h backwards (0.28 to
0.33 km/h).</li>
</ul>
<details><summary>Every clip</summary><div class="scroll"><table>
<tr><th>Scene</th><th>True speed (km/h)</th><th>Typical error (km/h)</th>
<th>Before the fix</th><th>Worst (km/h)</th><th>Distance, measured / true (m)</th>
<th>1 km/h</th><th class="note">Note</th></tr>{rows}</table></div>
<p>* Used while building the method. The filter was set up on scene 11. Every clip has a speed in
100% of frames. &ldquo;Before the fix&rdquo; is only shown where it differs.</p></details>
"""


def high_speed_text(tables: dict[str, pd.DataFrame]) -> str:
    fast = max(tables, key=lambda n: tables[n].true_mps.mean())
    t = tables[fast]
    raw = (t.raw_mps - t.true_step_mps) * 3.6
    slow, quick = t.true_mps * 3.6 < 55, t.true_mps * 3.6 > 64
    scatter = travel_scatter(tables)
    sharp = [s for *_, s, _, skipped in scatter if skipped]
    blurred = [s for *_, s, _, skipped in scatter if not skipped]
    return f"""
<h2>Speed and motion blur</h2>
<p>Fast clips are not the problem we first thought. Six clips at 77&ndash;99 km/h have typical
errors of 0.27&ndash;0.90 km/h, with distances within 0.8% of the truth. Before the RAIL-BENCH test,
scene 18 at 53&ndash;66 km/h was our only fast clip, and it looked worse.</p>
<p>What does change is the scatter of single readings. In {
        html.escape(fast.removeprefix("RAIL-BENCH "))
    } it is {raw[slow].std():.1f} km/h below 55 km/h and {raw[quick].std():.1f} km/h
above 64 km/h. The filter evens this out.</p>
<img src="high_speed.png" alt="Blurred ground, reading errors against speed, and scatter with and
without blur">
<ul>
<li><b>In scene 18, motion blur is the cause.</b> At 65 km/h the train moves 18 cm in a hundredth of
a second, so the stones and sleeper edges we match smear into streaks.</li>
<li><b>The longer jump between frames is not.</b> We skipped every other frame of the slower clips,
which gives the same 1.5&ndash;1.8 m jump with sharp images. Those distances scatter by only
{min(sharp):.1f}&ndash;{max(sharp):.1f} cm, against {max(blurred):.1f} cm in the blurred clip.</li>
<li><b>Speed is not the only factor.</b> Across the 22 clips, single readings scatter by 0.5 to 5
cm, and some slow clips scatter as much as fast ones. We haven't yet checked what else matters, such
as light or the look of the ground.</li>
<li><b>Scene 18 reads about 1% low, but other fast clips don't.</b> They are within &minus;0.5% to
+0.8%, so the offset belongs to that clip and not to high speed.</li>
<li><b>There is a hard limit.</b> We search for shifts up to 3 m between images: 108 km/h at 10
images per second.</li>
</ul>
"""


def write_poster(video: Path) -> str:
    """Save a frame from 40% into the video next to it, as the preview picture; returns its name."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(0.4 * cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video}")
    poster = video.with_suffix(".jpg")
    cv2.imwrite(str(poster), frame)
    return poster.name


def write_report(
    out: Path,
    summary: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    videos: list[tuple[int, str, str]],
    bench: pd.DataFrame | None = None,
    frozen: pd.DataFrame | None = None,
) -> None:
    """Write report.html into `out`. `videos`: (scene number, title, file name)."""
    vids = "".join(
        f"<div><h3>{html.escape(title)}</h3><p>{html.escape(SCENES.get(n, ''))} "
        f"{tables[title].true_mps.min() * 3.6:.0f}&ndash;{tables[title].true_mps.max() * 3.6:.0f} "
        f'km/h.</p><video controls loop muted preload="metadata" '
        f'poster="{write_poster(out / file)}" src="{file}"></video></div>'
        for n, title, file in videos
    )
    hero = next(file for n, _, file in videos if n == HERO_SCENE) if videos else ""
    rmse = [float(np.sqrt(((t.kf_mps - t.true_mps) ** 2).mean()) * 3.6) for t in tables.values()]
    headline = f"Typically within {min(rmse):.2f} to {max(rmse):.2f} km/h on four clips."
    if bench is not None:
        good = ((bench.rmse_kmh <= 1) & (bench.coverage >= 0.95)).sum()
        headline = (
            f"Tested against GPS and motion sensors on {len(bench)} RAIL-BENCH clips: "
            f"{good} have a typical error of 1 km/h or less, up to 99 km/h."
        )
    (out / "report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Train speed from one camera</title>
<style>{STYLE}</style>
<h1>Train speed from one camera</h1>
<div class="grid hero">
<div><p><b>We trained <a href="{SEGFORMER}">SegFormer (MiT-B2)</a> on
<a href="{RAILSEM19}">RailSem19</a> to find the rails.</b> Camera image on the left, its output on
the right. <a href="#network">More details</a></p>
<img src="split_view.jpg" alt="Camera image next to the network's output"></div>
<div><p><b>From the rails we measure speed.</b> {headline}
<a href="#{"benchmark" if bench is not None else "results"}">More details</a></p>
<video controls autoplay loop muted playsinline src="{hero}"></video></div>
</div>
<h2>How it works</h2><img src="how_it_works.png" alt="The five steps of the method">
{NETWORK}
<h2>Videos</h2>
<p>The yellow bars are painted on the track every 5 m and moved only by the distance we measured.
If the speed is right, they stay glued to the same sleepers. If it is wrong, they slide. Their
labels are meters from where the clip started, not from the train.</p>
<div class="grid">{vids}</div>
<h2 id="results">Results on the four clips above</h2>
<img src="results.png" alt="Measured and true speed over time for each clip">
<div class="scroll">{summary.to_html(index=False, border=0)}</div>
<p>Typical error is the root mean square error over all frames. The filter was set up on scene 11
only. One of its rules (the largest jump it accepts) was corrected after looking at scene 18, so
scene 18 is not a fully independent test.</p>
{benchmark_text(bench, frozen) if bench is not None else ""}
{high_speed_text(tables)}
</html>""")
