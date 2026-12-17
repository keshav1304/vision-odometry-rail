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

STYLE = """
body{font:17px/1.55 system-ui,sans-serif;max-width:1320px;margin:40px auto;padding:0 20px;
color:#191919;background:#fff}
img,video{width:100%;border-radius:6px;display:block} h1{margin-bottom:4px} h2{margin-top:56px}
h3{margin:28px 0 4px} p,ul{max-width:800px} .scroll{overflow-x:auto}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:28px 22px;margin-top:20px}
.grid h3{margin:0} .grid p{margin:0 0 8px;color:#444;font-size:15px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:7px 10px;border-bottom:1px solid #e4e4e4;text-align:right;vertical-align:bottom}
td:first-child,th:first-child{text-align:left} th{color:#444;font-weight:600}
"""

NETWORK = """
<h2>The neural network that finds the rails</h2>
<p>Everything after step 1 depends on knowing exactly where the two rails are. A neural network
labels every pixel of the image with one of ten classes, and the speed measurement uses the
<b>rail</b> pixels.</p>

<h3>The data: RailSem19</h3>
<p>RailSem19 is a public research dataset of 8,500 images (1920&times;1080) seen from the front of
trains and trams, with a class for every pixel. It covers main lines, stations, trams in city
streets, level crossings, fog and dusk.</p>
<ul>
<li><b>Split:</b> 6,900 images for training, 800 for choosing the best version, and 800 for the
final test. The split is made in blocks of 100 consecutive images, so near-identical neighbors
don't end up on both sides.</li>
<li><b>Classes:</b> the 19 original classes are merged into ten. Both kinds of rail become
<i>rail</i>, while poles, cars, people, signs and fences become <i>other</i>. Keeping classes such
as road and vegetation teaches the network what is <i>not</i> a rail.</li>
<li><b>Rails are rare:</b> only about 3% of the labeled pixels are rail, against 24% vegetation and
22% sky. Mistakes on rail pixels therefore count five times as much in training as mistakes on
vegetation.</li>
<li><b>The labels aren't perfect:</b> the pixel labels are partly made by other networks, so some of
the measured error is error in the labels.</li>
</ul>

<h3>Why SegFormer</h3>
<ul>
<li><b>It sees the whole scene.</b> Its transformer layers relate distant parts of the image, which
helps to follow a long, thin rail to the horizon and tell it apart from curbs and cables.</li>
<li><b>It keeps fine detail.</b> It combines features at four scales and answers at a quarter of the
input resolution. Rails are only a few pixels wide in the distance.</li>
<li><b>It works at other image sizes.</b> It has no fixed position encoding, so we can train at
1024&times;576 and run at 1536&times;928 on the test videos.</li>
<li><b>It is small enough.</b> We use the mid-size version, B2, with 27 million parameters.</li>
</ul>
<p>We chose it for these reasons, not from a comparison: no other network was trained.</p>

<h3>Fine-tuning</h3>
<p>The encoder, which is most of the network, started from weights pretrained on ImageNet. The small
part that turns its features into classes started from scratch, with a ten times higher learning
rate. Both were then trained together on RailSem19.</p>
<ul>
<li><b>Length:</b> 20,000 steps of 8 images, about 23 passes over the data, in 97 minutes on one
rented GPU (RTX PRO 4500).</li>
<li><b>Settings:</b> AdamW optimizer, learning rate 0.00006 with a short warm-up and then a linear
decrease, and weighted cross-entropy loss.</li>
<li><b>Variation:</b> random zoom, crop, left-right flip, brightness, contrast and color, so that
the network copes with other cameras and weather.</li>
</ul>
<img src="training.png" alt="Validation score during training and test score per class">
<p>Most of the gain comes in the first 5,000 steps, and after 16,000 the score is flat, so longer
training would not help. Overlap (IoU) is the shared area of prediction and label divided by their
combined area.</p>
<p>The rail score of 0.68 looks modest because a rail is so thin that one pixel of extra width costs
a lot. What matters here is the position of the rail's center. On the train's own track, where the
rails are at least 150 pixels apart, the network finds 99% of the rail points, and half of those are
within 9 mm of the labeled position.</p>
<img src="predictions.png" alt="Predicted classes for four test images">
<p>What the network predicts for four test images: an overgrown station, a main line at dusk, a tram
crossing and a foggy platform. The network never saw any RAIL-BENCH image during training.</p>
"""


def high_speed_text(tables: dict[str, pd.DataFrame]) -> str:
    fast = max(tables, key=lambda n: tables[n].true_mps.mean())
    t = tables[fast]
    err = (t.kf_mps - t.true_mps) * 3.6
    raw = (t.raw_mps - t.true_step_mps) * 3.6
    slow, quick = t.true_mps * 3.6 < 55, t.true_mps * 3.6 > 64
    scatter = travel_scatter(tables)
    sharp = [s for *_, s, _, skipped in scatter if skipped]
    blurred = [s for *_, s, _, skipped in scatter if not skipped]
    return f"""
<h2>Why high speeds are less reliable</h2>
<p>{html.escape(fast.removeprefix("RAIL-BENCH ").capitalize())} is the only fast clip, and its
single readings are clearly worse. Below 55 km/h they scatter by {raw[slow].std():.1f} km/h; above
64 km/h, by {raw[quick].std():.1f} km/h.</p>
<img src="high_speed.png" alt="Blurred ground, reading errors against speed, and scatter with and
without blur">
<ul>
<li><b>Motion blur is the main cause.</b> At 65 km/h the train moves 18 cm in a hundredth of a
second, so the stones and sleeper edges we match smear into streaks.</li>
<li><b>The longer jump between frames is not.</b> We skipped every other frame of the slower clips,
which gives the same 1.5&ndash;1.8 m jump with sharp images. Those distances scatter by only
{min(sharp):.1f}&ndash;{max(sharp):.1f} cm, against {max(blurred):.1f} cm in the blurred clip.</li>
<li><b>Blur also makes it easier to pick the wrong sleeper.</b> Sleepers repeat every 60 cm or so,
and only the irregular stones between them show which one is which. A mistake of one whole sleeper
is an error of about 22 km/h at 10 images per second. The Kalman filter rejects such jumps.</li>
<li><b>A small steady error grows with speed.</b> This clip reads {-err.mean():.1f} km/h (about
{-100 * err.mean() / (t.true_mps.mean() * 3.6):.0f}%) low on average. The filter can't remove that,
because it is in every reading. We don't know the cause yet. A slightly wrong camera height or depth
of the ground below the rails would look like this.</li>
<li><b>There is a hard limit at 108 km/h.</b> We search for shifts up to 3 m between images, and at
10 images per second that is 108 km/h.</li>
</ul>
<p>This rests on one fast clip, which is also the darkest, so treat the size of the effect as an
indication. A shorter exposure would reduce the blur, and a higher frame rate would raise the limit.
The gray outliers near 11 km/h are from scene 11, where the barrier at the end of the track disturbs
the measurement.</p>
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
) -> None:
    """Write report.html into `out`. `videos`: (scene number, title, file name)."""
    vids = "".join(
        f"<div><h3>{html.escape(title)}</h3><p>{html.escape(SCENES.get(n, ''))} "
        f"{tables[title].true_mps.min() * 3.6:.0f}&ndash;{tables[title].true_mps.max() * 3.6:.0f} "
        f'km/h.</p><video controls loop muted preload="metadata" '
        f'poster="{write_poster(out / file)}" src="{file}"></video></div>'
        for n, title, file in videos
    )
    rmse = [float(np.sqrt(((t.kf_mps - t.true_mps) ** 2).mean()) * 3.6) for t in tables.values()]
    (out / "report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Train speed from one camera</title>
<style>{STYLE}</style>
<h1>Train speed from one camera</h1>
<p>Speed measured from video alone and compared with the motion recorded by GPS and motion sensors.
On four clips the typical error is {min(rmse):.2f} to {max(rmse):.2f} km/h.</p>
<h2>How it works</h2><img src="how_it_works.png" alt="The five steps of the method">
<h2>Videos</h2>
<p>The yellow bars are painted on the track every 5 m and moved only by the distance we measured.
If the speed is right, they stay glued to the same sleepers. If it is wrong, they slide. Their
labels are meters from where the clip started, not from the train.</p>
<div class="grid">{vids}</div>
<h2>Results</h2><img src="results.png" alt="Measured and true speed over time for each clip">
<div class="scroll">{summary.to_html(index=False, border=0)}</div>
<p>Typical error is the root mean square error over all frames. The filter was set up on scene 11
only. One of its rules (the largest jump it accepts) was corrected after looking at scene 18, so
scene 18 is not a fully independent test.</p>
{high_speed_text(tables)}
{NETWORK}
</html>""")
