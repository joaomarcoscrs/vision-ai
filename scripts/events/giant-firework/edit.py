"""Put the footage, the 3D view, the sparks, the words and the sound together."""

import json
import os
import shutil
import subprocess
import wave
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import film
import ground
import measure
import sources
import sparks
from film import BURST, CLIMB, END, FLY, FPS, LIFT, NUMBERS, OPENING, REWIND, WIDE, WIPE, H, W, smooth

HERE = Path(__file__).parent
CACHE = HERE / "outputs" / "cache"
WHITE, GREY, BLUE, ORANGE, GOLD = (245, 247, 250), (176, 184, 194), (96, 200, 255), (255, 150, 70), (255, 205, 110)
FESTIVAL = 650  # metres, the height the festival publishes for this shell
EIFFEL = 330
SOUND = [  # film second, footage second, seconds, loudness: the sound of the footage, cut to match the pictures
    (0, sources.seconds(film.FLASH) + OPENING, CLIMB + 0.1, 1.0),
    (CLIMB, 17.36, BURST - CLIMB + 0.1, 0.9),
    (BURST, 26.87, 6.4, 1.0),
    (FLY - 0.2, 29.5, 5.8, 0.8),
    (WIPE - 0.2, sources.seconds(film.FLASH) + 3.8, END - WIPE + 0.2, 1.0),
]
FONTS, STATE = {}, {}


def font(name, size):
    if (name, size) not in FONTS:
        file = dict(b="Lato-Bold", r="Lato-Regular", m="IBMPlexMono-Regular")[name]
        FONTS[name, size] = ImageFont.truetype(str(HERE / "assets" / f"{file}.ttf"), size)
    return FONTS[name, size]


def during(t, start, end, fade=0.25):
    return float(smooth((t - start) / fade) * (1 - smooth((t - end + fade) / fade)))


class Canvas:
    def __init__(self, rgb):
        self.image = Image.fromarray(rgb).convert("RGBA")

    def draw(self, paint, alpha=1.0):
        if alpha <= 0.004:
            return
        layer = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        paint(ImageDraw.Draw(layer))
        if alpha < 1:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
        self.image.alpha_composite(layer)

    def text(self, x, y, words, name="b", size=48, colour=WHITE, alpha=1.0, anchor="ls", halo=6):
        f, dark = font(name, size), (0, 0, 0, 150)
        self.draw(lambda d: d.text((x, y), words, font=f, fill=dark, anchor=anchor, stroke_width=halo, stroke_fill=dark), alpha)
        self.draw(lambda d: d.text((x, y), words, font=f, fill=(*colour, 255), anchor=anchor), alpha)

    def line(self, points, colour, width=4, alpha=1.0):
        points = [tuple(map(float, p)) for p in points]
        self.draw(lambda d: d.line(points, fill=(0, 0, 0, 130), width=width + 4, joint="curve"), alpha)
        self.draw(lambda d: d.line(points, fill=(*colour, 255), width=width, joint="curve"), alpha)

    def dashes(self, a, b, colour, width=4, alpha=1.0, count=24):
        a, b = np.asarray(a, float), np.asarray(b, float)
        for k in range(count):
            self.line([a + (b - a) * k / count, a + (b - a) * (k + 0.55) / count], colour, width, alpha)


def load():
    solution = np.load(CACHE / "solution.npz")
    scene = film.Scene(solution)
    STATE.update(
        scene=scene, light=dict(np.load(CACHE / "brightness.npz")), result=json.loads((CACHE / "result.json").read_text())
    )
    STATE["water"] = cv2.GaussianBlur(cv2.resize(ground.texture()[0], (4096, 4096), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    STATE["footage"] = np.load(CACHE / "footage.npy", mmap_mode="r")
    old = np.linspace(0, 5.7, 58)
    STATE["widths"] = old, [measure.width(p) for p in scene.at(old).swapaxes(0, 1)]


def footage(t):
    """The part of the footage we show, nearest frame to each moment."""
    at = np.clip(film.frame(t) - film.KEPT[0], 0, len(STATE["footage"]) - 1)
    image = STATE["footage"][int(round(at))][:, film.CROP : film.CROP + round(W / film.ZOOM)]
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_CUBIC)


def river(view):
    """How much water each pixel shows, from the map."""
    p, rows, focal, cx, cy = view
    to_view = rows @ np.array([[1, 0, -p[0]], [0, 0, ground.RIVER_BED - p[1]], [0, 1, -p[2]]])
    lens = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    scale = 2 * ground.HALF / 4096
    to_ground = np.array([[scale, 0, ground.MIDDLE[0] - ground.HALF], [0, scale, ground.MIDDLE[1] - ground.HALF], [0, 0, 1]])
    m = lens @ to_view @ to_ground
    mask = cv2.warpPerspective(STATE["water"], m, (W, H), flags=cv2.INTER_LINEAR).astype("f4") / 255
    y, x = np.mgrid[0:H, 0:W]
    below = ((x - cx) / focal * rows[0, 1] + (y - cy) / focal * rows[1, 1] + rows[2, 1]) < -0.004  # not above the horizon
    return mask * below


def paths(t):
    """How strongly the whole flights are drawn."""
    return 0.50 * during(t, 3.9, CLIMB - 0.3, 0.9) + 0.16 * during(t, FLY + 0.2, WIPE - 0.3, 1.0)


def night(t):
    """The 3D view with the firework in it."""
    scene, light, view, old = STATE["scene"], STATE["light"], STATE["scene"].camera(t), film.age(t)
    world = cv2.imread(str(CACHE / "world" / f"{round(t * FPS):04d}.png"), cv2.IMREAD_UNCHANGED)[..., 2::-1]
    world = sparks.linear(world.astype("f4") / 65535)
    layer, below = sparks.Light(), sparks.Light()
    sparks.burst(layer, scene, light, view, old)
    sparks.flights(layer, scene, view, old, paths(t))
    if CLIMB < t < BURST:
        sparks.shell(layer, scene, view, (t - CLIMB) / (BURST - CLIMB))
    glow = layer.image()
    if old > 0 and view[0][1] > 20:
        sparks.burst(below, scene, light, view, old, mirrored=True)
        shine = cv2.GaussianBlur(below.image(), (0, 0), 3, sigmaY=26) * 0.6
        glow += shine * river(view)[..., None]
    return world, glow


def finish(world, glow):
    return (np.clip(1 - (1 - np.clip(world, 0, 1)) * np.exp(-glow), 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("u1")


def real(t):
    """The footage, with the flights drawn over it once they are known."""
    image = footage(t)
    power = paths(t)
    if power <= 0:
        return image
    layer = sparks.Light()
    sparks.flights(layer, STATE["scene"], STATE["scene"].camera(0), film.age(t), power)
    return finish((image.astype("f4") / 255) ** 2.2, layer.image(0.6))


def frame(t):
    if t < LIFT:
        picture = real(t)
    elif t < WIPE + 0.8:
        picture = finish(*night(t))
        if t < LIFT + 0.9:
            mix = float(smooth((t - LIFT) / 0.9))
            picture = (real(t) * (1 - mix) + picture * mix).astype("u1")
    else:
        picture = footage(t)
    if WIPE <= t < WIPE + 0.8:
        edge = round(W * float(smooth((t - WIPE) / 0.8)))
        picture[:, :edge] = footage(t)[:, :edge]
        picture[:, max(0, edge - 2) : edge + 2] = 255
    c = Canvas(picture)
    words(c, t)
    return np.array(c.image.convert("RGB"))


def title(c, t, start, end, text):
    c.text(60, 128, text, "b", 66, WHITE, during(t, start, end))


def words(c, t):
    r, scene = STATE["result"], STATE["scene"]
    delay, far, heard = r["bang_delay_s"], r["distance_m"], r["bang_delay_s"] - OPENING
    wide, opened = near(r["width_m"]), near(r["opened_at_m"][0])
    show = lambda p: film.look(np.asarray(p, float), scene.camera(t))[0]
    under, middle = scene.under, scene.middle

    # The wait for the sound
    title(c, t, -1, 3.7, "How big is this firework?")
    a = 1 - smooth((t - LIFT + 0.2) / 0.25)
    if t < heard:
        c.text(60, 1190, "No sound yet", "r", 46, GREY, during(t, 0.1, 9))
        c.text(60, 1284, f"{t + OPENING:.1f} s", "b", 92, WHITE, during(t, 0.1, 9))
    elif a > 0:
        pop = 1 - smooth((t - heard) / 0.35)
        c.draw(lambda d: d.rectangle([0, 0, W, H], outline=(*GOLD, 255), width=int(4 + 26 * pop)), pop)
        c.text(60, 1190, f"The bang took {delay:.1f} s", "r", 46, GREY, a)
        c.text(60, 1284, f"{far / 1000:.1f} km away", "b", 92 + int(14 * pop), GOLD, a)

    # From paths in the picture to flights in space
    title(c, t, 4.0, LIFT + 0.1, f"{r['sparks']} sparks, followed one by one")
    title(c, t, LIFT + 0.35, WIDE + 0.1, "Now each one flies in 3D")
    a = during(t, 4.5, WIDE + 0.1)
    if a > 0:
        x, side = (1020, "rs") if t < LIFT + 0.1 else (60, "ls")
        a = during(t, 4.5, LIFT + 0.1) if t < LIFT + 0.1 else during(t, LIFT + 0.4, WIDE + 0.1)
        for y, size, colour, text in (
            (1166, 38, GREY, "estimated direction"),
            (1226, 54, BLUE, "towards us"),
            (1286, 54, ORANGE, "away"),
        ):
            c.text(x, y, text, "r" if colour == GREY else "b", size, colour, a, side)

    # Where it was filmed
    title(c, t, WIDE + 0.2, CLIMB - 0.4, "All from one camera")
    a = during(t, WIDE + 0.2, REWIND + 0.5)
    if a > 0:
        p, q = show([0, 0, 0]), show(middle)
        c.dashes(p, q, WHITE, 3, a)
        c.draw(lambda d: d.ellipse([p[0] - 11, p[1] - 11, p[0] + 11, p[1] + 11], fill=(*WHITE, 255)), a)
        c.text(p[0] - 10, p[1] + 58, "filmed from here", "b", 40, WHITE, a, "ls" if p[0] < 300 else "ms")
        m = p + (q - p) * 0.44
        c.text(m[0] - 18, m[1] - 22, f"{far / 1000:.1f} km", "b", 48, GOLD, a, "rs")

    # The shell climbs, opens and grows beside the Eiffel Tower
    if CLIMB - 0.4 < t < FLY + 0.3:
        a = during(t, CLIMB - 0.3, FLY + 0.2)
        side = under[0] + 380
        level = lambda h, x=side: show([x, ground.RIVER_BED + h, middle[2]])
        c.line([level(0), level(700)], GREY, 3, a)
        for h in range(0, 701, 100):
            p = level(h)
            c.line([p, p + [16, 0]], GREY, 3, a)
            if h % 200 == 0 and h:
                c.text(p[0] + 24, p[1] + 11, f"{h} m", "m", 32, GREY, a)
        top = scene.under + film.TOWER * [1, 0, 1] + [0, EIFFEL, 0]
        p = show(top)
        c.text(min(p[0], W - 40), p[1] - 58, "Eiffel Tower", "r", 36, WHITE, a, "ms" if p[0] < W - 112 else "rs")
        c.text(min(p[0], W - 40), p[1] - 18, f"{EIFFEL} m", "r", 36, WHITE, a, "ms" if p[0] < W - 112 else "rs")
        title(c, t, CLIMB - 0.3, BURST + 2.1, "How high did it open?")
        b = during(t, CLIMB, BURST + 2.2)
        p, q = level(FESTIVAL), level(FESTIVAL, under[0] - 395)
        c.dashes(p, q, GREY, 3, b, 30)
        c.text(q[0] - 6, q[1] - 24, f"{FESTIVAL} m, the festival's figure", "r", 38, GREY, b, "rs")
        if t < BURST:
            now = scene.shell((t - CLIMB) / (BURST - CLIMB))
            p = show(now)
            c.text(p[0] + 34, p[1] + 14, f"{near(now[1] - under[1])} m", "b", 60, GOLD, b)
            c.text(60, 1300, "4× speed", "r", 38, GREY, during(t, CLIMB, BURST + 0.1))
        else:
            b = during(t, BURST - 0.2, BURST + 2.2)
            p, q = level(r["opened_at_m"][0]), level(r["opened_at_m"][0], under[0] - 40)
            c.line([p, q], GOLD, 4, b)
            c.text(540, 1010, f"This one opened {opened} m up", "b", 54, GOLD, b, "ms")
        title(c, t, BURST + 2.2, FLY + 0.1, "How wide did it get?")
        b = during(t, BURST + 2.4, FLY + 0.2)
        if b > 0:
            old = min(film.age(t), 5.7)
            p = scene.at(old)
            left, right = np.percentile(p[:, 0], [1, 99])
            high = middle[1] + 0.5 * r["width_m"] - 10
            i, j = show([left, high, middle[2]]), show([right, high, middle[2]])
            c.line([i, j], GOLD, 5, b)
            for e in (i, j):
                c.line([e - [0, 16], e + [0, 16]], GOLD, 5, b)
            size = wide if t > BURST + 5.6 else near(np.interp(old, *STATE["widths"]))
            c.text(540, (i[1] + j[1]) / 2 - 34, f"{size} m", "b", 100, GOLD, b, "ms")
            c.text(60, 1300, "almost two Eiffel Towers", "b", 52, WHITE, during(t, BURST + 4.6, FLY + 0.2))
            c.text(60, 1300, "real speed", "r", 38, GREY, during(t, BURST + 0.1, BURST + 4.5))

    # Through it and back to the footage
    title(c, t, FLY + 0.5, FLY + 3.8, "And from the inside")
    title(c, t, FLY + 3.9, WIPE - 0.1, "Back to where it was filmed")
    title(c, t, WIPE + 0.1, END + 2, "The real footage")
    a = during(t, NUMBERS - 0.3, END + 2)
    if a > 0:
        c.draw(lambda d: d.rectangle([0, 1066, W, H], fill=(6, 8, 12, 225)), a)
        c.text(60, 1176, f"{wide} m", "b", 104, GOLD, a)
        c.text(64, 1228, "wide", "r", 42, GREY, a)
        c.text(560, 1176, f"{opened} m", "b", 104, GOLD, a)
        c.text(564, 1228, "up when it opened", "r", 42, GREY, a)
        low, high = r["width_range_m"]
        tall, give = r["opened_at_m"][0], 2 * r["opened_at_sd_m"][0]
        c.text(64, 1302, f"likely {near(low)} to {near(high)} m", "r", 48, WHITE, a)
        c.text(564, 1302, f"likely {near(tall - give)} to {near(tall + give)} m", "r", 48, WHITE, a)


def near(x):
    return round(x / 10) * 10


def soundtrack(path):
    """The sound of the footage, cut to the film with short crossfades."""
    rate, source = sources.RATE, sources.audio()
    out = np.zeros(round(END * rate))
    for start, at, length, loud in SOUND:
        n = min(round(length * rate), len(out) - round(start * rate))
        piece = source[round(at * rate) : round(at * rate) + n] * loud
        fade = np.minimum(1, np.minimum(np.arange(n) / rate / 0.01, (n - np.arange(n)) / rate / 0.25))
        out[round(start * rate) : round(start * rate) + n] += piece * fade
    out *= np.minimum(1, (len(out) - np.arange(len(out))) / rate / 0.5)
    out = np.tanh(out / max(np.abs(out).max(), 1e-6) * 2.5) / np.tanh(2.5) * 0.89
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((out * 32767).astype("<i2").tobytes())


def job(k):
    cv2.imwrite(str(CACHE / "edit" / f"{k:04d}.jpg"), frame(k / FPS)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])


def start():
    cv2.setNumThreads(1)
    load()


def stills(seconds, folder):
    load()
    for t in seconds:
        path = folder / f"still-{t:05.2f}.png"
        cv2.imwrite(str(path), frame(round(t * FPS) / FPS)[..., ::-1])
        print(path)


def video(path):
    shutil.rmtree(CACHE / "edit", ignore_errors=True)
    (CACHE / "edit").mkdir()
    with Pool(max(1, (os.cpu_count() or 2) - 4), start) as pool:
        for _ in pool.imap_unordered(job, range(round(END * FPS)), chunksize=6):
            pass
    soundtrack(CACHE / "sound.wav")
    colour = "scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p"
    tags = "-color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart".split()
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-y",
        "-framerate",
        str(FPS),
        "-i",
        str(CACHE / "edit" / "%04d.jpg"),
    ]
    command += ["-i", str(CACHE / "sound.wav"), "-vf", colour, "-c:v", "libx264", "-preset", "slow", "-crf", "18"]
    command += ["-c:a", "aac", "-b:a", "192k", *tags, str(path)]
    subprocess.run(command, check=True)
