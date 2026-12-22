"""Pixel Video Studio

  python pixel_studio.py                                   # choose a video, then menu
  python pixel_studio.py in.mp4 -p auto                    # best preset for this video
  python pixel_studio.py in.mp4 -p video                   # colours taken from the video
  python pixel_studio.py in.mp4 -p all                     # one output per palette
  python pixel_studio.py in.mp4 --preview                  # compare palettes on one image
  python pixel_studio.py in.mp4 --text-box 0,800,1080,200  # force a sharp area (x,y,w,h)

Needs: pip install opencv-python numpy   (ffmpeg on PATH keeps the audio)
"""
import argparse, os, shutil, subprocess, sys, traceback
import cv2
import numpy as np

# All colours are RGB, dark to light
PALETTES = {
    "blue": [(12,8,25),(25,20,55),(45,40,95),(65,75,135),(95,115,175),(140,160,205),(190,205,230),(240,245,255)],
    "purple": [(20,8,25),(45,15,60),(75,25,100),(110,45,140),(150,75,175),(190,120,210),(225,175,235),(250,230,255)],
    "amber": [(20,12,15),(45,30,30),(80,55,45),(120,85,55),(155,115,65),(185,150,95),(220,195,155),(245,240,235)],
    "emerald": [(5,15,10),(10,35,20),(15,60,30),(25,90,45),(40,125,65),(75,160,100),(140,205,160),(235,250,240)],
    "crimson": [(12,5,15),(25,8,30),(45,10,45),(70,12,60),(95,15,75),(125,20,90),(185,70,130),(245,220,240)],
    "cyberpunk": [(10,5,20),(35,10,55),(75,15,100),(130,20,145),(190,30,175),(220,65,180),(245,125,195),(250,230,255)],
    "monochrome": [(0,0,0),(30,30,30),(60,60,60),(90,90,90),(125,125,125),(160,160,160),(205,205,205),(255,255,255)],
}
CHOICES = ["auto", "video", "original"] + list(PALETTES)


def find_ffmpeg():
    """FFmpeg from PATH, or the copy packed inside the exe."""
    try:
        import imageio_ffmpeg
        return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


def to_lab(bgr):
    return cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def sample_frames(path, count=30):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > 0:
        for pos in np.linspace(0, total - 1, min(count, total), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, f = cap.read()
            if ok:
                frames.append(f)
    else:  # some formats don't report a length
        while len(frames) < count:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("No readable frames.")
    return frames


def analyse(frames):
    smalls = [cv2.resize(f, (160, 160), interpolation=cv2.INTER_AREA) for f in frames]
    lab = np.vstack([to_lab(s) for s in smalls])
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    grays = [cv2.resize(g, (480, max(2, 480 * g.shape[0] // g.shape[1]))) for g in grays]
    lo, mid, hi = np.percentile(lab[:, 0], [1, 50, 99])
    return {
        "lab": lab, "lo": lo, "mid": mid, "hi": max(hi, lo + 1),
        "edges": float(np.mean([np.mean(cv2.Canny(g, 60, 150) > 0) for g in grays])),
        "soft": float(np.median([cv2.Laplacian(g, cv2.CV_64F).var() for g in grays])),
    }


def best_preset(stats):
    ab = stats["lab"][::7, 1:] - 128
    chroma = np.linalg.norm(ab, axis=1)
    if chroma.mean() < 8:
        return "monochrome"
    ab, weight = ab[chroma > 8], chroma[chroma > 8]

    def error(name):
        pal = to_lab(np.array(PALETTES[name], np.uint8)[:, ::-1].copy())[:, 1:] - 128
        dist = np.linalg.norm(ab[:, None] - pal[None], axis=2).min(axis=1)
        return np.average(dist, weights=weight)

    return min((n for n in PALETTES if n != "monochrome"), key=error)


def make_style(name, stats, width, height, block=None, colors=16):
    """Settings worked out separately for each palette and video."""
    if name == "auto":
        name = best_preset(stats)
    style = {"name": name, "palette": None, "lut": None}
    span = 255.0
    if name == "video":
        cv2.setRNGSeed(1)
        data = stats["lab"][::5].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
        centers = cv2.kmeans(data, colors, None, crit, 3, cv2.KMEANS_PP_CENTERS)[2]
        centers = centers[np.argsort(centers[:, 0])].astype(np.uint8)
        style["palette"] = cv2.cvtColor(centers[None], cv2.COLOR_LAB2BGR)[0]
    elif name != "original":
        pal = np.array(PALETTES[name], np.uint8)[:, ::-1].copy()
        L = to_lab(pal)[:, 0]
        order = np.argsort(L)
        lab = to_lab(pal[order])
        steps = np.linspace(0, len(lab) - 1, 16)
        lab = np.stack([np.interp(steps, range(len(lab)), lab[:, c]) for c in range(3)], 1)
        pal = cv2.cvtColor(lab.round().astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
        L = to_lab(pal)[:, 0]
        span = L[-1] - L[0]
        # stretch this video's brightness onto this palette's range
        x = np.clip((np.arange(256) - stats["lo"]) / (stats["hi"] - stats["lo"]), 0, 1)
        mid = np.clip((stats["mid"] - stats["lo"]) / (stats["hi"] - stats["lo"]), 0.05, 0.95)
        gamma = np.clip(np.log(0.45) / np.log(mid), 0.65, 1.5)
        target = L[0] + x ** gamma * span
        style["palette"] = pal
        style["lut"] = np.abs(target[:, None] - L[None]).argmin(axis=1)
    # more detail in the video -> smaller blocks
    base = min(width, height) / np.interp(stats["edges"], [0.02, 0.15], [90, 160])
    style["block"] = block or max(2, int(round(base)))
    # softer video or flatter palette -> more sharpening
    style["sharp"] = float(np.interp(stats["soft"], [50, 500], [0.3, 0.05]) * min(1.3, 255 / span))
    return style


def quantize(bgr, style):
    """Return the image in palette colours."""
    if style["palette"] is None:
        return bgr.copy()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    if style["lut"] is not None:  # presets: match by brightness
        return style["palette"][style["lut"][lab[:, :, 0]]]
    pal = to_lab(style["palette"])
    px = lab.reshape(-1, 3).astype(np.float32)
    idx = np.concatenate([((px[i:i + 20000, None] - pal[None]) ** 2).sum(2).argmin(1)
                          for i in range(0, len(px), 20000)])
    return style["palette"][idx].reshape(bgr.shape)


def find_text(frame):
    """Heuristic: rows of small, high-contrast shapes. Returns boxes."""
    h, w = frame.shape[:2]
    s = min(1.0, 960 / w)
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    otsu = cv2.threshold(grad, 0, 255, cv2.THRESH_OTSU)[0]
    edges = (grad > max(otsu, 40)).astype(np.uint8)
    # drop long outlines (shoulders, frames) so they don't swallow captions
    _, labels, info, _ = cv2.connectedComponentsWithStats(edges)
    edges[((info[:, 2] > 120) | (info[:, 3] > 90))[labels]] = 0
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))
    boxes = []
    for x, y, bw, bh, area in cv2.connectedComponentsWithStats(joined)[2][1:]:
        if 8 <= bh <= 90 and bw >= 2.5 * bh and area / (bw * bh) > 0.4:
            part = gray[y:y + bh, x:x + bw]
            ink = cv2.threshold(part, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            if ink.mean() > 0.5:
                ink = 1 - ink
            glyphs = cv2.connectedComponentsWithStats(ink)[2][1:]
            letters = sum(g[3] >= 0.4 * bh and g[2] <= 1.5 * g[3] for g in glyphs)
            if letters >= 3 and part.std() > 45 and 0.15 < edges[y:y + bh, x:x + bw].mean() < 0.8:
                x0, y0 = max(0, int((x - 3) / s)), max(0, int((y - 3) / s))
                boxes.append((x0, y0, int((bw + 6) / s), int((bh + 6) / s)))
    return boxes


def keep_text(out, src, box, style):
    """Redraw an area at full resolution, keeping letters distinct."""
    x, y, w, h = box
    roi, dst = src[y:y + h, x:x + w], out[y:y + h, x:x + w]
    if roi.size == 0:
        return
    if style["palette"] is None:
        dst[:] = roi
        return
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] > 0
    if light.all() or not light.any():
        dst[:] = quantize(roi, style)
        return
    pal = style["palette"]
    means = np.array([roi[~light].mean(0), roi[light].mean(0)], np.uint8)
    dark_c, light_c = quantize(means[None], style)[0]
    L = to_lab(pal)[:, 0]
    if not np.array_equal(dark_c, light_c):  # palette already separates them
        dst[:] = quantize(roi, style)
        return
    # same colour: force contrast so letters stay visible
    dark_c, light_c = pal[L.argmin()], pal[L.argmax()]
    dst[:] = np.where(light[:, :, None], light_c, dark_c)


def render(frame, style, state, text=True, extra=()):
    h, w = frame.shape[:2]
    b = style["block"]
    gw, gh = -(-w // b), -(-h // b)
    padded = cv2.copyMakeBorder(frame, 0, gh * b - h, 0, gw * b - w, cv2.BORDER_REPLICATE)
    small = cv2.resize(padded, (gw, gh), interpolation=cv2.INTER_AREA)
    a = style["sharp"]
    sharp = cv2.addWeighted(small, 1 + a, cv2.GaussianBlur(small, (0, 0), 1), -a, 0)
    cells = quantize(sharp, style)
    # anti-flicker: reuse the old block when the source barely changed (no blending)
    if "src" in state:
        still = cv2.absdiff(small, state["src"]).max(axis=2) < 7
        cells[still] = state["cells"][still]
        small[still] = state["src"][still]
    state["src"], state["cells"] = small, cells
    out = cv2.resize(cells, (gw * b, gh * b), interpolation=cv2.INTER_NEAREST)[:h, :w].copy()
    for box in (find_text(frame) if text else []) + list(extra):
        keep_text(out, frame, box, style)
    return out


def convert(path, out_path, style, text, extra):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = proc = None
    state, n = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = render(frame, style, state, text, extra)
        out = out[:out.shape[0] // 2 * 2, :out.shape[1] // 2 * 2]  # even size for codecs
        if n == 0:
            h, w = out.shape[:2]
            ffmpeg = find_ffmpeg()
            if ffmpeg:
                proc = subprocess.Popen(
                    [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", path,
                     "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "14",
                     "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_path],
                    stdin=subprocess.PIPE)
            else:
                print("ffmpeg not found: saving without audio.")
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise SystemExit("Could not create output video.")
        if proc:
            proc.stdin.write(out.tobytes())
        else:
            writer.write(out)
        n += 1
        if n % 20 == 0:
            print(f"\r{style['name']}: {n}/{total or '?'} frames", end="", flush=True)
    cap.release()
    if writer:
        writer.release()
    if proc:
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("ffmpeg failed.")
    print(f"\nSaved {out_path} ({n} frames)")


VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv",
               ".flv", ".mpg", ".mpeg", ".3gp", ".ts", ".gif")


def video_problem(path):
    """Return why a file is not a usable video, or None if it is fine."""
    if not os.path.isfile(path):
        return "File not found."
    if not path.lower().endswith(VIDEO_TYPES):
        return "Not a video file type."
    cap = cv2.VideoCapture(path)  # check the contents, not just the name
    frames_ok = cap.read()[0] and cap.read()[0]
    cap.release()
    return None if frames_ok else "No playable video inside this file."


def ask_for_video():
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
    except Exception:  # no window available: type or drag the path instead
        while True:
            path = input("Video file path (Enter to quit): ").strip().strip("\"'")
            if not path:
                raise SystemExit("No video chosen.")
            problem = video_problem(path)
            if not problem:
                return path
            print("Rejected:", problem)
    patterns = " ".join("*" + e for e in VIDEO_TYPES)
    while True:
        path = filedialog.askopenfilename(
            parent=root, title="Choose a video", filetypes=[("Video files", patterns)])
        if not path:
            root.destroy()
            raise SystemExit("No video chosen.")
        problem = video_problem(path)
        if not problem:
            root.destroy()
            return path
        messagebox.showerror("File rejected", problem, parent=root)


def ask_for_palette(suggested):
    """Pop-up with one button per palette. Falls back to the terminal."""
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception:
        for i, c in enumerate(CHOICES, 1):
            print(f"{i:2}. {c}")
        pick = input("Choose a number (Enter = auto): ").strip()
        return CHOICES[int(pick) - 1] if pick.isdigit() and 0 < int(pick) <= len(CHOICES) else "auto"
    root.title("Choose a palette")
    root.attributes("-topmost", True)
    picked = tk.StringVar(master=root, value="auto")
    tk.Label(root, text=f"Suggested preset for this video: {suggested}").pack(padx=30, pady=10)
    for name in CHOICES + ["all"]:
        row = tk.Frame(root)
        row.pack(fill="x", padx=30)
        tk.Radiobutton(row, text=name, value=name, variable=picked).pack(side="left")
        for r, g, b in PALETTES.get(name, []):  # colour swatches
            tk.Frame(row, width=16, height=16, bg=f"#{r:02x}{g:02x}{b:02x}").pack(side="right")
    started = []
    tk.Button(root, text="Convert", command=lambda: (started.append(1), root.quit())).pack(pady=12)
    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.mainloop()
    name = picked.get()
    root.destroy()
    if not started:
        raise SystemExit("No palette chosen.")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("-p", "--palette", choices=CHOICES + ["all"])
    ap.add_argument("-o", "--output")
    ap.add_argument("--block", type=int, help="pixel block size (default: automatic)")
    ap.add_argument("--colors", type=int, default=16, help="colours for -p video")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--text-box", action="append", default=[], help="x,y,w,h")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    if not args.input:
        args.input = ask_for_video()
    elif video_problem(args.input):
        raise SystemExit("Rejected: " + video_problem(args.input))
    if not args.output:  # save next to the chosen video
        args.output = os.path.splitext(args.input)[0] + "_pixel.mp4"
    print("Video:", args.input)

    frames = sample_frames(args.input)
    stats = analyse(frames)
    h, w = frames[0].shape[:2]
    extra = [tuple(map(int, t.split(","))) for t in args.text_box]
    style_for = lambda n: make_style(n, stats, w, h, args.block, args.colors)

    if args.preview:
        tiles = []
        for name in CHOICES[1:]:
            img = render(frames[len(frames) // 2], style_for(name), {}, not args.no_text, extra)
            img = cv2.resize(img, (360, 360 * h // w), interpolation=cv2.INTER_AREA)
            cv2.putText(img, name, (8, 24), 0, 0.8, (0, 0, 0), 4)
            cv2.putText(img, name, (8, 24), 0, 0.8, (255, 255, 255), 1)
            tiles.append(img)
        cv2.imwrite("preview.png", np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3, 6)]))
        print(f"Saved preview.png. Suggested preset: {best_preset(stats)}")
        return

    name = args.palette or ask_for_palette(best_preset(stats))

    stem, ext = os.path.splitext(args.output)
    for n in (CHOICES[1:] if name == "all" else [name]):
        out_path = f"{stem}_{n}{ext}" if name == "all" else args.output
        if os.path.abspath(out_path) == os.path.abspath(args.input):
            raise SystemExit("Output must differ from input.")
        convert(args.input, out_path, style_for(n), not args.no_text, extra)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code:
            print(e.code)
    except Exception:
        traceback.print_exc()
    finally:  # keep the exe's window open so messages can be read
        if getattr(sys, "frozen", False) and len(sys.argv) == 1:
            input("Press Enter to close...")
