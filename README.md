# Pixel Studio

Pixel Studio converts videos into stylized pixel art with automatic palette matching, anti-flicker rendering, sharp text preservation, and audio retention.

## Install

1. Download the latest **Pixel Studio** installer from **Releases**.
2. Run the installer and choose your destination folder.
3. Launch **Pixel Studio** from your installed location or Start Menu shortcut.

No Python installation or `pip` dependency setup is required—the runtime, libraries, and FFmpeg support are bundled with the installer.

## Features

* **Palette & Style Modes:**
  * `auto` — Automatically picks the best matching preset for your video.
  * `video` — Generates a custom color palette directly from the video using K-means clustering.
  * `original` — Pixelates the video while keeping its original colors.
  * Built-in presets: `blue`, `purple`, `amber`, `emerald`, `crimson`, `cyberpunk`, `monochrome`.
  * `all` — Renders one output video for every palette.
* **Adaptive Pixel Sizing & Sharpening:** Automatically scales block size from edge density and adjusts sharpening based on video softness, with manual overrides available.
* **Anti-Flicker Rendering:** Reuses unchanged pixel blocks across frames so static backgrounds stay steadier.
* **Text & Caption Preservation:** Detects high-contrast text regions automatically and redraws them at full resolution for readability (or use `--text-box` to force specific regions / `--no-text` to disable).
* **Preview Grid:** Generates a side-by-side `preview.png` comparing palettes on a single sampled frame.
* **Audio-Preserving Output:** Uses `ffmpeg` to encode H.264/AAC MP4 output and retain original audio.

## How to Use

### Interactive Mode (Easiest)
Launch **Pixel Studio** (`PixelStudio.exe`) with no arguments to pick a video file and choose a palette from the dialog (with a terminal fallback). The output is saved next to your input file as `<name>_pixel.mp4`.

### Command-Line Usage
Run `PixelStudio.exe` from Command Prompt or PowerShell in your install folder (or using its full path):

```text
PixelStudio.exe                                   # choose a video, then menu
PixelStudio.exe in.mp4 -p auto                    # best preset for this video
PixelStudio.exe in.mp4 -p video --colors 16       # colours taken from the video
PixelStudio.exe in.mp4 -p all                     # one output per palette
PixelStudio.exe in.mp4 --preview                  # compare palettes on one image
PixelStudio.exe in.mp4 --text-box 0,800,1080,200  # force a sharp area (x,y,w,h)
PixelStudio.exe in.mp4 -o out.mp4 --no-text       # custom output without text protection
```

### CLI Options

| Flag | Description |
| :--- | :--- |
| `input` | Path to the input video (optional; opens a picker if omitted). |
| `-p`, `--palette` | `auto`, `video`, `original`, `blue`, `purple`, `amber`, `emerald`, `crimson`, `cyberpunk`, `monochrome`, or `all`. |
| `-o`, `--output` | Output video path (default: `<input>_pixel.mp4`). |
| `--block` | Pixel block size in pixels (default: automatic). |
| `--colors` | Number of colors when using `-p video` (default: `16`). |
| `--no-text` | Disable automatic text/caption preservation. |
| `--text-box` | Force a sharp area using `x,y,w,h` (repeatable). |
| `--preview` | Save a `preview.png` comparison grid. |

## How It's Built

* **Core App:** Written in Python using **OpenCV** (`cv2`) and **NumPy** for frame sampling, LAB color matching, edge/text heuristics, and pixel rendering, with **Tkinter** for file/palette dialogs.
* **Media Encoding:** Uses **FFmpeg** (with `imageio-ffmpeg` fallback) for H.264 video and AAC audio muxing.
* **Packaging & Distribution:** Compiled into a standalone Windows executable (`PixelStudio.exe`) using **PyInstaller** and packaged with **Inno Setup** so users can install it to any folder without extra setup.

## Supported Formats

`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`, `.wmv`, `.flv`, `.mpg`, `.mpeg`, `.3gp`, `.ts`, `.gif`

## Notes

* Because the Windows installer is unsigned, **Windows SmartScreen** may show a warning the first time you run it. Click **More info → Run anyway** to proceed.