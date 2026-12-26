# AirForge ✨

Draw in the air with your hands and watch it turn into glowing 3D holograms.
Built with Python, OpenCV and MediaPipe.

## Features
- Draw with a pinch, with depth as your hand moves nearer or farther
- Move, resize, rotate, throw and clone shapes with your hands
- Physics: gravity, hooking shapes into chains, ropes and pins
- Powers: magnet, repel, black hole, laser finger, lightning
- Offline voice commands
- Hologram display with target lock

## Setup (Windows, Python 3.12)
```
py -3.12 -m pip install -r requirements.txt
py -3.12 Drawing.py
```
The hand-tracking and voice models download automatically on the first run.

At the top of `Drawing.py`, set `CAMERA` (usually 0 for a webcam), `MIC` (`None` for the default mic)
and, only if you stream from a phone, `PHONE_URL`.

## Controls
| Action | How |
|---|---|
| Draw | Pinch in empty space |
| Move / throw | Pinch a shape, let go while moving |
| Resize and rotate | Pinch one shape with both hands |
| Clone | Two fingers on a shape |
| Laser | Point your index finger |
| Delete | Drop on the BIN |

**Voice:** circle, square, triangle, star, heart, line, cube, pyramid, sphere, rain, clear, undo,
black hole, lightning, explode. Add "on" or "off" to magnet, repel, gravity, spin, solid, rope or hologram.

**Keys:** H shows help, Q quits.

## Credits
Made by Kartavya, with help from Claude (AI) for the code.
