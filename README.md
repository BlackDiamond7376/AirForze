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

## Hand controls
| Do this | What happens |
|---|---|
| Pinch in empty space | Draw in 3D (move your hand nearer or farther for depth) |
| Pinch a shape | Grab and move it |
| Pinch one shape with both hands | Resize and rotate |
| Let go while moving | Throw |
| Drop or draw a shape across a higher one | Hook and hang |
| Drop a shape on the BIN | Delete |
| Two fingers on a shape | Clone |
| Index finger only | Laser that cuts shapes and ropes |
| Pinch a colour circle | Change colour |
| Open hand, with magnet or repel on | Pull or push shapes |
| Fist, with magnet on (one hand) | Blast shapes away |

In rope mode, pinch a shape and drag to another shape, or to empty space to hang it from a nail.

## Voice commands
| Say | What happens |
|---|---|
| circle, square, triangle, star, heart, line | Add a shape |
| cube, pyramid, sphere | Add a 3D shape |
| rain | Drop a shower of circles |
| blue, pink, green, orange, red, white, rainbow | Choose a colour |
| bigger, smaller, pin, delete | Change the shape at your hand or a recent one |
| clear, undo, redo | Edit |
| black hole, lightning, explode, cut ropes | One-time powers |
| magnet / repel on or off | Force powers |
| gravity / zero gravity / slow motion on or off | Physics |
| rope / spin / solid / hologram on or off | Modes |
| spin slow, spin normal, spin fast | Spin speed |
| save photo, help, next camera, front view, close program | App |

## Keyboard
| Key | Action |
|---|---|
| O, 1 2 3 | Spin on/off, spin speed |
| G, V, T | Gravity, zero gravity, slow motion |
| M, E, B, U | Magnet, repel, black hole, lightning |
| R, X, F | Rope mode, cut ropes, pin |
| A, D | Hologram, solid |
| [ ] | Brush size |
| Z, Y, C | Undo, redo, clear |
| J L I K, 0 | Tilt view, reset view and depth |
| S, H, Q | Save photo, help, quit |
| N, P | Next camera, phone stream |

## Credits
Made by Kartavya, with help from Claude (AI) for the code.
