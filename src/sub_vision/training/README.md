# Training the networks

One YOLO26s pose network for both cameras and every label of
[`detection.py`](../sub_vision/sub_vision/detection.py), trained on made-up pictures and a few
hundred real ones, is meant to replace the networks of 2026. **Nobody has trained it yet**: that
takes a computer with a GPU and footage from our own cameras. These scripts make the pictures, look
over the labels, train, export and, above all, say whether the result is better *for a mission*
before it gets wet.

This is not a ROS package. The scripts share nothing but the folders that [`dataset.py`](dataset.py)
describes, which are Ultralytics' own, so remora or any other tool can take the place of one of them
or call it. No footage and no weights belong in here.

| script | what it does | runs in |
| --- | --- | --- |
| `from_bag.py` | takes pictures out of the vehicle's recordings, to be labelled | `pixi shell` |
| `check.py` | prepares a set for labelling, and finds what is wrong with its labels | `pixi shell` |
| `synth.py` | makes pictures of whole courses with their labels, and drives up to props | `pixi shell` |
| `train.py` | trains, on a computer with a GPU | `uv run` |
| `export.py` | makes the vehicle's ONNX files, checks them, writes their `models.yaml` entry | `uv run` |
| `evaluate.py` | compares networks on any of these sets | `pixi shell` |

## From a folder of footage to the vehicle

The scripts for `pixi shell` need this repository, [built once](../../../README.md). Those for
`uv run` need [uv](https://docs.astral.sh/uv/) and nothing else: on another computer, Linux or
Windows, a checkout and a copy of the sets will do. To train, it needs an NVIDIA GPU newer than the
GTX 10 series and a driver from 580 on: the CUDA 13 that comes with PyTorch has dropped older ones.
On Linux the first time fetches 3 GB.

**1. Pictures.** A *set* is a folder; in its `images` is a folder for each *session*, a visit to a
pool. From the vehicle's recordings, which is best, as they say where the camera was.
`pixi run bags fetch` copies the last run into the folder `bags`, and says what it is called:

```bash
pixi shell
cd src/sub_vision/training
python from_bag.py ../../../bags/2027-03-14-10-20-11-gate-SEARCH sets/march
```

From a video, or a folder of pictures, into the same set or another:

```bash
mkdir -p sets/march/images/diver-1
ffmpeg -i dive.mp4 -vf fps=1 -q:v 2 sets/march/images/diver-1/%05d.jpg
python check.py sets/march      # writes data.yaml, if there is none
```

**2. Labels.** With remora, or any tool that writes Ultralytics' pose labels. `sets/march/data.yaml`
has the classes and each one's corners, in the order that they must have. The labels of
`images/diver-1/00001.jpg` go into `labels/diver-1/00001.txt`; pictures without such a file do not
count. What to label is [below](#labelling).

**3. A look at them.** Corners in a wrong order teach a network nonsense, and nothing complains:

```bash
python check.py sets/march --sheet look.jpg --flat flat.jpg
```

It names what cannot be right. The rest is for you to see: in `flat.jpg` everything that has four
corners must stand upright.

**4. Training.** Synthetic pictures first, once; then, on the computer with the GPU, in a terminal
of its own (not in a `pixi shell`, which lends uv its packages):

```bash
python synth.py sets/synthetic --worlds 200 --views 40 --jobs 4    # 8000 pictures
uv run train.py --name all_27a --synthetic sets/synthetic --real sets/march sets/april --hold-out "april/*"
```

`april` is only tested on. Hold out a session, not some pictures: neighbours in a video are the same
picture. Stopped, it goes on where it was with the same line. If the GPU runs out of memory, add
`--set batch=8`.

**If another tool trains on these sets, give it wide pictures.** The vehicle fits every picture into
960 x 544, but Ultralytics makes its longer side 960: the down camera's, which are squarer, are then
learnt 1.4 times larger than the vehicle sees them, and nothing in the training's own figures shows
it. `train.py` puts grey on both sides of those first; its copies are in `runs/<name>/fitted`.

**5. Files for the vehicle**, on either computer (only `best.pt` has to be copied), and in the
`pixi shell` from which score on to believe each label:

```bash
uv run export.py runs/all_27a/best.pt --pictures sets/april --out ../../../weights --name all_27a
python evaluate.py sets/april --networks ../../../weights/all_27a.yaml --lowest 0.05 --believe ../../../weights/all_27a.yaml
```

**6. Is it better?** Beside the present networks, best on yet another session, as the scores were
just chosen on this one:

```bash
python evaluate.py sets/april --networks ../sub_vision/config/models.yaml ../../../weights/all_27a.yaml
```

Judge by real pictures only. The present networks are fetched by `pixi run fetch-weights`.

**7. Onto the vehicle.** If it wins, put the entry in `weights/all_27a.yaml` into
[`models.yaml`](../sub_vision/config/models.yaml), in place of the networks that it replaces. Then
either, at the pool, `pixi run deploy` from the laptop, which takes `weights/` along; or, for good,
a release with the file and its line in [`weights/manifest.toml`](../../../weights/manifest.toml).
On the vehicle, `ros2 run sub_vision benchmark` says how fast it is there, and whether
`all_27a.fp16.onnx` is faster; `evaluate.py` says whether that one is as good.

At an event the second stage alone will do, on 80 to 150 pictures from the first practice:

```bash
uv run train.py --name on_site --stages stage2 --model runs/all_27a/best.pt --synthetic sets/synthetic --real sets/practice
```

It learns from all of them, so it can be tested on synthetic pictures only, and what it says of
itself is about those. Compare it with `all_27a` on what the next dive brings before it takes over.

## The first day at the pool

In this order: what a run needs first and what is found least comes first. Record whole runs with
both cameras, on the vehicle and at its usual speed: `from_bag.py` then also knows where the camera
was, and `evaluate.py` how far away a prop would have been confirmed. Leave the cameras' settings as
they are in a run.

| film | to label | camera | from | how |
| --- | --- | --- | --- | --- |
| the gate from the front | 60 | front | 1 to 12 m | straight and from 30 and 60 degrees on both sides, at 0.5 and 1.5 m depth |
| the gate from behind | 30 | front | 1 to 8 m | the way home: it is blank, only its legs' colours tell the sides apart |
| the bins | 60 | down | 0.4 to 1.5 m above | at any heading, also with only a part in view; the last 10 from the front |
| the slalom | 60 | front | 0.7 to 8 m | along the rows and across; every pole that can be seen, white ones too |
| the torpedo board | 60 | front | 0.5 to 8 m | straight and to 60 degrees; the sheet, all openings and pictures |
| the octagon's pictures | 50 | front | 0.5 to 8 m | from inside, turning, as in a run, and on the way there |
| the path markers | 30 | both | 0.4 to 1.5 m above, 1 to 6 m ahead | 20 of them from above |
| the table | 40 | down | 0.3 to 1.2 m above | with its baskets and the objects, wherever they lie |
| nothing of ours | 60 | both | | walls with crosses, lamps, drains, lane lines, the surface from below, divers, another vehicle |

That makes 450 pictures. Neighbouring ones add little: choose them seconds apart, a third of each
row's from the farthest third of its range, and split them over three kinds of light: bright sun
with nets of light on the floor, shade or evening, and cloudy water if there is any. One day is one
session or two. **Four sessions, on different days if at all possible, are the least**, as one of
them, whole, is only ever tested on.

### Labelling

- A box goes around the printed art, not the white square it is on; around the ring of an opening;
  around all of a gate, crate or table that one sees. `detection.py` has it exactly.
- Corners are named as the thing is meant to be looked at: a flame's upper left is beside its tip,
  however the bin is turned. A path, a crate and a table look the same turned round: their first two
  corners are those higher in the picture. All go round clockwise.
- A corner that is hidden or out of the picture gets visibility 0, and so do those that mean
  nothing: the panels' when the gate is seen from behind. Its outer corners are then named as seen
  from there. Where no corner can be told a box alone will do.
- Label everything that a person can make out, neighbouring courses' too, from 8 pixels on at a
  width of 960 (12 for pictures and openings). What is left out teaches the network not to see it.
- A picture that shows none of it needs a file of labels as well: an empty one.

## How long it takes

| step | time | how that is known |
| --- | --- | --- |
| filming | 1 to 2 h | a guess |
| `from_bag.py`, `check.py` | minutes | a guess |
| labelling 450 pictures | 7 to 15 h of work: an evening for four people | a guess, at 1 to 2 minutes each: time the first 20 |
| `synth.py`, 8000 pictures | 1.1 to 1.4 h in one process on a slow processor, less in several | measured: 1.6 to 2 pictures a second and process on an i5-8400T held at 0.8 GHz. Others should be faster |
| `train.py` | 1.5 million pictures in stage 1, up to 0.4 million in stage 2 | divide by what your GPU trains a second, which Ultralytics shows within a minute: at 100 a second it is 5 hours |
| `export.py` | 1 to 2 minutes | measured there with an untrained YOLO26s |
| `evaluate.py` | 0.3 to 0.6 s for each picture and network on that processor | measured there. A GPU should need milliseconds |
| onto the vehicle | minutes | a guess |

So: film in the morning, label in the evening, train overnight, dive with it the next day. The
labels are what takes time, so have as many people on them as there are laptops. At an event the
second stage alone sees 100 000 pictures if 100 of them are real: 17 minutes at 100 a second.

## What the released networks find

Things found at a score of 0.5 or more, of those labelled, in whole pictures, in December 2026.
(Where the vehicle expects a prop it also looks closer, which reaches farther.) **Real** are 312
things in 73 small pictures from videos of the 2026 finals, 207 to 640 pixels wide, labelled by
hand; most have another team's own boxes drawn on. The footage is other teams', so it is not in the
repository. The others are in 96 synthetic pictures of the full size, by range, from
`synth.py --worlds 24 --views 4 --seed 100`.

| network | label | real | under 3 m | 3 to 8 m | over 8 m |
| --- | --- | --- | --- | --- | --- |
| `gate_pose` | `gate` | 0/7 | 2/2 | 6/10 | 1/8 |
| `torp` | `opening` | 31/72 | 15/18 | 30/35 | - |
| `torp` | `torpedo_board` | 3/19 | 2/5 | 9/10 | 1/13 |
| `ffc_rs_26` | `opening` | 4/72 | 5/18 | 1/35 | - |
| `ffc_rs_26` | `fire`, `blood` | 0/34 | 4/11 | 1/21 | - |
| `ffc_rs_26` | `compass`, `sos`, `buoy`, `hammer_and_wrench` | 0/20 | 3/13 | 2/30 | 0/18 |
| `ffc_rs_26` | `red_pole` | 0/26 | 1/2 | 4/20 | 0/29 |
| `slalom_redpoles_osu` | `red_pole` | 0/26 | 2/2 | 5/20 | 0/29 |
| `slalom` | `red_pole`, `white_pole` | 0/57 | 0/6 | 1/55 | 0/73 |
| `torp_find` | `torpedo_board` | 1/19 | 2/5 | 7/10 | 0/13 |
| `path_marker` | `path` | 0/10 | 0/8 | 0/7 | 0/1 |
| `ffc_rs_26` | `fire`, `blood`, down | 1/16 | 3/29 | - | - |
| `bins_fire` | `fire`, down | 0/7 | 4/17 | - | - |
| `bins_blood` | `blood`, down | 0/9 | 3/12 | - | - |
| `gate` | `gate` | 0/7 | 0/2 | 0/10 | 0/8 |

`gate` also knows paths, torpedo boards and tables, and found none of them anywhere. No network
knows `fire_truck`, `ambulance`, `crate`, the four objects or the two baskets' pictures. In 20 real
front pictures without any prop, at 0.05 or more, `torp` still found 35 things and `gate` 31.

In 21 synthetic drives at half a metre a second, through sub_vision's own `Perception`, and beside
them what a network would reach that finds just what is labelled:

| confirmed by the released networks | from (median) | by the labels alone | from |
| --- | --- | --- | --- |
| 5 of 9 gates | 4.5 m | 9 of 9 | 4.4 m |
| 5 of 35 rows of the slalom | 3.2 m | 26 of 35 | 8.3 m |
| 3 of 12 torpedo boards | 7.8 m | 6 of 12 | 11 m |
| 1 of 7 octagons | 1.0 m | 6 of 8 | 6.9 m |
| 0 of 6 path markers | | 2 of 6 | 6.7 m |
| 1 of 8 bins, from above | 0.9 m | 10 of 11 | 1.0 m |
| 0 of 12 objects and baskets, from above | | 12 of 12 | 1.2 m |

Nothing was confirmed that is not there. In single pictures much is wrong all the same:
`slalom_redpoles_osu` takes the red halves of the gate's legs for poles, and `torp` takes drains in
the walls and the rings of the buoy and the compass for openings.

What follows from all this:

- **Only the openings of the torpedo board are proven in real water**: `torp` found 28 of 48 from
  1.5 to 3 m. Nearer than that they are too large for it.
- **The bins' pictures are not found from above**: 1 of 16 real ones, taken from 0.6 to 0.9 m above
  and large.
- For everything else the real pictures prove little either way: most are a sixth as wide as the
  front camera's, and drawn on. **How well the released networks do in footage of our own cameras is
  the first thing to measure**, on the first day at the pool: `python evaluate.py sets/march`.
- Until then a mission may count on nothing but the openings. In synthetic pictures the gate is
  found to about 8 m, but hardly any red pole beyond 3 m, no white one at all, and few of the
  pictures on the gate, the board and the octagon.
- The synthetic pictures are still easier than the real ones, most of all the down camera's. Their
  water, light and colours were matched to one pool on one day: compare how a network does on your
  own footage and on a synthetic set before you believe them. Only real sessions that were held out
  can prove a network.

## What a network should reach

A proposal to start from, for sessions that were held out, in the terms of `evaluate.py`'s tables:
90 % of the gates confirmed from 8 m, of the torpedo boards from 5 m and of the slalom's rows from 4
m; nothing confirmed in ten minutes without props; the gate's place within 0.10 m and 3 degrees in
90 % of the estimates at 4 m; the roles read right in every run.

## Good to know

- All these commands were run one after the other once, with a tiny network and a few dozen pictures.
  Not tried: a GPU, Windows, the settings above at their full length, a recording of the vehicle.
- `from_bag.py` puts one picture a second into `images`, to choose from for labelling, and the
  others of 5 a second into `between`. Nobody has to look at those: `evaluate.py` needs them to know
  when things would have been confirmed, and runs every network on each of them. Without a GPU that
  takes long: `--rate 2` makes fewer. It also notes where the pool's floor is, from the DVL.
- `evaluate.py` treats 10 or more pictures of a session that have a view as a drive, and follows it
  with sub_vision's own `Perception`. Where the props were need not be measured: it is what the
  labels of the whole drive come to. With `--labels` it also shows what a network without any fault
  would reach: the rest is sub_vision's or the labels'.
- It counts only what a mission looks for in that camera's pictures, and passes on at most 20 finds
  of a label in one, both as sub_vision does. In the real pictures the 20 changed no number.
- To have the roles and the board's layout checked in real sessions, write into the set's
  `sessions.json` what they were: `"facts": {"gate": {"left_panel": "SURVEY", "right_panel":
  "SEARCH"}, "torpedo_board": {"layout": "v2"}}`.
- `synth.py --sheet look.jpg --worlds 6 --views 4` draws some pictures with their labels. Look at
  them after every change.
- Draw the synthetic pictures again when the game file's geometry changes; `train.py` says so.
- The networks learn no thinner box than 16 pixels at a width of 960: a pole 8 m away is 3 pixels
  wide there. `train.py` and `check.py` widen labels that are thinner.
- The simulator's water is too clear: it is good for finding mistakes, not for judging a network.
- A model says what it was made of: the sets' digests, the commit, the geometry (`thalassic_*` in
  the ONNX file's metadata).
- Ultralytics' code is AGPL-3.0, and it says that this covers what is trained with it.
