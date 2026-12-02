# NeuroVIST user manual

NeuroVIST is a stroke thrombectomy simulator that runs in your browser. You steer catheters through real patient anatomy on a simulated X-ray, and the app tells you what to do next at every step.

> **Simulator:** https://biglasagne.github.io/neurovist-thrombectomy-sim/
> **Web version of this manual** (search, dark mode, zoomable screenshots): https://biglasagne.github.io/neurovist-thrombectomy-sim/docs/

## Contents

**Start here**
1. [60-second quick start](#60-second-quick-start)
2. [The screen at a glance](#the-screen-at-a-glance)
3. [Your first case, step by step](#your-first-case-step-by-step)

**The basics**
4. [Choosing a case](#choosing-a-case)
5. [Devices and moving them](#devices-and-moving-them)
6. [Taking pictures](#taking-pictures)
7. [Two ways to remove a clot](#two-ways-to-remove-a-clot)
8. [Reading your results](#reading-your-results)

**Going further**
9. [The More panel](#the-more-panel)
10. [Emergencies](#emergencies)
11. [Exam mode](#exam-mode)
12. [Custom clots and your own scans](#custom-clots-and-your-own-scans)

**Reference**
13. [Keyboard and mouse](#keyboard-and-mouse)
14. [Glossary](#glossary)
15. [Troubleshooting](#troubleshooting)

---

## 60-second quick start

1. **Press Start case.** The simulator opens on the Cases screen with a beginner patient already selected.
2. **Follow the guidance bar.** The bar under the X-ray always shows the next step. When it has a green button, press it. When it says hold a key, hold that key.
3. **Learn five keys.** `1`–`5` pick a device, `W` pushes it forward, `S` pulls it back, `A` `D` steer the wire.

![Cases screen](../public/docs/screenshots/01-cases.png)

Prefer to watch first? Press **Watch demo** next to Start case. The simulator performs the whole procedure and explains each step. Press any control to take over.

## The screen at a glance

![Procedure screen](../public/docs/screenshots/03-procedure-start.png)

| Part | Where | What it is |
| :--- | :--- | :--- |
| Progress | Top, centre | The five phases of the procedure. The current one is ringed. |
| X-ray | Left | The live picture you work from, seen from the front. |
| 3D view | Right | The same arteries in 3D. Red is flowing, blue is blocked, the bright spot is the clot. |
| Guidance bar | Under the pictures | What to do now, and why. |
| Next-step button | Right end of the guidance bar | The one green button. It always does the next correct thing. |
| Devices | Dock, left | The five tools. The ringed one is the one you are moving. |
| Move | Dock, middle | Advance, retract and steer, plus how hard you are pushing. |
| Actions | Dock, right | Pictures (angiogram, roadmap, contrast) and treatment (balloon, suction, stent). |
| More | Top right | Everything else: views, imaging tools, training options, settings. |

The top bar also shows time, X-ray time and contrast used, a sound switch, **Help**, and **Finish**, which opens your results.

## Your first case, step by step

A thrombectomy has eight steps. The guidance bar walks you through them in order.

1. **Take the first angiogram.** Press **Run angiogram** or `X`. Contrast fills the arteries and stops where the clot is.
2. **Save a roadmap.** Press **Capture roadmap** or `R`. The arteries stay drawn on the live X-ray while you steer.
3. **Cross the clot with the wire.** The wire is device `4`. Hold `W` to push it through the clot. At forks, tap `A` or `D` to aim at the branch the guidance bar names.
4. **Follow with the microcatheter.** Press **Select the microcatheter** (`3`), then hold `W` until it has passed the clot.
5. **Bring the aspiration catheter to the clot.** Select it (`2`) and hold `W` until its tip reaches the near side of the clot.
6. **Grip the clot.** Press **Deploy stent** (`U`) and wait while it grips. For a suction-only plan the button is **Start suction** (`V`).
7. **Pull the clot out.** Press **Inflate balloon** (`B`), **Start suction** (`V`), then pull back slowly with `Shift`+`S`.
8. **Check the result.** **Deflate balloon** if it is still up, then **Run final angiogram** (`X`). Press **See results**.

![Roadmap with the Advance control highlighted](../public/docs/screenshots/05-roadmap.png)

When a step needs a held key, the matching control in the dock is highlighted instead of a button appearing.

![Pulling the clot out](../public/docs/screenshots/07-retrieve.png)

## Choosing a case

- **Real patient scans** are three anonymised head scans with a clot simulated in them. **Training anatomy** is four generated patients with easier or harder anatomy.
- Each card shows the blocked artery, the patient and a level: Beginner, Intermediate or Advanced.
- The **Briefing** explains the problem, the suggested plan and the anatomy in plain words.
- **Guided** gives you the guidance bar. **Exam** turns the hints off and scores you.
- **Watch demo** plays the whole procedure for you.

## Devices and moving them

| Key | Device | What it is for |
| :--- | :--- | :--- |
| `1` | Balloon guide | The large outer tube in the neck. Its balloon pauses blood flow while you pull the clot out. |
| `2` | Aspiration | A suction tube you bring right up to the clot. |
| `3` | Microcatheter | A thin tube that follows the wire through the clot and delivers the stent. |
| `4` | Wire | The steerable guide wire. It goes first and everything else follows it. |
| `5` | Stent retriever | A mesh that opens inside the clot, grips it and pulls it out. |

- **Advance** with `W` or `↑`, **retract** with `S` or `↓`. Hold the key; let go to stop.
- Hold `Shift` as well for **fine control**. Use it near forks and when pulling a gripped clot.
- **Steer** with `A` and `D`, or drag the dial.
- The X-ray switches on by itself whenever you move something.
- **Force**: grey is normal, amber means ease off, red means the device is buckling. Pull back a little.

## Taking pictures

- **Angiogram** (`X`): injects contrast and records a clean picture of the arteries.
- **Roadmap** (`R`): keeps the artery outline on the live X-ray.
- **Contrast puff** (`C`, hold): briefly lights up the arteries around the tip.
- **Replay**: play back the last angiogram, step through frames, show a colour flow map, or use a frame as the roadmap.
- Drag the X-ray to tilt the X-ray arm. **Reset view** appears if you move away from the recommended angle.

## Two ways to remove a clot

**Stent retriever plus suction**
1. Microcatheter past the clot (`3`, `W`).
2. Aspiration catheter up to the clot (`2`, `W`).
3. Deploy the stent (`U`) and wait for it to grip.
4. Inflate the balloon (`B`), start suction (`V`).
5. Select the stent (`5`) and pull back slowly (`Shift`+`S`).

For a tough clot, **Firm grip** (`Shift`+`U`) opens the stent wider.

**Suction only**
1. Aspiration catheter up to the clot (`2`, `W`).
2. Turn its angled tip toward the clot with `A` `D`.
3. Start suction (`V`) and wait for "Clot captured".
4. Inflate the balloon (`B`) and pull back slowly.

If the dock says "Clot stuck", switch to **Pulsed** suction (`Shift`+`V`).

Three habits: balloon up before you pull, suction on while you pull, pull slowly.

## Reading your results

![Results](../public/docs/screenshots/09-results.png)

- **The verdict** comes first in plain words, with the mTICI score (0 still blocked, 3 fully reopened; 2b or better is a success).
- **Score** out of 100 with a grade.
- **Next time**: one thing to do differently.
- **Five numbers**: attempts, total time, X-ray time, contrast, peak force.
- **Details**: Benchmarks, What happened, Force trace, Skin dose.
- **Export**: copy a summary, save a printable report, download the data, or open a CT check for bleeding.

## The More panel

Open it with **More** in the top bar, or `M`.

![More panel](../public/docs/screenshots/10-more-view.png)

- **View**: screen layout (X-ray + 3D, two X-rays, two X-rays + 3D), X-ray angle presets and sliders, zoom, narrowing the beam, overlays.
- **Imaging**: replay, contrast settings, angiogram clean-up, 3D spin to find the best angle, CT check for bleeding, skin dose.
- **Training**: Guided or Exam, Watch demo (`P`), the eight-step checklist, practise an emergency, restart case.
- **Settings**: sound, precision controls, shortcuts, this manual, USB training rig.

## Emergencies

The guidance bar turns into an alert and its button becomes the rescue.

![Puncture alert](../public/docs/screenshots/15-emergency.png)

| What happened | What to do |
| :--- | :--- |
| Artery puncture | Inflate the balloon (`B`) and keep it up until the bleed seals, then run the CT check. |
| Artery spasm | Press **Give verapamil** and wait. |
| Catheter caught on a bend | Switch to the microcatheter and lead with it. |
| Clot stuck at the catheter tip | Switch to pulsed suction (`Shift`+`V`). |
| Too much force | Pull back a little with `S`. |

Rehearse these with **More → Training → Practise an emergency**.

## Exam mode

- Choose **Exam** on the Cases screen, or switch in More → Training.
- No step guidance, no progress display, no 3D view; two X-rays like a real suite. Alerts still appear.
- Press **Finish** when you are done.

![Exam mode](../public/docs/screenshots/16-exam-mode.png)

## Custom clots and your own scans

On the Cases screen, switch from **Briefing** to **Scan & clot setup**.

![Scan and clot setup](../public/docs/screenshots/02-scan-and-clot-setup.png)

- **Move the clot**: click any artery in a scan plane or in the 3D view.
- **Clot**: length, and soft, mixed or firm.
- **Scan display**: brightness presets, thick slab, vessel overlay.
- **Vessel detection (advanced)**: adjust and re-detect.
- **Import a scan…**: load a DICOM series, NIfTI file or angiography image. Imports stay in your browser and are forgotten on reload.

## Keyboard and mouse

| Key | Does |
| :--- | :--- |
| `1`–`5` | Select a device |
| `W` / `↑`, `S` / `↓` | Advance, retract (hold) |
| `Shift` | Fine control |
| `A` `D` / `←` `→` | Steer |
| `X` | Angiogram |
| `R` | Roadmap on or off |
| `C` | Contrast puff (hold) |
| `Space` | Manual X-ray (hold) |
| `B` | Balloon up or down |
| `V`, `Shift`+`V` | Suction, pulsed suction |
| `U`, `Shift`+`U` | Deploy or resheath stent, firm grip |
| `P` | Start or stop the demo |
| `M` | More |
| `?` / `H` | Controls |
| `Esc` | Close whatever is open |

Mouse on the X-ray: drag tilts the X-ray arm, `Shift`+drag moves the table, scroll zooms, double-click recentres. On the 3D view: drag rotates, scroll zooms.

## Glossary

| Term | Meaning |
| :--- | :--- |
| Thrombectomy | Removing a blood clot from an artery with catheters. |
| Angiogram (DSA) | An X-ray recording made while contrast flows through the arteries. |
| Roadmap | The artery outline from an angiogram, kept on the live X-ray. |
| Contrast | Iodine dye that makes blood visible on X-ray. |
| mTICI | The 0–3 score for how well flow was restored. 2b or higher is success. |
| First pass | Reopening the artery on the first attempt. |
| Balloon guide (BGC) | The outer catheter in the neck; its balloon pauses flow. |
| Suction (aspiration, ADAPT) | Removing the clot by suction through a catheter touching it. |
| Pulsed suction | Suction that cycles to work a firm clot loose. |
| Stent retriever | A mesh that grips the clot and is pulled out with it. |
| Firm grip | Pushing while deploying the stent so it opens wider (push-and-fluff). |
| NIHSS | Stroke severity from 0 to 42. Higher is worse. |
| LAO / RAO, cranial / caudal | Directions the X-ray arm is tilted. |
| Vasospasm | An artery clamping down after irritation. Treated with verapamil. |
| Perforation | A device puncturing the artery wall. |

## Troubleshooting

- **I do not know what to do next.** Read the guidance bar. Press its green button, or use the highlighted control in the dock.
- **The device will not go forward.** Check which device is ringed. Advance the wire first. If the force bar is amber or red, pull back and re-steer.
- **The wire goes into the wrong branch.** Pull back below the fork, tap `A` or `D` until the hint says aligned, then advance with `Shift`+`W`.
- **The angiogram shows nothing beyond a point.** That is the clot.
- **Shortcuts stopped working.** Click once on the X-ray or the dock.
- **The clot broke up.** Pull more slowly, wait for the stent to grip, balloon up and suction on first.
- **Start over.** More → Training → Restart case, or Finish → Try again.
- **Black or slow screen.** Use a recent desktop browser with WebGL2 and hardware acceleration.

---

NeuroVIST is a training aid. It is not a medical device and must not be used to plan or guide treatment of real patients. Real scans: TopCoW 2024, University Hospital Zurich, CC BY-NC-SA 4.0.
