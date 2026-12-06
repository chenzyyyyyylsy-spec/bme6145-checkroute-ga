# CheckRoute-GA

**Automated pathway and appointment-template design for health-check centres, using a genetic algorithm.**

BME6145 *Applied Artificial Intelligence in Biomedical and Healthcare Applications* — project report.
Author: Chen Ziyan (60936518).

**Submission format (course spec, LN01 slide 5): 10 slides + a 1-minute demo video, 20 %.**
The submitted deck is `BME6145-Project-60936518.pptx`; the 19-slide extended version is
kept as a backup/appendix and must not be uploaded instead.

---

## What it does

A health-check centre forces every patient through a fixed sequence of up to 12 rooms. Two decisions are
usually made by experience: the **order of the rooms** (the pathway) and the **appointment times**
(the booking template). CheckRoute-GA optimises both at once:

| Part of the chromosome | Genes | Meaning |
| --- | --- | --- |
| `route` | permutation of 12 rooms | the pathway every patient walks |
| `slots` | 24 real values (minutes) | appointment time of every patient |

Objective, in minutes of clinic time:

```
J = total walking + total waiting + makespan
fitness = 1 / (1 + J)
```

The decoder is a list-scheduling simulation: patients are taken in appointment order, each walks the
pathway, skips the rooms outside their package, and starts a visit when both the patient and the room are
free. That decoder is the single source of truth for every number in the report.

## Results (reproducible)

| Strategy | Pathway | Slots | Walk | Wait | Makespan | J | vs current |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current practice | department order | 8-min grid | 14.3 | 942 | 303 | 1 259 | — |
| 12-min rule | department order | 12-min grid | 14.3 | 438 | 353 | 805 | −36 % |
| route-only | GA | 8-min grid | 18.1 | 522 | 303 | 843 | −33 % |
| slots-only | department order | GA | 14.3 | 294 | 368 | 676 | −46 % |
| **combined** | **GA** | **GA** | **14.8** | **0** | **338** | **353** | **−72 %** |

* Waiting per patient: **39.3 min → ≈ 0 min**; time in clinic: **88.8 → 49.6 min** (−44 %).
* 941 patient-minutes (≈ 15.7 h) saved per 24-patient session, with no extra room or staff.
* 8 independent seeds: J = 369.5 ± 5.3; random search with the same budget: J = 535.
* Validation (6-room homework instance): GA reaches the exhaustive optimum 105 (department order 145).

## Requirements

* Python 3.8+
* Pillow (only for the figures)

## Run

```bash
python3 checkroute_ga.py --demo
```

This prints every table used in the report and writes:

```
figs/convergence.png      best-cost curve of the GA vs current practice
figs/metrics.png          walking / waiting / makespan per strategy
figs/gantt.png            room occupancy of the optimised session
figs/route_map.png        floor plan, department order vs GA pathway
figs/slots.png            current 8-min grid vs GA appointment template
figs/sensitivity.png      mutation-rate sweep
figs/validation.png       6-room case: GA vs hand-made plans vs optimum
figs/convergence_6room.png
results.json              all numbers (KPIs, schedules, seeds, sensitivity)
```

Deterministic: all random seeds are fixed, so the numbers above are reproducible on any machine.

## Files

```
checkroute_ga.py                             the model, the GA, the experiments and the figures
BME6145-Project-60936518.pptx                SUBMIT THIS — 10 slides, speaker notes on every slide
BME6145-Project-Speaker-Script.docx          1-min video script (word for word), 3-min live version, Q&A
BME6145-Project-CheckRoute-GA-Extended.pptx  19-slide detailed version (backup, do not submit)
build_deck.py / build_deck10.py              deck generators (19 and 10 slides)
build_script10.py                            speaker-script generator
figs/                                        all figures used in the deck
results.json                                 machine-readable results
```

## Submission checklist (course spec)

| Requirement (LN01 slide 5) | Deliverable | Status |
| --- | --- | --- |
| Final report in PPTX, **10 slides** | `BME6145-Project-60936518.pptx` (exactly 10) | done |
| **Demo video, 1 minute** | `BME6145-Project-Speaker-Script.docx` §A — 130-word script, timed to 0:55 | record + upload |
| YouTube link on the **last** slide | slide 10, placeholder | fill in |
| Code link on the last slide | slide 10, placeholder | fill in |
| Sections: background, literature, design, theory, results, conclusion | slides 2–10 | done |

The video is marked on presentation skill (2.5 %), time control (2.5 %), English speaking (2.5 %) and
logical presentation (2.5 %), so keep it **under 60 s** and follow the slide order in the script.

## Model parameters

| Parameter | Value |
| --- | --- |
| Rooms / service times | 12 rooms, 3–12 min |
| Patients / packages | 24 (8 Basic, 8 Standard, 8 Premium) |
| Walking speed | 1.2 m/s (72 m/min) |
| Population / generations | 60 / 220 |
| Selection | tournament, k = 3 |
| Crossover | OX on the pathway, uniform on slots, p = 0.90 |
| Mutation | swap (p = 0.30) · Gaussian σ = 6 min on slots (p = 0.45) |
| Elitism | 2 |

## Photo credits

The three photographs on slides 2, 5 and 9 are from Wikimedia Commons and are reused under their
licences; a credit line is printed under each image on the slide.

| Slide | Subject | Source | Licence |
| --- | --- | --- | --- |
| 2 | Hospital reception desk | Wikimedia Commons (user W.carter) | CC0 |
| 5 | Examination room | Wikimedia Commons (user Shixart1985) | CC BY 2.0 |
| 9 | Clinic waiting room | Wikimedia Commons (user Hkeely) | CC BY 4.0 |

Cropped copies live in `figs/photo_*.jpg`; originals in `photos/`.

## Limitations

Service times are deterministic, so the zero-wait plan is optimistic; a real clinic needs a buffer for
variability. The instance is synthetic and only process KPIs are measured. The next step is a stochastic
decoder (empirical service-time distributions, expected-cost fitness) and a pilot on real appointment logs.

## References

1. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems.* University of Michigan Press.
2. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning.* Addison-Wesley.
3. Davis, L. (1985). Applying adaptive algorithms to epistatic domains. *Proc. IJCAI-85*, 162–164.
4. Larrañaga, P. et al. (1999). Genetic algorithms for the travelling salesman problem. *Artificial Intelligence Review*, 13(2), 129–170.
5. Cayirli, T., & Veral, E. (2003). Outpatient scheduling in health care. *Production and Operations Management*, 12(4), 519–549.
6. Gupta, D., & Denton, B. (2008). Appointment scheduling in health care. *IIE Transactions*, 40(9), 800–819.
7. Aickelin, U., & Dowsland, K. A. (2000). Exploiting problem structure in a genetic algorithm approach to a nurse rostering problem. *Journal of Scheduling*, 3(3), 139–153.
