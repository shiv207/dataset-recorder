# Axiom

This project runs from the parent repository root. Use the local training Python and the existing Isaac launcher in separate processes. No commands here open the Dobot serial port. [Measured results](TRAINING_PROGRESS.md)

## Replay the exported model

```powershell
$python = '.\.axiom-cache\train\Scripts\python.exe'
& $python -m axiom.deploy --wam --dry-run --device cuda --checkpoint projects/Axiom/models/local/wam.pt --episode dataset/yellow-on-red/episode_0004
& $python -m unittest projects.Axiom.test_wam -q
& $python -m projects.Axiom.measure real --dry-run
& $python -m projects.Axiom.benchmark
& $python -m projects.Axiom.rollout real --seed 7110000 --n 10 --fault
& $python -m projects.Axiom.rollout real --seed 7110000 --n 10 --fault --budget 120
```

The hardware replay checks API compatibility with a recorded initial observation. The WAM policy assumes a stationary pickup, a calibrated overhead view, fixed table height and one of the trained colour requests. Hardware camera extrinsics, clearance and dynamics remain unverified. A null guard means no calibrated hardware limits were supplied. Never use these replay outputs as physical commands.

## Rebuild

Keep the original folders when reproducing in a clean workspace. The manifest references the existing mesh-v1, paired-v1, pick-v2 and prototype-two episodes and real dataset. The simulator uses the existing Magician mesh-v1 asset. The first synthetic training used only retry-0. The correction and baseline runs used both retry folders. Skip the first collection and audit on an already populated workspace. Training resumes only with the same run arguments and manifest. Use new run names when changing the manifest or model.

```powershell
.\scripts\isaac.cmd projects.Axiom.collect --count 12
& $python -m projects.Axiom.audit
& $python -m projects.Axiom.train smoke --tiny --epochs 80
& $python -m projects.Axiom.train synthetic --epochs 14
.\scripts\isaac.cmd projects.Axiom.collect --round 1 --count 8
& $python -m projects.Axiom.audit
& $python -m projects.Axiom.train corrected --init synthetic --epochs 4
& $python -m projects.Axiom.train real --init corrected --real --epochs 3
& $python -m projects.Axiom.events real
& $python -m projects.Axiom.export real --dry-run
& $python -m projects.Axiom.train action --baseline --epochs 14
& $python -m projects.Axiom.train action_corrected --init action --baseline --epochs 4
& $python -m projects.Axiom.train control --init action_corrected --baseline --real --epochs 3
& $python -m projects.Axiom.measure control --dry-run
& $python -m projects.Axiom.height
& $python -m projects.Axiom.rollout refined --seed 7310000 --objects 2 --domain test --n 100
& $python -m projects.Axiom.height --local
& $python -m projects.Axiom.export local --dry-run
& $python -m projects.Axiom.measure local --dry-run
& $python -m projects.Axiom.rollout local --seed 7420000 --n 100
& $python -m projects.Axiom.rollout local --seed 7450000 --n 10 --fault --budget 120
& $python -m projects.Axiom.rollout local --seed 7440000 --objects 3 --domain workshop --n 20 --rephrase
& $python -m projects.Axiom.rollout local --seed 7460000 --objects 2 --domain test --n 100
& $python -m projects.Axiom.report
```

Training checkpoints include optimizer, cosine schedule, CUDA RNG state, vocabulary, dataset version, split seeds and metrics. The small exported file contains inference weights only. Episode caches and simulation reports are local. A matching completed rollout is reused. Change the seed range when starting a new benchmark after code changes.

## Scope of the model

The model maps the initial 96-pixel RGB view and text to a spatial foreground distribution and contact height. Seven wave blocks use zero-padded grouped FFT kernels. The timed action head reads the spatial estimate, visual features, current pose and joints, previous command and suction state. Training gradually replaces ground-truth goals with differentiable predictions. Execution uses only the predicted goal. A shared feedback controller corrects lateral drift near that goal and bounds descent and initial lifting. The first action of each eight-command chunk is executed.

The recurrent world model starts from the field features, proprioception and a pooled 8 by 8 RGB observation. It consumes proposed actions in time order. It predicts encoded future observations, integrated pose changes, coarse RGB differences, episode success and attachment. Future observation targets are detached. Pose and RGB reconstruction anchor the latent space and a variance floor discourages collapse. The training loss combines motion, suction, world and outcome losses with localization and recovery supervision. The action comparison disables world and outcome losses and skips the recurrent forecast at inference. Its untrained outcome outputs are ignored.

The simulator refreshes RGB every eight steps and proprioception every step. It retains the initial visual target. The WAM compares predicted vertical progress with measured motion to detect a stalled approach. It can invoke one learned retreat and retry. The short-seal stress test places a simulated travel stop 15 mm above the surface through two suction ticks. The plant alone knows the stop and true object position. A lift must exceed or equal 49 mm while attached for three consecutive ticks.

The optional hardware event adapter is stored separately in models/real/events.pt. It uses the last synchronized observation before an accepted queued move, then measures the effect roughly 400 ms later while that move is still current. It does not generate servo targets or feed the simulation controller.

The height variants require the local transfer-v3 reset bank. These are 393 calibrated three-block images with three instruction targets per layout, generated by the previous Isaac project. Thirty layouts with seeds divisible by 13 are reserved for validation. The base weights come only from this WAM run. The local version restricts spatial averaging to a radius of 0.245 in normalized image coordinates about the peak of the smoothed text-conditioned map. It ramps the upward step cap after the first two suction ticks. The two versions have different scene seeds and control settings. Do not interpret the difference as a pure model ablation.
