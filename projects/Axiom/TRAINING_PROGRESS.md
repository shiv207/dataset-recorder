# Axiom WAM training

## Fresh export test, 12 December 2026

Cross-checking target colour against table palette showed that all eight red failures occurred on the reddish table (2/10 red pickups there versus 21/21 on other palettes). The other 15 requests on that table all succeeded. This is a post-hoc observation. A controlled test changing only table colour would help separate contrast effects from lighting, pose and block size.

The unchanged models/local/wam.pt was tested directly in Isaac Sim with 100 fresh two-block layouts from seed 7600000 and 20 rephrased three-block workshop requests from 7601000. The export hash matched dry-run.json. Independent checks of the logged heights and attachment states confirmed 89/100 and 19/20 lifts. Target identification was 120/120. There were no rejected actions or calibration failures. All eight retries failed. The two-block result is below the 95% target, and the earlier 96/100 did not repeat.

Two-block pickups by colour were red 23/31, green 17/20, blue 23/23 and yellow 26/26. Palette 3 accounted for eight failures in 25 requests. These descriptive counts cannot isolate the cause. The first three workshop attempts were captured without outcome selection. [Verified results](runs/export-results.json) and [208-frame video](runs/export-pickups.mp4). To check the reports again, run the training interpreter with `-m projects.Axiom.verify_export`. The simulator exited and the robot remained disarmed.

**Simulation candidate** [models/local/wam.pt](models/local/wam.pt). The checkpoint is a 5.11M parameter wave-field WAM. Run it with this project's service and camera preprocessing. The dry-run integration does not authorize physical operation. [Reproduction](README.md) and [verified metrics](models/local/results.json).

The final two-block evaluation starting at 7460000 identified 100/100 targets and verified 96/100 lifts. All four failures were near misses without attachment. Three attempts triggered the recovery branch and one recovered. Median localization error was 1.30 mm, median first decision 9.64 ms and median subsequent decision 3.15 ms. The report checker verified three consecutive attached steps at or above 49 mm for every reported success. All 26 tests passed. No simulator or training job remains active.

The next priority is three-block workshop reliability and independently calibrated hardware recordings. The 17/20 workshop result and 33 mm sparse hardware command error preclude recommending autonomous physical deployment.

## Evidence and data

The existing Windows package is named axiom. This separate project lives under projects/Axiom to avoid a case-insensitive path collision. All model files are local to this project. No VLA weights were imported. The existing recorder converters, spatial wave implementation, mesh twin, calibrated camera and Isaac expert were reused.

The RTX 5060 Laptop GPU reported 8,151 MiB total and 1,368 MiB occupied at inspection. PyTorch 2.11.0+cu130 completed CUDA matrix multiplication and native BF16 checks. The 5,109,313 parameter WAM used BF16, FP32 FFTs, AdamW, gradient accumulation over two minibatches and epoch checkpoints. Isaac and training ran sequentially.

The raw audit decoded 67,170 synthetic and 18,951 hardware RGB observations. The primary synthetic sets contained 1,200 successes and 64 failures. pick-v1 was excluded because its seeds overlap pick-v2. The backup and evaluation logs were excluded. Both requests for a paired layout share a split. Hardware splits group complete recorder episodes. Synthetic pose and command units are metres and radians. Hardware absolute targets are converted from mm and degrees, with wrapped yaw and binary commanded suction. Contact is unknown on hardware.

The recordings are all yellow-on-red teleoperation with uncalibrated camera intrinsics. Of 55 recordings, 29 are successes, 15 failures and 11 unlabeled. The validator found 4,769 timing gaps and 2,713 observations with camera and robot timestamps over 50 ms apart. The original absolute target was often many seconds old. The initial adaptation incorrectly treated those repeated queue entries as fresh motion. The corrected cache masks stale commands, limits fresh target deltas to the simulated step envelope, and retains 9,235 transitions with valid camera and robot timing. Only four fresh Cartesian commands survived this strict filter. This severely limits physical action supervision.

## Experiments

Isaac recorded 12 successful failed-seal and retry demonstrations, then eight more with a 15 mm off-centre approach after the first policy failed. The final synthetic bank contains 1,284 episodes and 68,734 frames. Failed approaches are excluded from positive action imitation. Phase labels, attachment and true object centres are training supervision or diagnostics only.

The first ten-episode fit produced 19.2 mm eight-step position error. Predicting integrated motion increments, aligning recurrent states with future encoded observations, anchoring to pooled RGB and pose targets and regularizing latent spread improved the second smoke run to 3.71 mm in 80 epochs. These are training-set figures. The full synthetic run completed 14 epochs with 1.04 mm validation position error at eight steps in the final epoch. The first adapted rollout scored 2/10 with three unsuccessful retries. Median predicted target error was 1.36 mm but six attempts missed by over 8 mm at suction. The revision adds a bounded Cartesian correction toward the image-derived target for both policies.

## Corrected model

Four additional synthetic epochs included the off-centre retries. Three subsequent epochs mixed hardware recordings with synthetic replay. Peak allocated PyTorch memory was 495 MiB in the correction run, excluding driver and simulator memory. The revised model completed a fresh 10/10 pilot. The trained checkpoint in models/real is still a simulation candidate. All action-only and WAM weights originated from local random initialization.

| Held-out Isaac requests | WAM | Action only |
| --- | ---: | ---: |
| Familiar lighting, 100 random single blocks | 100/100 | 100/100 |
| New lighting, backgrounds and two blocks | 17/20 | 16/20 |
| Median initial inference on singles | 9.41 ms | 8.36 ms |
| Median subsequent inference on singles | 3.10 ms | 2.02 ms |
| Peak inference allocation | 37 MiB | 37 MiB |

The action-only comparison ran 14 synthetic, four corrective and three mixed epochs. Its first 14 epochs already included the eight additional retry episodes, which became available after initial WAM training. The same feedback controller and seeds were used. The shifted-scene gain of one pickup is inconclusive. The paired bootstrap interval spans -10 to +20 percentage points. These tests use three familiar pickup instruction templates and randomized requests. Novel language and stacking were not validated.

In the travel-stop stress test, six of ten attempts completed within 100 ticks and nine of ten completed when repeated with 120 ticks on the same layouts. One attempt never actuated. All ten attempts triggered the retry branch. These were controlled faults, not a general recovery benchmark.

On held-out synthetic sequences with recorded actions, the adapted WAM had 0.27, 0.59 and 1.23 mm mean XYZ forecast errors at steps 1, 4 and 8. There were 5,798 valid eight-step forecasts. Stationary and shuffled-action controls gave 41.84 and 47.86 mm at step 8. Coarse RGB RMSE at step 8 was 0.0378 versus 0.0386 for persistence. Persistence was slightly better at step 1. The step-8 latent RMSE was 0.168. See runs/real-metrics.json for all horizons.

The real continuous windows are predominantly stationary. No held-out fresh Cartesian command survived strict alignment. There were 945 valid one-step, 125 four-step and zero eight-step windows. One-step XYZ error was 0.785 mm versus 0.051 mm for persistence. No physical action accuracy can be inferred from these windows. A separate offline adapter used 329 training, 34 validation and 56 test command events. At a mean 381 ms after a known command, it predicted the observed displacement with 8.61 mm mean error versus 20.86 mm for persistence. Its own command predictions averaged 33.16 mm error on 45 successful-episode events. This adapter is excluded from the servo export.

The disarmed replay of episode_0004 returned a valid IK solution and opened no serial port. No measured limits were supplied, so the hardware guard was not certified. All hardware mode changes remain outside this project. The exported 20,555,359-byte WAM matched its source predictions within 1e-5. The model and its dry-run evidence are under models/real.

## Height refinement

The shifted-scene failures included predicted surfaces 4.8 and 6.1 mm too low. The height readout alone was refit using existing randomized Isaac reset views plus training episode resets. It received 2,067 training and 211 validation requests. Validation height MAE improved from 2.08 to 1.24 mm at epoch 39. This refit is separate from the earlier matched comparison.

The height-only candidate identified 98 of 100 targets, attached 83 times and completed 72 pickups on unseen two-block test layouts beginning at 7310000. There were 16 misses over 8 mm, 11 attachments with less than 1 mm of sustained lift and one request without suction. Lower offline height error did not guarantee reliable pickups. This version was rejected. The local candidate limited spatial averaging around the strongest contiguous text match, refit its height head to 1.19 mm validation MAE and introduced a gradual ascent limit.

## Local candidate

The initial local readout achieved 97/100 on fresh two-block scenes starting at 7410000 with all targets correctly identified. It achieved 100/100 on fresh single-block layouts starting at 7420000. The initial recovery check handled only 1/10 simulated travel stops within 120 ticks. The gentler ascent suppressed the motion residual that triggered recovery. A supplemental trigger compares the first two measured suction poses with the estimated block surface. It never consumes simulator contact or ground truth. On a new set of 10 faults starting at 7450000, all 10 recovered within 120 ticks. This is a small controlled experiment. It does not test lost vacuum during transport or object displacement.

The 100 single-block traces predate the supplemental trigger. A retrospective check of the initial two measured gaps found no single-block case that would trigger it. Four earlier two-block traces met the extra condition, so the revised policy was tested on new scenes. The workshop test combined three blocks, new lighting, visual props and 20 commands with unseen combinations of known words. It selected 19 correct targets and verified 17 lifts. This falls short of the reliability goal. No claim is made about arbitrary language.

The local export passed an inference parity check and the existing disarmed replay using the original episode_0004 recording. Median initial inference was 8.40 ms with peak allocation of 37.57 MiB. Mean feature spread across held-out batches was 0.345 for predicted latent states and 0.363 for observed states. On 5,798 valid held-out synthetic eight-step forecasts, position error was 1.228 mm and predicted pooled RGB RMSE was 0.03777 compared with 0.03864 for persistence. On hardware, the WAM's one-step position error exceeded the stationary baseline. Additional synchronized moving demonstrations and measured calibration are required before any physical evaluation.

## 2026-12-12 | Ordered stacking
Trained a bidirectional GRU to select the moving colour and supporting colour. Frozen local WAM predicts both targets from the same initial RGB and proprioception. Deterministic motion and native suction execute the stack. No physical commands. Restricted to distinct red, blue, green and yellow references and controlled English.

Language exact matches were 320/320 training, 64/64 withheld red-blue orders and 192/192 held-out wording. Isaac Sim verified 20/20 on ten two-block layouts and 30/30 on five three-block layouts, including 20 total held-out wording trials. All 25 reversal pairs passed both ways. Median horizontal centre error 1.94 mm, max 4.64 mm. Maximum other-block displacement 0.44 mm rounded up. Scoring requires lift, release, stable placement within 12 mm horizontal and 4 mm vertical tolerance and less than 8 mm other-block displacement. Layouts are shared within groups, so these are not 50 independent scenes. Broader lighting, ambiguous references and physical transfer remain untested.

Verified all trial hashes against models/stack/stack.pt SHA256 d7a089775375fc435c3a8bb3ebb0b217e9ce164b96339fd5aff48055abd810d3. Reports in runs/stack-8100000-10 and runs/stack-8110000-5-three. Video in the latter folder. From repository root, first command retrains and replaces the stacking export. Simulation resumes existing results, so use fresh seeds for new trials.

~~~powershell
.\.axiom-cache\train\Scripts\python.exe -m projects.Axiom.stack
.\scripts\isaac.cmd projects.Axiom.stack_sim --layouts 10
.\scripts\isaac.cmd projects.Axiom.stack_sim --three --film --seed 8110000 --layouts 5
.\.axiom-cache\train\Scripts\python.exe -m projects.Axiom.stack_video
~~~
## 2026-12-12 | WAM visual generalization

Generated 270 three-block Isaac resets with camera offsets, lighting direction, exposure, noise, striped table materials and variable saturation. These are visual observations, not trajectories. Of 120 training scenes two failed calibration, leaving 354 labelled requests. Used 30 separate validation layouts for epoch selection. Tuned grounding, spatial weights and height over 16 epochs. Kept the original policy and language model intact. Three WAM unit tests passed.

The first candidate regressed on dim height MAE from 1.87 to 2.56 mm. The revised export uses a second forward pass with original grounding, spatial and height weights for height. Development comparison on the same 120 remaining layouts using horizontal error below 6 mm and height error below 3 mm gave dim 91 to 90, test palette 98 to 100, workshop 91 to 98, each out of 120. One dim scene failed calibration and counts as three misses. These data informed the design and are no longer blind tests. See models/shift/first.json and metrics.json. Original training seeds were excluded. No dynamics or language retraining.

~~~powershell
.\scripts\isaac.cmd projects.Axiom.shift_collect
.\.axiom-cache\train\Scripts\python.exe -m projects.Axiom.shift
.\scripts\isaac.cmd projects.Axiom.stack_sim --domain dim --layouts 6 --seed 8400000 --shift
.\scripts\isaac.cmd projects.Axiom.stack_sim --domain dim --layouts 6 --seed 8400000
~~~

Fresh dim Isaac stacks (original) on seeds 8400000-5, 12/12 successful, mean final XY error on successes 2.10 mm, median 2.07 mm.

Fresh dim Isaac stacks (shift) on seeds 8400000-5, 12/12 successful, mean final XY error on successes 2.32 mm, median 1.96 mm.
