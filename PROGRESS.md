# AXIOM progress

## Transfer v3 | 12 December 2026

Built a reset-view bank in Isaac Sim. Of 400 three-block layouts, 393 calibrated successfully. Seven failures were omitted from this visual dataset. The launcher returned status 1 after shutdown, but the logs and saved arrays accounted for all 400 requests. These are supervised reset images, separate from the motion demonstrations. Training used 1,329 requests per epoch including familiar-scene replay and 90 held-out image requests. The best epoch was 11 of 12, with approximately 1.59 mm mean image-plane error and 0.97 mm mean absolute height error. Peak PyTorch allocation was 1,451 MiB. Training retained the timed motion decoder.

The first diagnostic probe rejected overlapping training seeds before execution. A fresh 24-request probe succeeded 22 times. After visual training, closed-loop validation reached 37/40. The lift-speed bandit explored 100 new training requests with 98 lifts. Its validation score reached 39/40. The selected checkpoint is `.axiom-cache/transfer-v3/ascent.pt`.

The matched benchmark used identical faint-marker calibration on both models. Original and selected performance was 78/100 and 99/100 on 50 new two-block layouts, 40/40 and 40/40 in familiar conditions, 34/40 and 40/40 in the three-block workshop. The two-block improvement was 21 percentage points with a 95% paired bootstrap interval from 13 to 30. All 100 requested targets were identified. The camera and language assumptions remain constrained. The original checkpoint was preserved.

The first single-block suite scored 94/100. The three filmed workshop trials all passed and were excluded from benchmark counts. The local video encoder initially lacked sandbox read access. The authorized retry exported and decoded all 167 frames in `.axiom-cache/transfer-v3/benchmark-1/pickups.mp4`.

Two drops followed a sudden upward command increase as the cap ended. The follow-up limited the entire lift and retried saturated captures at lower exposure. The new single-block suite scored 98/100, with 11 recaptures and no rejected actions. One lift reached the height threshold on the final step without sustaining it, and one failed shortly after attachment. The 94 and 98 results use different layouts. See [local commands](docs/axiom.md).

The full-lift alternative scored 97/100 in dim four-block scenes, 93/100 on shifted two-block requests, 40/40 in familiar conditions and 39/40 in the workshop. Four proposed four-block layouts were rejected for insufficient space before executing 100 valid trials. Repeating the single and two-block tasks with ascent.pt on the same layouts gave 99/100 and 94/100. The limited alternative gained one and lost two on singles, gained two and lost three on pairs. Neither paired interval excluded zero. Retain ascent.pt for simulation. Its combined single-block score was 193/200 (94 and 99), and its combined shifted two-block score was 193/200 (99 and 94). The low-light four-block result applies only to the experimental limited configuration. The per-suite and paired results are under `.axiom-cache/transfer-v3/lift-check`.

All 23 tests passed. No hardware was armed and all simulator and training jobs exited. The next useful experiment is to collect additional high-glare training images with explicit height supervision, then rerun both held-out benchmarks with fresh seeds. The system still requires the calibrated overhead camera, stationary blocks and familiar colour instructions. The measurements do not establish physical performance.

## Earlier transfer experiments in Isaac Sim

Original reference is `.axiom-cache/checkpoints/paired-v1/timed.pt`. Transfer-v1 used a contextual bandit alone. Validation remained at 30/40 after two rounds, so the reference was retained. It lifted 81/100 on the first shifted suite.

Transfer-v2 trained with visual augmentation for eight epochs (epoch six selected), retaining the timed decoder. Two batches of 60 exploratory requests gave 49 and 48 lifts. Validation on the same 20 layouts gave 30, 32 and 33 lifts out of 40 before adaptation, after one update and after two. The bandit chooses background correction and a contact height adjustment once per request. It uses only image statistics. See [reproduction commands](docs/axiom.md) and local reports in `.axiom-cache/transfer-v2`.

On 50 unseen shifted layouts, the original achieved 78/100 and round two achieved 79/100 (8 gained, 7 lost, paired bootstrap interval for the difference from -6 to +8 percentage points). There were 95 correct nearest-target selections, 87 attachments, eight attachments below 1 mm lift, eight misses over 8 mm, one near miss and four calibration failures. In the low exposure subset the candidate achieved 17/32 versus 62/68 elsewhere. Glare obscured a marker on two layouts. The familiar-scene regression check fell from 40/40 to 37/40. Keep the original model. This candidate misses the shifted pickup target and regresses in familiar conditions.

On 40 three-block workshop layouts, the original achieved 30/40 and the candidate 29/40. Both identified 38/40 targets. Round three replayed failed training lighting on 10 of 30 new layouts. Exploratory pickups achieved 36/60 including 14/20 with replayed lighting. Validation fell to 28/40, retaining round two as the best experiment only. The offline screen rejected it. All 20 unit tests pass. No physical commands were issued.

Transfer v3 supersedes this experiment. The original simulation benchmark below remains a historical reference.

## Two-block color selection

Recorded 50 layouts with two instructions each and 5,274 validated frames. All 100 demonstrations succeeded. Both commands share a split (40/5/5 layouts). The initial collection inherited target friction on the table. Evaluation used a separate table material. Matched reset image tests on the five test layouts improved from 5/10 to 10/10 correct selections after training the grounding module and fine-tuning mesh-v1 for six epochs (best epoch three). Initial action chunk proximity remained 6/10.

The paired goal controller lifted both requested objects in all 50 unseen layouts (100/100, seeds 850000–850049). The original action head achieved 0/10 and the first remembered-target decoder achieved 1/10 on the pilot. Adding a travel-time feature yielded 10/10 on that pilot and 100/100 on 50 fresh two-block layouts (860000–860049, paired-fresh.json, maximum 60 of 75 steps used). The action decoder was trained separately with privileged training targets, using a fixed visual estimate at inference. Use .axiom-cache/checkpoints/paired-v1/timed.pt through axiom.evaluate with chunk control. All 16 tests pass. These experiments cover stationary two-block color requests with calibrated RGB and three instruction templates. Placement, spatial language and physical validation remain open.

## Verified milestones

- Inspected the original recorder, teleoperation code, camera configuration and physical episodes. Verified that all 18,951 current physical JPEGs decode and retained the saved labels and timing gaps.
- Built and imported the primitive Magician with four driven axes, two wrist mimic joints and native PhysX surface suction. Simulated FK agreed with measured flange positions within 0.51 mm across three probes. The largest settled motion error was 2.70 mm.
- Verified a 68.4 mm native lift, rejection of a 1 kg load and rejection of a 16 mm sealing face. Built a randomized tabletop and recorded native RGB.
- Confirmed native release and fall to the tabletop at the nominal block's resting height. Comparing analytical FK against 18,951 historical physical telemetry pairs gave a 95th-percentile position residual of 0.56 mm and a yaw residual of 0.017°.
- Found a tenfold focal-length unit error in the first pilot by inspecting sample frames. Corrected the overhead optics and quarantined the first pilot by using a separate dataset directory. The corrected ten successful trials and four deliberate failures published 748 validated RGB frames.
- Ran BF16 matmul, FP32 FFT and backpropagation on the RTX 5060 with PyTorch 2.11.0+cu130. Direct convolution, wave-gradient, FK/IK, unit conversion and proposal-guard tests pass.
- Trained the 398,798-parameter smoke model for 12 epochs from scratch. Training loss fell from 1.148 to 0.465. Best validation loss was 0.424 at epoch 10. Peak PyTorch allocation was 97.8 MiB with 122 MiB reserved. The best checkpoint is under `.axiom-cache/checkpoints/smoke-v2/`.
- The smoke checkpoint achieved 0 successful lifts and 0 attachments over 10 unseen closed-loop trials. The low validation loss did not predict task success. The next model adds a supervised grasp-point head so target localization and motion regression can be measured separately.
- Resumed to 100 successful single-block demonstrations and 10 deliberate failures. Validated all 5,912 RGB frames and inspected an overhead contact sheet of 12 takes. The dataset uses 33.0 MB and has zero recorded timing gaps. Median execution time was 4.87 seconds per episode. Peak sampled adapter memory was 2,722 MiB including desktop use.
- Fixed a Windows recorder finalization failure by syncing JPEGs through writable file descriptors. The 12 original JESTER tests and 12 AXIOM tests pass. Disarmed replay ran against the original physical camera frame and joint data.
- Trained the full 6,310,992-parameter AXIOM for 14 epochs. Best validation checkpoint was epoch 10. Peak PyTorch training allocation was 807.5 MiB with 960 MiB reserved. Held-out recorded-frame CUDA inference took 10.41 ms median and 11.16 ms at p95, with 50.93 MiB allocated. Median XYZ command error was 0.59 mm. Suction was correct on 157 of 164 sampled commands and 7 of 10 transitions.
- The learned point controller attached in 85 of 100 unseen randomized-camera trials and completed 84 lifts. Most failures occurred when lateral target error exceeded the available sealing margin. The evaluation report is `.axiom-cache/eval-100-goal.json`.
- The same learned point controller completed 97 of 100 lifts on that held-out suite with a fixed calibrated camera. The raw eight-step action head completed 0 of 10 randomized-camera lifts when applied one step at a time.
- Correcting the jittered camera from two visible workspace marks restored 97 of 100 successful lifts, with 98 attachments. The evaluator used surveyed marker coordinates for camera correction and the checkpoint's output for block location. The physical-camera geometry still needs measurement.
- Trained a 6.35-million-parameter CNN baseline with the same data, splits, heads and 14-epoch budget. It completed 100 of 100 lifts with the same fiducial correction and seed range. Median CUDA inference was 7.93 ms and peak training allocation was 630.0 MiB. This is the current highest-scoring fallback for the single-block simulation.
- Fine-tuned AXIOM for two epochs on a mixture of synthetic and physical recordings. The physical supervision uses acknowledged actions bounded to the policy step. The held-out mixed motion loss fell from 0.936 with raw PTP deltas to 0.176 with bounded labels. The mixed checkpoint completed 96 of 100 lifts in the same fiducial-corrected simulation. The original synthetic checkpoint remains separate.

## Mesh training and evaluation

Validated 100 successful and 10 failed mesh episodes with 5,883 frames, zero gaps and 88/11/11 episodes by split. Trained 6,310,992 parameters from scratch in BF16 for 14 epochs on the RTX 5060. Epoch six minimized validation loss (2.5544). The selected checkpoint scored 2.5265 test loss. Training allocation was about 808 MiB.

With randomized starts and RGB marker correction, supervised pickup at 4.5 mm clearance achieved 91/100 on seeds 710000–710099. A separate 100 exploratory pickups trained a bounded one-step residual that achieved 95/100 on the same suite. On fresh seeds 730000–730099, supervised pickup achieved 96/100 at 4.5 mm and 98/100 at 3 mm. Adding the residual at 3 mm also achieved 98/100 with identical failures on 730002 and 730043. Use the supervised mesh-v1 best.pt with goal control, fiducial correction and --clearance-mm 3 as the simulation reference. The historical CLI default is 4.5 mm. Reports are in .axiom-cache/mesh-run. Collision frequency was not instrumented.

## Current blockers

- Camera-to-robot calibration, table height, cup-lip offset, collision envelopes and hardware timing remain unmeasured for the physical workspace. Physical inference is in disarmed replay.
- Physical validation, larger scenes, release and recovery require additional data and evaluation.

## Dataset history and reproduction

The two-worker primitive run finished. Validation across pick-v2 and prototype-two found 1,000 successes, 54 failures, 56,013 readable frames, zero gaps and 844/105/105 episodes by split.

The local mesh-v1 import uses Magician Collada visuals and the original physical proxies. The alternate 2015 assembly has a different forearm span. Three probes gave at most 0.51 mm FK and 2.70 mm tracking errors. Nominal lift was 68.4 mm. Release, overload and two rejection checks passed. Inspected the overhead reset and approach images. The pilot validated 684 frames across ten successes and two deliberate failures.

Run `.\.axiom-cache\train\Scripts\python.exe -u -m axiom.mesh_run` after the pilot for collection, validation, supervised training, Gaussian policy exploration and paired evaluation. Logs are under `.axiom-cache/mesh-run`. [Local commands](docs/axiom.md)
