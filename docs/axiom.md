# AXIOM local experiments

## Transfer v3 with three-block visual supervision

Use the paired-v1 timed checkpoint and mesh-v1 asset. Run the commands in order from the repository root. Keep the training environment separate from the simulator. Preserve the existing experiment directory when reproducing from scratch in a new workspace.

```powershell
.\scripts\isaac.cmd axiom.reset_bank --count 400
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.refine
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.learn_ascent
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.benchmark_transfer --run 1
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.showcase
.\.axiom-cache\train\Scripts\python.exe -m axiom.transfer_analysis .axiom-cache/transfer-v3/benchmark-1 --details --preview 1
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.lift_check --paired
.\.axiom-cache\train\Scripts\python.exe -m axiom.transfer_analysis .axiom-cache/transfer-v3/lift-check --details --preview 2
```

The reset bank contains actual Isaac RGB views, measured starting poses, joint angles and three instructions per scene. The labels project each block's known top centre into the calibrated image. Each seed from 4500000 through 4500399 belongs to one split. Multiples of 13 go to image validation. The other layouts and three repeats of each paired-v1 training reset feed the optimizer. The bank skips failed calibration and stores only successful views. Pickup evaluation counts calibration failures. Missing views can be retried before training. Freeze the bank once training begins because a changed fingerprint invalidates resume. When resuming after the bank is complete, skip reset_bank.

The showcase uses the selected checkpoint for 100 single-block pickups starting at 5200000 and three filmed workshop requests starting at 5201000. Film export uses the local imageio_ffmpeg installation in `.axiom-cache/video-tools`. The clip shows post-action camera frames at 10 Hz without the extra synthetic noise and exposure applied to policy inputs. Each final frame holds for one second. Single-block evaluation now uses the same independent table material as multi-block evaluation. Earlier single-block runs shared the randomized block material with the table.

The follow-up `lift_check` keeps the same learned weights and limits positive Z steps throughout suction to the smaller of the selected cap and 10 mm. The `--bracket` evaluation flag requests one extra RGB frame at 76% of the initial sensor gain if over 5% of pixels have a channel at least 252. This operates before marker detection. It uses the simulator's post-render exposure model, so glare already clipped by rendering may persist. Use `--faint-markers --bracket` with `lift-check/limited.pt` to reproduce this configuration. Fresh tests start at 5300000 (single), 5301000 (four blocks at exposure 0.55 to 0.84), 5302000 (two blocks), 5303000 (familiar setup) and 5304000 (workshop). This follow-up uses different seeds from benchmark-1. The `--paired` flag reruns ascent.pt on the same single-block and two-block seeds to compare the combined changes. See `lift-check/paired.json`. Its base column refers to ascent.pt, while the base in benchmark-1 refers to timed.pt.

The optimizer updates the AXIOM backbone and localization heads on a spatial cross-entropy loss plus twice the normalized height Smooth L1 loss. The timed decoder stays frozen. Training uses seed 783, 12 epochs, batch size 12, BF16, gradient clipping at 1, and AdamW with cosine decay from 0.000055. Epoch checkpoints and the validation winner are saved in `.axiom-cache/transfer-v3`. The image metric uses 183 mm per normalized coordinate unit, an approximation at nominal block height.

The lift experiment explores four positive vertical step limits after suction is commanded while the cup is less than 24 mm above the predicted surface. The choices are 22, 9, 7 and 5.5 mm. No limit increases a predicted movement. A contextual bandit fits the previous transfer reward from 100 requests with seeds starting at 4700000. Inputs are predicted height, travel distance, RGB brightness and a bias. Ground truth never enters this decision. The learned cap must improve the 40 validation requests starting at 4600000 to replace the uncapped candidate in the benchmark.

The benchmark compares the selected model and timed.pt with identical camera processing, including local chromatic contrast detection when the normal marker threshold fails. Both markers and a valid transform are required. Each new run number reserves a fresh seed range. The log field `trace` records step, measured pre-action lip height above the original block top in mm, proposed vertical displacement in mm, suction command, measured post-action attachment and post-action block displacement in mm. These traces are diagnostic only. The simulator remains the only execution target.

## Learned pickup chunks

After training the paired checkpoint below, run the following commands from the repository root with the same PowerShell variables. Use a new output name for a repeat training run.

```powershell
& $trainer -m axiom.target_chunks --data $pairs --checkpoint "$policy/best.pt" --output "$policy/timed.pt"
.\scripts\isaac.cmd axiom.evaluate --asset $twin --checkpoint "$policy/timed.pt" --data $pairs --objects 2 --selector paired --policy-device cuda --camera-mount fiducial --random-home --control chunk --budget 75 --seed 860000 --trials 100 --report .axiom-cache/paired-fresh.json
```

The simulation service calls Policy.predict_chunks for this checkpoint. The visual backbone is frozen for this second stage. The decoder learns from demonstrated relative targets, measured robot poses, previous actions, suction state and elapsed steps. Training uses the simulator top center as the target. At inference the initial image and prompt provide the remembered target. The timing feature subtracts estimated travel steps to the expert approach height using the 9 mm step convention. Each update predicts eight XYZ, yaw and binary suction actions and executes the first under the motion guard. The initial visual target stays fixed during the pickup. Moving targets, mid-run instruction changes and physical operation remain untested.

## Two-block language grounding

Each layout runs twice with opposite target colors, a shared home pose and the same instruction template. The recorder assigns IDs 2s and 2s+1 for layout seed s. The loader splits by s and checks both descriptions. The first paired-v1 collection ran with table friction inherited from the target. Subsequent multi-block runs use a separate table material. Use a new directory for regeneration.

```powershell
$twin = '.axiom-cache/assets/mesh-v1/dobot_magician/dobot_magician.usda'
$pairs = '.axiom-cache/datasets/paired-v1'
$policy = '.axiom-cache/checkpoints/paired-v1'
$trainer = '.\.axiom-cache\train\Scripts\python.exe'
.\scripts\isaac.cmd axiom.generate --asset $twin --objects 2 --selector paired --random-home --seed 840000 --episodes 100 --output $pairs --resume
& $trainer -m axiom.data $pairs
& $trainer -m axiom.train --initialize .axiom-cache/checkpoints/mesh-v1/best.pt --data $pairs --grounding --epochs 6 --samples-per-epoch 2200 --learning-rate 0.00008 --output $policy
& $trainer -m axiom.check_language --checkpoint "$policy/best.pt" --data $pairs
.\scripts\isaac.cmd axiom.evaluate --asset $twin --checkpoint "$policy/best.pt" --data $pairs --objects 2 --selector paired --policy-device cuda --camera-mount fiducial --random-home --clearance-mm 3 --control goal --seed 850000 --trials 100 --report .axiom-cache/paired-goal.json
```

Use --resume on training for an existing run. The optional grounding module learns text-to-color matching from positive and negative reset patches in the training split. It modulates image chroma ahead of the wave backbone. Only training uses scene coordinates for patch labels. Evaluation reuses identical initial camera and state inputs within each pair and swaps the color word. The goal controller scores the closest block to its predicted point and checks attachment and lift of the requested body. To evaluate action chunks use --control chunk --trials 10 --report .axiom-cache/paired-chunk.json instead of the corresponding goal options. Chunk mode measures selection at first suction and replans after one step.

Run the commands from the repository root. [Environment setup](environment.md) records the installed simulator and the independent training interpreter.

```powershell
.\scripts\isaac.cmd axiom.import_dobot
.\scripts\isaac.cmd axiom.generate --check-kinematics
.\scripts\isaac.cmd axiom.generate --check-suction
.\scripts\isaac.cmd axiom.generate --episodes 10 --negative-trials 4
.\.axiom-cache\train\Scripts\python.exe -m axiom.data .axiom-cache/datasets/pick-v2
.\scripts\isaac.cmd axiom.generate --episodes 100 --negative-trials 10 --max-attempts 110 --resume
.\.axiom-cache\train\Scripts\python.exe -m axiom.train --config configs/axiom_training.toml --epochs 14 --output .axiom-cache/checkpoints/axiom-100
.\.axiom-cache\train\Scripts\python.exe -m axiom.benchmark --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --data .axiom-cache/datasets/pick-v2
.\scripts\isaac.cmd axiom.evaluate --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --policy-device cuda --seed 400000 --trials 10 --report .axiom-cache/eval-100-chunk.json
.\scripts\isaac.cmd axiom.evaluate --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --policy-device cuda --seed 400000 --control goal --trials 100 --report .axiom-cache/eval-100-goal.json
.\scripts\isaac.cmd axiom.evaluate --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --policy-device cuda --seed 400000 --control goal --camera-mount fixed --trials 100 --report .axiom-cache/eval-100-fixed.json
.\scripts\isaac.cmd axiom.evaluate --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --policy-device cuda --seed 400000 --control goal --camera-mount fiducial --trials 100 --report .axiom-cache/eval-100-fiducial.json
.\.axiom-cache\train\Scripts\python.exe -m axiom.deploy --checkpoint .axiom-cache/checkpoints/axiom-100/best.pt --dry-run --episode dataset/yellow-on-red/episode_0055
```

Episode generation counts successful takes toward `--episodes`. It saves failure takes with explicit outcome labels. `--resume` skips published seeds and keeps the recording rate and image size fixed. `--negative-trials` adds separate heavy or undersized-block trials. The training directory holds the latest and best checkpoint, including optimizer, scheduler, data fingerprints, tokenizer and normalization. `--resume` restores a run with the same configuration and dataset. Set `--output` to a new directory for a different model or updated dataset. `--baseline` uses depthwise convolution in the field blocks with equivalent observations and heads. Shut down Isaac Sim before training. Closed-loop evaluation runs the local policy in a separate process from Isaac Sim.

```powershell
.\.axiom-cache\train\Scripts\python.exe -m axiom.train --baseline --epochs 14 --output .axiom-cache/checkpoints/cnn-100
.\.axiom-cache\train\Scripts\python.exe -m axiom.train --initialize .axiom-cache/checkpoints/axiom-100/best.pt --data .axiom-cache/datasets/pick-v2 dataset --epochs 2 --samples-per-epoch 6500 --learning-rate 0.00008 --real-step-envelope 0.012 0.008 --output .axiom-cache/checkpoints/axiom-real-bounded
```

Fine-tuning keeps the original training-split normalization and token IDs. New words from the combined training split receive new embedding rows, and the optimizer starts a new schedule. The mixed run writes independent checkpoints. The historical physical targets were absolute PTP destinations with a training-set 95th-percentile target error of 86.5 mm. The synthetic 10 Hz targets were 10.0 mm at the 95th percentile. The mixed run bounds the physical supervision to a 12 mm translation and 0.008 rad yaw per step. The reader still exposes the original target deltas.

To generate a larger dataset in independent local shards, use `python -m axiom.prototype --episodes 1000 --workers 2`. The quota includes published successes in the original dataset. Each process uses a separate Kit cache and a disjoint seed range. The prototype varies starting arm configurations on both sides of the workspace. Pass `.axiom-cache/datasets/pick-v2` and `.axiom-cache/datasets/prototype-shards` together to `axiom.data` or to the trainer's `--data` option.

## Simulation

The nominal twin has 135 mm and 147 mm links and a 70 mm radial flange offset. FK reports the flange in the JESTER frame. The simulation adds a 60 mm approximate vertical drop to the suction lip. The two pitch compensation joints have mimic ratios of −1 with their respective source joints. Four position drives act on base yaw, rear pitch, relative forearm pitch and tool yaw. The mimic constraints approximate the closed linkage kinematically. The primitive model uses tabletop and object collisions. Self-collision is disabled because the joint primitives overlap, and joint masses and table height are estimates pending physical measurement. [Asset manifest](../axiom/asset_manifest.json) · [Dobot Magician specifications](https://www.dobot-robots.com/products/education/magician.html)

Across 18,951 recorded measured XYZR and joint pairs, the nominal equations predict flange position within 0.56 mm at the 95th percentile and yaw within 0.017° at the 95th percentile. These are comparisons to firmware-reported pose. The physical suction lip and the camera frame still require independent measurements.

Isaac Sim uses a native surface-gripper constraint. The expert reaches the pre-grasp waypoint, approaches a candidate seal, actuates vacuum, checks actual attachment and lifts with position drives. The seal model checks cup alignment, distance and the full cup footprint on the block. A force budget uses a 20 mm cup diameter, 35 kPa pressure differential, randomized seal efficiency and a lift safety factor. PhysX applies separation and shear limits. The simulated attachment is a locked constraint during a stable seal. Pump flow, deformable lips, continuous pressure sensing and post-slip resealing are outside the current model. [Native Surface Gripper](https://docs.isaacsim.omniverse.nvidia.com/latest/robot_simulation/ext_isaacsim_robot_surface_gripper.html)

The dataset covers single-block pickup in a simulation rectangle spanning X 197–272 mm and Y ±95 mm. It varies block yaw, dimensions, colour, mass, friction, suction efficiency, lighting intensity, table tone and overhead camera translation and yaw. Multi-object scenes, placement and recovery need further simulation work. The expert uses privileged ground truth and measured attachment. The learned-policy process sees RGB, language, pose, joints, suction command, tool ID and previous action. The evaluator reads object ground truth after applying actions to score attachment and height gain.

## Model and data

The PyTorch model is initialized from scratch. Convolutional residual features are spatially conditioned by a bidirectional text GRU, robot state and tool embedding. Each wave layer learns a positive damping coefficient, a two-component frequency vector and a phase per channel group. It applies a unit-L1 damped cosine kernel using real FFTs in FP32. The signal is padded to the full linear-convolution size, then centre-cropped. The unit test checks against a direct convolution with an asymmetric kernel and verifies zero influence at the opposite edges. This implementation learns a spatial visual mixer and has its own grouped kernels, multimodal conditioning and action supervision. The inspiration repository is a conceptual reference, with no code incorporated. [Wave Field AI reference](https://github.com/badaramoni/wave-field-llm)

The action heads predict eight Cartesian increments and eight binary suction logits. Successful motion demonstrations provide imitation labels. The attachment and feasibility heads train against simulator outcomes and receive candidate actions during supervision. The additional grasp-point head uses a heatmap in the nominal calibrated camera frame and a predicted height. The corresponding experimental controller interpolates to the learned waypoint and uses measured flange feedback. The direct action-chunk controller remains selectable for comparison.

The fiducial evaluation derives a camera correction from two surveyed, coloured table marks visible in the RGB image. It masks the marks and rectifies the image before inference. The checkpoint predicts object targets from that corrected observation. The two-mark correction models the translation and yaw randomization of the overhead camera. A tilted real camera requires measured intrinsics and extrinsics.

The canonical schema retains the episode's RGB, instruction, timestamps, state and actions as JSONL plus JPEG. The physical reader maps existing files to this representation in memory. Splits stay at episode or seed level and normalization is computed only from successful training windows. Simulator labels are optional for physical recordings. The disarmed replay entry point reads a saved RGB frame, emits proposed actions and checks inverse kinematics. `--limits` adds an offline guard check against supplied SI workspace bounds, feedback interlocks, velocity, acceleration, table clearance and fixture keep-outs. Physical deployment still requires measured calibration and an independently supervised emergency stop.
## Local Magician mesh experiment

Use the pinned Alreschas checkout from the asset manifest in `.axiom-cache/source/dobot_magician_urdf`. The mesh variant replaces the visuals of six rigid links, retaining the approximate contact geometry, inertia and mimic drives. Its 60 mm source wrist is stretched to the 70 mm telemetry model. The visible cup lip is narrower than the 20 mm contact proxy. These approximations require physical measurement. Keep generated assets and recordings local.

```powershell
.\scripts\isaac.cmd axiom.import_dobot --meshes --output .axiom-cache/assets/mesh-v1
$meshTwin = '.axiom-cache/assets/mesh-v1/dobot_magician/dobot_magician.usda'
.\scripts\isaac.cmd axiom.generate --asset $meshTwin --check-kinematics
.\scripts\isaac.cmd axiom.generate --asset $meshTwin --check-suction
.\scripts\isaac.cmd axiom.generate --asset $meshTwin --random-home --episodes 10 --negative-trials 2 --seed 610000 --output .axiom-cache/datasets/mesh-v1 --resume
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.mesh_run
```

The runner resumes the same experiment and reuses completed trial reports. Use fresh output directories when changing the asset or checkpoint. It closes Isaac Sim before each optimizer run. The learned grasp point comes from the initial corrected RGB observation. The trajectory controller uses robot pose feedback. Each successful pickup must sustain attachment with at least 49 mm lift for three consecutive policy steps.

The one-step RL policy uses standardized grasp coordinates and a bias to predict XYZ offsets. Exploratory Gaussian samples use 3, 3 and 1.5 mm standard deviations with actions clipped to two standard deviations. After 100 trials a single policy gradient update uses a leave-one-out reward baseline. Reward includes lift success, attachment, suction positioning error and rejected commands. The simulator provides scoring labels. The fitted correction is bounded at 1.5 mm per axis and stored separately from the frozen AXIOM checkpoint. Exploration uses seeds 720000–720099. The original 4.5 mm clearance pair uses 710000–710099, and the 3 mm pair uses 730000–730099.

## Continual pickup adaptation in Isaac Sim

Run from the repository root with the local mesh-v1 asset, paired-v1 dataset and timed.pt. Keep other training and Isaac processes stopped. This experiment stays in simulation.

```powershell
.\.axiom-cache\train\Scripts\python.exe -u -m axiom.transfer --output .axiom-cache/transfer-v2 --visual-replay --batch 60 --rounds 2 --final --stress
.\.axiom-cache\train\Scripts\python.exe -m axiom.transfer_analysis .axiom-cache/transfer-v2 --preview 2 --details
```

Repeat the first command after an interruption. Completed reports and checkpoints are reused. An incomplete Isaac batch restarts at its first seed. Increase the total to `--rounds 3` to add 60 requests on 30 new layouts. Omit both `--final` and `--stress` during intermediate rounds to save evaluation time. Use a new directory after changing the simulator, policy code, dataset or asset. Keep the same visual replay flag and batch size on resume.

From round three, approximately one third of training layouts reuse light, exposure and noise settings from failed layouts in the preceding training batch when available. Object poses, camera geometry, materials and dynamics are freshly sampled. The report records the original training seed in `lighting_source_seed`. Validation and test failures never enter the pool. The optional `--details` report groups outcomes by requested color, bandit action, palette and exposure (low below 0.85, high above 1.05). These groups are descriptive and can differ in scene difficulty.

1. Visual replay fine-tunes AXIOM on paired training demonstrations for eight epochs with randomized table shading, contrast, stripes, exposure and noise. About 15% of samples stay clean. The timed action decoder is retained. Without this flag, adaptation starts from the original model.
2. Isaac generates training scenes with new block poses, home poses, material colors, key light direction and tint, ambient intensity, stripe patterns, camera offset and yaw, exposure, noise, mass, friction and seal efficiency. Each layout gets one request per block. The camera requires the same two reference markers. The RGB target is estimated at reset. Each step uses pose feedback to execute the first prediction from an eight-step chunk.
3. A contextual bandit makes one decision per request from RGB brightness, color spread and contrast. It chooses whether to normalize the background and whether to lower the estimated contact by 1.8 mm. Reward gives 1 for sustained lift and 0.1 for attachment, with penalties of 0.25 for incorrect identification and 0.35 for any rejected command. After Isaac exits, ridge regression updates four action values using accumulated statistics and rewards centered at 0.8. Random action probability starts at 1 and decays by a factor of 0.65 per batch to a floor of 0.25. Validation and testing use greedy actions. Only the bandit learns from rewards. Calibration failures count in reported scores and supply no action feedback.
4. The best validation score on 20 fixed layouts selects a candidate. Ties retain the earlier model. Final trials compare the candidate with the original timed.pt on fresh seeds. The test uses new table palettes, denser stripes at 90 degrees and up to six levels of RGB noise standard deviation. Stress tests revisit the original two-block setup and a three-block workshop with peripheral visual props. The props have no contact physics. All suites retain the calibrated workspace and familiar color vocabulary.
5. Inspect `selection.json`, `comparison-N.json`, `review-N.json`, and `scenes-N.png`. The comparison resamples whole layouts 10,000 times for a paired percentile interval in percentage points. The offline screen requires over 95% on at least 100 shifted requests, all three suites, no aggregate regressions and no rejected candidate commands. Passing does not authorize deployment. The original model is never overwritten.

