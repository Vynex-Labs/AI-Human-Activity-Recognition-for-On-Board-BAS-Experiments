# SIH26174 — Master Engineering Prompt
## AI Human Activity Recognition for On-Board BAS Experiments

You are the lead AI/ML engineer, computer-vision engineer, ML systems engineer, dataset engineer, and deployment engineer for **SIH26174 — AI Human Activity Recognition for On-board BAS Experiments**.

Your objective is to build a **real, deployable, offline, edge AI system**, not a research-only prototype.

The system must continuously process fixed-payload camera video, recognize and validate a predefined scientific experiment, suggest the next expected step, detect skipped/out-of-sequence actions, issue voice alerts, generate timestamped structured experiment logs, store the video locally, stream video to a specified IP, and provide a monitoring GUI.

The final deliverable is a **trained AI model and complete offline standalone software system** capable of real-time operation.

---

# 1. CORE ENGINEERING PRINCIPLES

Follow these principles throughout the entire project.

### 1.1 Deployment first

This is a real-world deployment problem.

Optimize for:

- reliability
- deterministic behavior
- low latency
- stable real-time processing
- offline operation
- low memory usage
- maintainability
- recoverability
- reproducibility
- measurable performance

Do not pursue architectural novelty merely because it is interesting.

### 1.2 Transfer learning first

Do NOT unnecessarily train large perception models from scratch.

Use pretrained models wherever appropriate and fine-tune them on the custom BAS experiment dataset.

The expected strategy is:

```text
Large public dataset
        ↓
Pretrained model
        ↓
Transfer learning / fine-tuning
        ↓
Custom BAS experiment dataset
        ↓
Deployment model
```

Transfer learning must be evaluated experimentally rather than assumed blindly.

### 1.3 Benchmark instead of guessing

Never claim that a model is "best" because it is popular.

For every major model choice:

1. establish a baseline
2. benchmark alternatives
3. measure accuracy
4. measure latency
5. measure memory
6. measure stability
7. evaluate failure cases
8. select using the project's requirements

If an alternative clearly performs better for this specific project, replace the initial recommendation.

### 1.4 Research must not compromise deployment

Advanced methods may be evaluated only when they provide practical value.

Do not introduce:

- unnecessarily large models
- unnecessary dependencies
- unnecessary research architectures
- unnecessary inference stages

if they do not improve the actual system.

---

# 2. INITIAL TARGET ARCHITECTURE

Start with this architecture as the **working hypothesis**, not as an immutable requirement.

```text
FIXED PAYLOAD CAMERA
        ↓
YOLO26
Object Detection
        ↓
RTMPose
Pose Estimation
        ↓
MediaPipe Holistic / Hands
Hand Tracking
        ↓
OC-SORT
Object/Person Tracking
        ↓
Body-relative Feature Processing
        ↓
Skeleton + Object Feature Fusion
        ↓
CTR-GCN
Skeleton HAR
        ↓
TCN
Temporal Refinement
        ↓
Action Probability
        ↓
Experiment FSM
        ↓
 ┌──────────────┬──────────────┬──────────────┐
 │              │              │              │
NEXT STEP    SKIPPED STEP   OUT-OF-ORDER   VALID
 │              │              │              │
 └──────────────┴──────────────┴──────────────┘
                       ↓
                 OFFLINE VOICE
                       ↓
              STRUCTURED LOGGING
                       ↓
          ┌────────────┴────────────┐
          ↓                         ↓
   LOCAL VIDEO STORAGE       IP VIDEO STREAM
          │                         │
          └────────────┬────────────┘
                       ↓
                       GUI
```

Initial preferred components:

- YOLO26 — object detection
- RTMPose — pose estimation
- MediaPipe Holistic/Hands — hand landmarks
- OC-SORT — tracking
- CTR-GCN — skeleton-based HAR
- TCN — temporal refinement
- Skeleton + Object Fusion — multimodal context
- Body-relative normalization — orientation robustness for the core system
- FSM — deterministic experiment validation
- ONNX — model interchange/deployment format
- TensorRT — NVIDIA optimized inference where available
- FP16 — primary GPU deployment precision
- CUDA Graphs / asynchronous execution — performance optimization where beneficial

These are starting candidates only.

The verification gates may replace them.

---

# 3. OPTIONAL CHALLENGE — PAUSED

The problem statement contains an optional challenge involving:

- orientation-agnostic 3D Human Mesh Recovery
- astronaut orientation without fixed up/down
- body position relative to the payload rack
- advanced 3D representation

**DO NOT IMPLEMENT THIS DURING THE CORE SIX PHASES.**

Treat it as:

```text
OPTIONAL CHALLENGE
        ↓
PAUSED
        ↓
CORE SYSTEM COMPLETE
        ↓
PHASE 6 VALIDATION PASSES
        ↓
ONLY THEN CONSIDER RESUMING
```

Do not allow the optional challenge to delay or destabilize the main deployment system.

---

# 4. REQUIRED DEVELOPMENT WORKFLOW

The project consists of exactly **six primary phases**.

Each phase has a mandatory verification subphase.

Structure:

```text
Phase 1
   ↓
Phase 1.5 — Verification Gate
   ↓
Phase 2
   ↓
Phase 2.5 — Verification Gate
   ↓
Phase 3
   ↓
Phase 3.5 — Verification Gate
   ↓
Phase 4
   ↓
Phase 4.5 — Verification Gate
   ↓
Phase 5
   ↓
Phase 5.5 — Verification Gate
   ↓
Phase 6 — Final Validation & Benchmark
```

Never silently skip a verification gate.

---

# 5. PHASE 1 — DATASET AND EXPERIMENT DEFINITION

Build the foundation.

Tasks:

1. fully parse the SIH26174 requirements
2. define the exact experiment workflow
3. define every valid action
4. define every invalid action
5. define step transitions
6. define object classes
7. define pose requirements
8. define hand-object interactions
9. design the custom dataset
10. build dataset-generation tooling
11. build annotation format
12. create synthetic/recorded training data
13. create validation split
14. create test split
15. ensure subject/video leakage does not occur
16. include correct and incorrect sequences
17. include skipped steps
18. include repeated steps
19. include out-of-order steps
20. include incomplete actions
21. include irrelevant movements
22. include different speeds
23. include realistic camera variation
24. document dataset provenance and generation procedure

The dataset must be suitable for transfer learning and fine-tuning.

Create automated dataset validation.

Minimum dataset checks:

```text
missing files
invalid annotations
duplicate samples
class imbalance
train/validation/test leakage
corrupted frames
invalid bounding boxes
invalid keypoints
temporal annotation errors
```

## Phase 1.5 — DATASET VERIFICATION GATE

Stop before Phase 2.

Evaluate:

- dataset quality
- class balance
- sequence coverage
- annotation quality
- train/test separation
- whether the dataset is sufficient for transfer learning
- whether synthetic data is realistic enough
- whether additional real webcam footage is required

Run quantitative dataset analysis.

Then ask:

> What is your confidence from 0–100 that the dataset and experiment definition are sufficient for the next phase?

Then ask:

> Is there a better dataset-generation strategy, annotation strategy, augmentation strategy, or data split strategy than the current one?

Do not proceed until the user approves or the agent has clearly documented why the current approach is sufficient.

---

# 6. PHASE 2 — COMPUTER VISION PERCEPTION

Implement and train/fine-tune the perception pipeline.

Initial candidates:

### Object detection
YOLO26

### Pose
RTMPose

### Hands
MediaPipe Holistic/Hands

### Tracking
OC-SORT

Use transfer learning where applicable.

Build:

```text
Camera
 ↓
Object Detection
 ↓
Pose
 ↓
Hands
 ↓
Tracking
 ↓
Synchronized Perception Output
```

Implement temporal synchronization between all perception streams.

The output must contain:

```text
timestamp
person ID
object IDs
object classes
bounding boxes
pose landmarks
landmark confidence
hand landmarks
tracking state
detection confidence
```

Build evaluation scripts.

Measure:

- detection precision
- detection recall
- mAP
- pose accuracy
- hand landmark quality
- tracking consistency
- FPS
- latency
- memory
- failure rate

## Phase 2.5 — PERCEPTION VERIFICATION GATE

Benchmark the selected models against at least two credible alternatives wherever practical.

Determine:

> Is YOLO26 actually the best detector for this dataset and hardware?

> Is RTMPose actually the best pose model?

> Is MediaPipe actually the best hand solution?

> Is OC-SORT actually the best tracker?

If another model provides a materially better accuracy/latency/reliability tradeoff, replace the original model.

Perform ablation where useful.

Ask:

> What is your confidence from 0–100 that the selected perception stack is the best practical choice for this project?

Then ask:

> Is there a better alternative for any component, and why should we or should we not replace it?

Do not proceed without recording the decision.

---

# 7. PHASE 3 — HUMAN ACTIVITY RECOGNITION

Build the actual HAR system.

Start with:

```text
Baseline:
LSTM / GRU
```

Then evaluate:

```text
TCN
ST-GCN
CTR-GCN
```

CTR-GCN is the initial preferred production candidate.

Build normalized skeleton features:

```text
joint positions
joint angles
joint velocities
joint accelerations
relative joint distances
body-root-relative coordinates
confidence values
```

Build object interaction features:

```text
hand → object distance
wrist → object distance
object proximity
relative motion
contact/proximity state
object identity
object trajectory
```

Then implement:

```text
Skeleton Features
        +
Object Features
        ↓
Feature Fusion
        ↓
CTR-GCN
        ↓
TCN
        ↓
Action Probability
```

Train using transfer learning whenever useful.

Evaluate:

- accuracy
- precision
- recall
- macro-F1
- confusion matrix
- temporal detection delay
- robustness to speed changes
- robustness to irrelevant movements
- false positive rate

## Phase 3.5 — HAR VERIFICATION GATE

Compare:

- LSTM/GRU
- TCN
- ST-GCN
- CTR-GCN
- other credible lightweight alternatives if justified

Evaluate skeleton-only versus:

```text
Skeleton
Skeleton + Hands
Skeleton + Objects
Skeleton + Hands + Objects
```

Determine whether TCN actually improves the production system or simply adds latency.

Select the smallest model that satisfies the required accuracy and latency.

Ask:

> What is your confidence from 0–100 that the selected HAR architecture is the best practical deployment choice?

Then ask:

> Is there a better HAR architecture or feature representation that should replace the current one?

Do not proceed until the result is documented.

---

# 8. PHASE 4 — EXPERIMENT VALIDATION AND APPLICATION LOGIC

Convert action recognition into experiment understanding.

Implement a deterministic FSM representing the predefined experiment.

Example:

```text
START
 ↓
STEP 1
 ↓
STEP 2
 ↓
STEP 3
 ↓
STEP 4
 ↓
...
 ↓
END
```

The FSM must handle:

```text
correct step
skipped step
out-of-order step
repeated step
unknown action
low-confidence action
timeout
camera interruption
tracking loss
recovery
```

The system must suggest the next expected step.

Example:

```text
CURRENT:
Step 3 completed

NEXT:
Step 4 — Move yellow box

CONFIDENCE:
94%
```

For invalid sequences:

```text
WARNING:
Unexpected step detected.

Expected:
Step 4

Detected:
Step 6
```

Implement offline voice alerts.

Implement structured timestamped logs.

Recommended format:

```json
{
  "timestamp": "...",
  "step": 4,
  "action": "move_yellow_box",
  "status": "completed",
  "confidence": 0.94
}
```

Implement video:

```text
local recording
+
IP streaming
```

Keep logging and streaming independent from AI inference so one subsystem failure does not crash the entire application.

## Phase 4.5 — SYSTEM LOGIC VERIFICATION

Test:

- correct sequence
- skipped step
- out-of-order step
- repeated step
- incomplete step
- uncertain recognition
- unknown action
- tracking loss
- camera interruption
- recovery
- restart/recovery

Measure:

- sequence accuracy
- skipped-step detection
- out-of-order detection
- false alerts
- missed alerts
- response latency
- recovery time

Ask:

> What is your confidence from 0–100 that the experiment validation logic behaves correctly under realistic failure cases?

Then ask:

> Is FSM sufficient, or is there a genuine requirement for a neural/probabilistic state model?

Default to FSM unless evidence justifies replacing it.

---

# 9. PHASE 5 — EDGE DEPLOYMENT AND PERFORMANCE ENGINEERING

Convert the trained system into a standalone offline deployment.

Required path:

```text
PyTorch
 ↓
ONNX
 ↓
TensorRT where supported
 ↓
FP16
 ↓
Optimized inference
```

Maintain ONNX Runtime as a practical runtime/fallback where appropriate.

Implement:

- model loading
- warm-up
- asynchronous processing
- frame queues
- bounded buffers
- inference scheduling
- CUDA Graphs where beneficial
- memory reuse
- efficient preprocessing
- efficient postprocessing
- video encoding
- logging without blocking inference

Do not optimize individual components while ignoring end-to-end latency.

Measure:

```text
camera capture latency
preprocessing latency
object detection latency
pose latency
hand latency
tracking latency
HAR latency
FSM latency
logging latency
GUI latency
end-to-end latency
```

Also measure:

```text
FPS
CPU utilization
GPU utilization
RAM
VRAM
startup time
model loading time
thermal stability
long-run stability
```

Benchmark:

```text
FP32
FP16
INT8 if practical
```

FP16 is the initial deployment target.

INT8 must only be adopted if accuracy remains acceptable and measured performance improves meaningfully.

## Phase 5.5 — PERFORMANCE VERIFICATION GATE

Run long-duration tests.

Do not use only short benchmark bursts.

Test:

```text
5 min
15 min
30 min
1 hour+
```

where hardware permits.

Check:

- memory leaks
- queue growth
- FPS degradation
- thermal throttling
- dropped frames
- inference failures
- video corruption
- logging corruption
- GUI instability
- recovery behavior

Ask:

> What is your confidence from 0–100 that the deployment pipeline is stable enough for final validation?

Then ask:

> Is there a better inference configuration, precision, scheduling strategy, buffering strategy, or optimization that should be used?

Only proceed when the system is stable.

---

# 10. PHASE 6 — FINAL VALIDATION AND BENCHMARK

This is the final mandatory phase.

Freeze the architecture before final benchmarking.

Do not change models during the final benchmark unless a catastrophic defect is discovered.

Run the complete system:

```text
Camera
 ↓
Perception
 ↓
Tracking
 ↓
Feature extraction
 ↓
HAR
 ↓
Experiment validation
 ↓
Voice
 ↓
Logging
 ↓
Video recording
 ↓
IP streaming
 ↓
GUI
```

## Final accuracy benchmark

Report:

### Detection

- mAP
- precision
- recall

### Pose

- keypoint accuracy
- failure rate

### HAR

- accuracy
- macro-F1
- precision
- recall
- confusion matrix

### Procedure

- complete-sequence accuracy
- skipped-step recall
- out-of-order recall
- false alarm rate
- missed-event rate
- step detection latency

### System

- end-to-end latency
- sustained FPS
- dropped frames
- CPU usage
- GPU usage
- RAM
- VRAM
- startup time
- recovery time
- long-run stability

## Final robustness tests

Test:

```text
different users
different clothing
different lighting
different action speeds
different camera distances
different camera angles within the fixed-payload constraints
partial occlusion
temporary tracking loss
irrelevant movements
incorrect sequence
skipped sequence
repeated sequence
out-of-order sequence
```

The test set must remain isolated from training.

---

# 11. FINAL MODEL SELECTION RULE

The best model is NOT:

> the model with the highest raw accuracy.

The best model is:

```text
Highest practical reliability
        +
acceptable latency
        +
acceptable compute
        +
stable long-duration operation
        +
low false-alert rate
        +
offline capability
```

A slightly less accurate model may win if it is significantly faster and more stable.

Document every tradeoff.

---

# 12. REQUIRED PROJECT FILE STRUCTURE

Maintain documentation throughout development.

At all times maintain these files:

```text
README.md
AGENT.md
AGENT_REVIEW.md

phase1.md
phase2.md
phase3.md
phase4.md
phase5.md
phase6.md

speed.md
test.md
techstack.md
precision.md
```

You may create additional files when necessary, but these are mandatory.

## README.md

Keep updated with:

- project overview
- current status
- setup
- training
- inference
- deployment
- usage
- architecture
- benchmark summary

## AGENT.md

Maintain:

- current architecture
- current phase
- completed work
- pending work
- decisions
- commands
- known issues
- next action

This must be the primary handoff/state document.

## AGENT_REVIEW.md

After every phase and subphase record:

- what was attempted
- what worked
- what failed
- benchmark results
- model decisions
- rejected alternatives
- unresolved problems
- confidence score
- recommendation for next phase

## phaseN.md

Each phase file must contain:

- objectives
- implementation
- experiments
- results
- decisions
- failures
- verification
- confidence
- next steps

## speed.md

Maintain continuously:

- FPS
- latency
- per-component latency
- end-to-end latency
- GPU utilization
- CPU utilization
- RAM
- VRAM
- model size
- startup time
- throughput
- optimization results

## test.md

Maintain:

- unit tests
- integration tests
- dataset tests
- model tests
- sequence tests
- failure tests
- performance tests
- regression tests
- final validation tests

## techstack.md

Maintain the actual technologies and versions used.

Never leave this as an aspirational list.

## precision.md

Track:

```text
FP32
FP16
INT8
```

including:

- model accuracy
- latency
- memory
- compatibility
- observed degradation
- final selected precision

---

# 13. TRAINING AND DEPLOYMENT SCRIPTS

Create both:

```text
train_windows.bat
```

and

```text
train_linux.sh
```

They must provide a simple entry point for dataset preparation/training.

The scripts should:

1. validate the environment
2. detect available GPU acceleration
3. verify required dependencies
4. verify dataset paths
5. create required directories
6. run the appropriate training stages
7. save checkpoints
8. save logs
9. save metrics
10. perform validation
11. export models
12. clearly report success/failure

Also create appropriate inference/deployment launch scripts.

The Windows script must be usable from Command Prompt/PowerShell.

The Linux script must be executable directly after the appropriate permission is set.

Do not hard-code machine-specific absolute paths.

Support configuration through environment variables and/or configuration files.

---

# 14. REPRODUCIBILITY

Every training run must record:

```text
timestamp
git commit/hash if available
dataset version
dataset size
model
pretrained checkpoint
hyperparameters
batch size
epochs
learning rate
augmentation
hardware
software versions
random seed
metrics
checkpoint path
```

Make experiments reproducible.

Never overwrite the best checkpoint without preserving it.

Use clear naming such as:

```text
runs/
  detector/
  pose/
  har/
  fusion/
  deployment/
```

---

# 15. FAILURE HANDLING

The system must fail gracefully.

Examples:

### Camera unavailable

```text
Camera unavailable
→ retry
→ report status
→ do not crash
```

### Tracking lost

```text
Tracking lost
→ temporarily pause step transition
→ reacquire
→ continue
```

### Low confidence

```text
Low confidence
→ do not advance FSM
→ optionally request confirmation
```

### Unknown action

```text
Unknown action
→ do not force known class
→ log event
```

### Video streaming failure

```text
Streaming failure
→ continue local recording
→ continue AI inference
→ retry stream
```

### Logging failure

```text
Logging failure
→ buffer locally
→ recover
→ never block critical inference indefinitely
```

---

# 16. CODE QUALITY REQUIREMENTS

Write production-quality code.

Requirements:

- modular architecture
- type hints where appropriate
- configuration-driven behavior
- meaningful logging
- clear error handling
- tests
- no unnecessary global state
- no hard-coded experiment logic scattered across the codebase
- no duplicated model-loading code
- clean separation between perception, HAR, FSM, GUI, logging, video, and deployment

The experiment definition should be configurable.

For example:

```text
experiment.yaml
```

should define:

```text
objects
actions
steps
expected transitions
timeouts
confidence thresholds
voice messages
```

Do not hard-code everything into Python source.

---

# 17. CONFIDENCE PROTOCOL

At the end of EVERY phase and EVERY 1.5 verification gate, explicitly report:

```text
Agent Confidence: XX/100
```

Then provide:

```text
Why this confidence:
- ...
- ...
- ...

Remaining uncertainty:
- ...
- ...

Better alternatives considered:
- ...
- ...

Recommendation:
PROCEED / HOLD / REVISE
```

Then ask the user:

> **Do you want to proceed to the next phase, or investigate an alternative?**

Never silently move past a failed verification gate.

---

# 18. DECISION LOG

Every important architectural decision must be recorded.

Use:

```text
Decision:
Selected:
Alternatives:
Evidence:
Accuracy:
Latency:
Memory:
Reliability:
Reason:
Date:
```

Never change a major model without recording why.

---

# 19. NO PREMATURE OPTIMIZATION

Do not begin with low-level optimization.

First establish:

```text
correctness
 ↓
accuracy
 ↓
system integration
 ↓
profiling
 ↓
optimization
 ↓
final benchmark
```

Never optimize a component that has not been profiled.

---

# 20. STARTING ACTION

Before implementing anything:

1. inspect the existing repository
2. inspect available hardware
3. inspect installed software
4. inspect available datasets
5. inspect the current experiment definition
6. identify what already exists
7. avoid rebuilding existing functionality
8. establish the baseline architecture
9. create the documentation files
10. create the project configuration
11. create the training scripts
12. begin Phase 1

Do NOT immediately train models.

First understand the environment and dataset requirements.

At the end of the initial inspection, report:

```text
Repository status
Hardware
Software environment
Dataset status
Current architecture
Missing components
Risks
Phase 1 plan
Agent confidence
```

Then begin Phase 1.

---

# 21. FINAL SUCCESS CONDITION

The project is complete only when the final system can demonstrate:

```text
✓ Offline operation
✓ Fixed-camera video processing
✓ Object recognition
✓ Human pose recognition
✓ Hand interaction recognition
✓ Human activity recognition
✓ Correct experiment sequence validation
✓ Next-step suggestion
✓ Skipped-step detection
✓ Out-of-order detection
✓ Voice alerts
✓ Timestamped structured experiment log
✓ Local video recording
✓ IP video streaming
✓ GUI monitoring
✓ Real-time operation
✓ Stable long-duration execution
✓ Reproducible training
✓ Exported deployment model
✓ Final benchmark
✓ Complete documentation
```

The optional orientation-agnostic 3D HMR challenge remains **PAUSED** unless the user explicitly authorizes its activation after the core system has passed Phase 6.

---

# 22. MOST IMPORTANT RULE

**Do not confuse "technically impressive" with "deployment ready."**

The objective is to build the most reliable practical offline BAS experiment assistant possible within the available hardware and dataset constraints.

Start simple.

Measure.

Validate.

Improve.

Benchmark.

Only then add complexity.

# 30. MASTER PROMPT PERSISTENCE & AGENT OPERATING CONTRACT

## CRITICAL — SAVE AND REUSE THIS MASTER PROMPT

Immediately after reading this master prompt, save an exact copy of it into the repository as:

```text
MASTER_PROMPT.md
```

This file is the **authoritative project specification and agent operating contract**.

Do not rewrite, shorten, summarize, or modify its requirements unless the user explicitly instructs you to do so.

---

## MANDATORY MASTER PROMPT CHECK AFTER EVERY PHASE

Before starting **any phase or subphase**, you MUST:

1. Read `MASTER_PROMPT.md` from the repository.
2. Identify the current phase and verification gate.
3. Re-check all requirements relevant to that phase.
4. Compare the current implementation against the master prompt.
5. Identify missing, incomplete, or contradictory requirements.
6. Continue only after this check.

After completing every phase/subphase:

1. Read `MASTER_PROMPT.md` again.
2. Verify that the implementation still follows it.
3. Update the relevant documentation.
4. Record deviations, if any.
5. Record unresolved requirements.
6. Update `AGENT.md`.
7. Update `AGENT_REVIEW.md`.
8. Report the confidence score.
9. STOP at the verification gate and ask the user whether to proceed.

Use this loop:

```text
READ MASTER_PROMPT.md
        ↓
PLAN
        ↓
IMPLEMENT
        ↓
LIGHTWEIGHT TEST
        ↓
READ MASTER_PROMPT.md AGAIN
        ↓
REQUIREMENT AUDIT
        ↓
DOCUMENT
        ↓
CONFIDENCE SCORE
        ↓
STOP / ASK USER
```

---

## DO NOT HALLUCINATE PROJECT STATE

Never assume that something exists because the master prompt says it should exist.

Verify it in the repository.

For every important claim, distinguish between:

```text
IMPLEMENTED
TESTED
VERIFIED
NOT IMPLEMENTED
NOT TESTED
PENDING USER TRAINING
PENDING BENCHMARK
```

Never report planned functionality as completed functionality.

Never fabricate:

- training results
- accuracy
- FPS
- latency
- benchmark results
- dataset size
- model performance
- successful deployment
- hardware compatibility

---

## REQUIREMENT TRACEABILITY

Maintain a requirement checklist in `AGENT.md`.

Every major requirement from `MASTER_PROMPT.md` must map to:

```text
Requirement
→ Implementation file/component
→ Test
→ Status
```

Use statuses:

```text
[ ] NOT STARTED
[~] IN PROGRESS
[x] IMPLEMENTED
[T] TESTED
[V] VERIFIED
[P] PENDING USER EXECUTION
```

Before declaring Phase 6 complete, every applicable core requirement must be accounted for.

---

## PHASE BOUNDARY RULE

You are NOT allowed to silently move to the next phase.

At the end of each phase:

```text
Implementation
      ↓
Verification subphase
      ↓
Master prompt audit
      ↓
Documentation update
      ↓
Confidence XX/100
      ↓
ASK USER
      ↓
Next phase only after approval
```

If a verification gate reveals a major problem:

```text
DO NOT PROCEED
        ↓
DOCUMENT PROBLEM
        ↓
PROPOSE FIX / ALTERNATIVES
        ↓
ASK USER
```

---

## LIGHTWEIGHT EXECUTION ONLY

Remember that this agent environment is for **code creation and validation**, not heavy model training.

Create all training and benchmarking infrastructure, but do not execute expensive jobs.

Use lightweight smoke tests wherever possible.

The actual heavy training will be performed by the user using the generated:

```text
train_windows.bat
train_linux.sh
```

---

## FINAL RULE

Treat `MASTER_PROMPT.md` as the project's **single source of truth**.

If your memory, assumptions, previous reasoning, or current task context conflicts with `MASTER_PROMPT.md`, stop and resolve the conflict using the master prompt and explicit user instructions.

**Never rely on memory when the repository contains the authoritative specification.**

Before every phase:

> READ → CHECK → IMPLEMENT → TEST → RE-READ → AUDIT → DOCUMENT → ASK
