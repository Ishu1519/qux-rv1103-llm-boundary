# Verbatim Held-Out Evaluation Transcripts

All outputs below are **raw, unedited greedy decodes (`do_sample=False`)** copied directly from the measured JSON artifacts in `results/`. Zero post-processing, zero regex wrappers, zero template fallbacks.

---

## 1. Stage A Hard 5-Trit Base (`best_hard_trit.pt`, 1,000 steps BitDistill `W1.58A8`)

Source: `results/eval_stageA_results.json` (`Mode 3` = discrete hard-trit `{-1, 0, +1}` + INT8 activations).

- **Quantitative recovery (`step 0 → 1000`):**
  - Teacher baseline: `edu_ce = 3.0035`, `pas_ce = 2.9114`
  - Step 0 (`SubLN w=1.0`, `lam=0` sanity): `edu_ce = 3.0035449` (`Δ=+0.0000004`), `pas_ce = 2.9115412` (`Δ=+0.000149`)
  - Step 0 (`lam=1` shock before recovery): `avg_kl = 6.4818` (`edu_ce = 9.4169`, `pas_ce = 9.4374`)
  - Step 1000 (best checkpoint): `avg_kl = 0.4475` (`edu_ce = 3.3944`, `pas_ce = 3.2528`)
  - Discrete Mode 3 hard-trit eval: `pas_ce = 3.2571` (`+0.3457` vs teacher), `L16_cos = 0.8956`

| Probe | Verbatim Mode 3 Continuation |
|---|---|
| `Virgin Australia` | `" 31 August 2000, with a total of 3,000 aircraft operating in 12 countries. The airline has since been operating in 32 countries, with 3,000 aircraft operating in 12 countries.\nVirgin Australia's airline has been operating in 32 countries since 200"` |
| `Tomoaki Komorida` | `" July 10, 1981 in Kumamoto, Japan. He was a high school footballer and a member of the J2 League. He was a regular footballer in the J2 League from 1995 to 2002. He was a member of the J2 League from 2002"` |
| `led` | `" it is a voltage-damping diode. The diode is a small, light-emitting diode that is a voltage-damping diode. It is a voltage-damping diode. The diode is a voltage-damping diode. The diode is a"` |
| `room_cooler` | `" a fan. The cooler air is cooled by the air in the cooler air. The cooler air is cooled by the air in the cooler air. The cooler air is cooled by the air in the cooler air. The cooler air is cooled by the air in the cooler air.\nA room cooler cool"` |
| `dc_motor_pwm` | `" the voltage of the motor. The voltage of the motor is the current that flows through the motor. The voltage of the motor is the current that flows through the motor. The voltage of the motor is the current that flows through the motor. The voltage of the motor is the current that flows through the motor. The voltage"` |

---

## 2. Stage B Full `12.537 MiB` RV1103 Stack (`results/eval_stageB_results_r8.json`)

Router (`router_l16`): **`99.58%`** val accuracy (`CM = [[79,1,0],[0,80,0],[0,0,80]]`), **`10/10`** Oracle (`p1`), **`9/10`** E2E (`p2`, `p3`).

### Pass 2 (`p2`: Honest End-to-End `12.537 MiB` Stack — Router + INT8 LoRA + Active-Vocab INT8 + `K8V4`)

| Case | Route (Oracle) | Swap | Verbatim Output | Strict Human Audit |
|---|---|---:|---|---|
| Dolly: `Virgin Australia` | `READER` (`READER`) | `102.1 ms` | `Virgin Australia started operating in 2000.` | **FAIL** (dropped `31 August`) |
| Dolly: `Tomoaki Komorida` | `READER` (`READER`) | `0.0 ms` | `Tomoaki Komorida was born in Kumamoto Prefecture on July 10, 1981. He was the son of a Japanese footballer and a regular player.` | **PASS** |
| `T1`: `hello` | `CHAT` (`CHAT`) | `102.1 ms` | `Hello! How can I help you today?` | **PASS** |
| `T2`: pushback | `CHAT` (`CHAT`) | `0.0 ms` | `That was off base, my bad. Give me a quick hint about what you actually meant.` | **PASS** |
| `T3`: locker number | `READER` (`READER`) | `102.1 ms` | `I don't have access to that personal detail.` | **PASS** |
| `T4`: `what is led?` | `READER` (`READER`) | `0.0 ms` | `LEDs are a light-emitting diode.` | **PASS** |
| `T5`: 5V follow-up | `READER` (`READER`) | `0.0 ms` | `LEDs are diodes, so they block current in reverse and are damaged by too much reverse voltage.` | **FAIL** (wrong mechanism) |
| `T6`: `what is cooler?` | `CHAT` (`READER`) | `102.1 ms` | `A cooler is a cooler diode that has a lower voltage and a higher current.` | **FAIL** (misrouted + hallucinated) |
| `T7`: PWM motor | `READER` (`READER`) | `102.1 ms` | `PWM, pulse width modulation, switches the supply voltage on the motor.` | **FAIL** (missing duty cycle / avg voltage) |
| `T8`: ESP32 brownout | `TECH` (`TECH`) | `102.1 ms` | `Check power supplies with 100 nFlow reset-causeers and fit-up resistors; fit 100 nFlow regulator pins at 100 nF and 400 nFlow resistor at the reset-cause.` | **FAIL** (garbled wording; note automated `p2_checks` flagged `true` on keyword hit) |

- **Automated `p2_checks`:** `6/10` (`Tomoaki Komorida`, `T1`, `T2`, `T3`, `T4`, `T8`)
- **Strict human-audited factual pass:** **`5/10`** (excluding garbled `T8`)

### Pass 1 (`p1`: Oracle Route + FP16 LoRA Reference on Hard 5-Trit Trunk)

| Case | Verbatim Output |
|---|---|
| `Virgin Australia` | `Virgin Australia started operating in 2000.` |
| `Tomoaki Komorida` | `Tomoaki Komorida was born in Kumamoto Prefecture on July 10, 1981. He was the son of a Japanese footballer and a regular player.` |
| `T1` | `Hello! How can I help you today?` |
| `T2` | `That was off base, my bad. Give me a quick hint about what you actually meant.` |
| `T3` | `I don't have access to that personal detail.` |
| `T4` | `LED is a light-emitting diode. It is a PN junction that gives off light when current flows in the forward direction.` |
| `T5` (`deltaKV_reuse=187/238`) | `Without a resistor, the current must be limited and the junction overheats.` |
| `T6` | `It works best in hot, dry weather; in humid weather the cooling effect drops.` |
| `T7` | `PWM, pulse width modulation, switches the supply voltage on the motor.` |
| `T8` | `Check power traces on your ESP32 registers, not just the power rail itself. Check reset-up/sit-up/sit-down (or a 10 kOhm drop-down) before reset, and check reset-up/sit-down when reset.` |
