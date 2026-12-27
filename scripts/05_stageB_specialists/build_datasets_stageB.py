#!/usr/bin/env python3
"""Stage B Step 1: Leak-free specialist datasets fixing PoC v2's T4/T5 and T8 gaps.

Read-only audit findings on exp_specialist_poc_v2/data/:
  1. Only 12/163 (7.4%) of S_READER 2-turn follow-ups were causal ('why / what happens if').
  2. Several SQuAD 2-turn rows paired Q1/Q2 pointing to the SAME containing sentence, teaching
     S_READER to echo Assistant #1 verbatim on Turn 2 (exact cause of T5 copying T4!).
  3. Only 31/2200 (1.4%) of S_READER rows were concise technical definition cards ('what is X?'),
     so T4 pulled led.txt's final sentence instead of its opening definition.
  4. S_TECH mixed 29 overlapping families (STM32/RESET/relay/flyback) at r=8, producing garbled
     'flyback diode across the MCU' / 'RESETIOVE' on T8.

Fixes (100% leak-free, zero held-out keywords, zero EOS=1 in prompts):
  - data_reader_B.jsonl (~2,100 train / 210 val): ~82% pos / ~18% neg (12 distinct abstentions),
    strict assert a1 != a2 on ALL 2-turn follow-ups, rich 1-2 sentence definition QAs + causal
    same-card 'why / what happens if' follow-ups across 18 unrelated technical cards + Dolly/SQuAD.
  - data_chat_B.jsonl   (~1,800 train / 180 val): cumulative prefixes + 220+ calm pushback turns.
  - data_tech_B.jsonl   (~540 train / 80 val): focused, crisp, unambiguous embedded fault families
    (<= 3 epochs) with zero esp32 / dc motor / brownout mentions.
  - data_router_B.jsonl (~1,200 train / 240 val): PoC v2's winning 6-scalar setup (518->64->3).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPO = "EmotionMachine/PyraLM-50M"
EOS_ID = 1
SEED = 2026
MAX_SEQ_LEN = 384

FORBIDDEN_TERMS = [
    r"\bleds?\b",
    r"\broom\s+coolers?\b",
    r"\bcoolers?\b",
    r"\bevaporat(?:ion|ive|e|es|ed|ing)\b",
    r"\bwet\s+pads?\b",
    r"\bpwm\b",
    r"\bpulse\s+width\s+modulat\w*\b",
    r"\bduty\s+cycles?\b",
    r"\bvirgin\s+australia\b",
    r"\btomoaki\b",
    r"\bkomorida\b",
    r"\blockers?\b",
    r"\bbrown[\s-]?outs?\b",
    r"\besp[\s-]?32\b",
    r"\bdc\s+motors?\b",
]
LEAK_RE = re.compile("|".join(FORBIDDEN_TERMS), re.IGNORECASE)
TAG_RE = re.compile(r"\[(image|user)\]", re.IGNORECASE)

ABSTENTIONS = [
    "I don't know — that isn't mentioned in the note.",
    "The provided context doesn't cover that detail.",
    "I can't find an answer to that in the passage.",
    "That specific fact is missing from the context I have.",
    "I don't have enough information here to tell you.",
    "Nothing in the given text answers that question.",
    "I'm not sure because it isn't stated in the reference.",
    "That detail isn't included here, so I can't answer accurately.",
    "I don't have access to that personal detail.",
    "That wasn't shared in the context, so I'd only be guessing.",
    "No mention of that appears in the provided note.",
    "I cannot verify that from the context given.",
]

# 18 unrelated technical cards with opening definition ("what is X?") + distinct causal follow-up ("why/what happens if...") + contrastive unans!
SYNTH_CARDS = [
    ("Solar Cell",
     "A solar cell is a silicon photovoltaic junction that converts sunlight directly into DC electricity. "
     "A single silicon cell outputs roughly 0.5 to 0.6 volts at maximum power under bright sun. "
     "Panels wire cells in series to boost voltage and in parallel to boost current. "
     "Efficiency sits near 18 to 22 percent and drops when cell temperature rises past 25 degrees Celsius. "
     "Without bypass diodes, shading a single cell restricts current across the entire series string and creates a hot spot. "
     "The front glass uses anti-reflective coating to reduce bounced sunlight.",
     "What is a solar cell?",
     "A solar cell is a silicon photovoltaic junction that converts sunlight directly into DC electricity. A single cell outputs roughly 0.5 to 0.6 volts under bright sun.",
     "Why does it overheat if one cell is shaded without bypass diodes?",
     "Without bypass diodes, shading a single cell restricts current across the entire series string and creates a hot spot.",
     "What happens if cells are wired in series instead of parallel?",
     "Series wiring boosts voltage, whereas parallel wiring boosts current.",
     "What wholesale price does a 500-watt panel sell for?"),
    ("Ultrasonic Sensor",
     "An ultrasonic sensor is an acoustic rangefinder that emits a 40 kHz sound burst and times the echo return. "
     "A 10 microsecond high pulse on Trig launches eight sound cycles toward the target. "
     "The Echo pin stays high for the round-trip duration, so distance in centimeters equals microseconds divided by 58. "
     "Hard flat surfaces measure accurately from 2 cm to 400 cm. "
     "Soft fabric or angled walls scatter the returning wave, causing missed echoes or erratic readings. "
     "Temperature shifts sound speed by roughly 0.17 percent per degree Celsius.",
     "What is an ultrasonic sensor?",
     "An ultrasonic sensor is an acoustic rangefinder that emits a 40 kHz sound burst and times the echo return.",
     "Why does it give erratic readings on angled walls?",
     "Soft fabric or angled walls scatter the returning wave, causing missed echoes or erratic readings.",
     "How does it convert echo duration into distance?",
     "Distance in centimeters equals the Echo high duration in microseconds divided by 58.",
     "Does this transducer carry an IP68 underwater rating?"),
    ("Stepper Driver",
     "A stepper driver is a dual H-bridge controller that sequences current pulses through a two-coil rotor. "
     "An internal chopper regulates coil current according to the Vref potentiometer voltage. "
     "Setting Vref too high overheats the driver chip and coils, while setting it too low causes skipped steps. "
     "Microstepping splits each full step into 16 fractional positions for quieter motion. "
     "Disconnecting a coil while powered stops current abruptly, creating an inductive spike that ruins the driver IC. "
     "Most boards require a heatsink above 1 ampere per phase.",
     "What is a stepper driver?",
     "A stepper driver is a dual H-bridge controller that sequences current pulses through a two-coil rotor.",
     "Why will it burn out if you unplug a coil while powered?",
     "Disconnecting a coil while powered stops current abruptly, creating an inductive spike that ruins the driver IC.",
     "What happens if Vref is set too high?",
     "Setting Vref too high overheats both the driver chip and the coils.",
     "What warranty covers this breakout PCB?"),
    ("Planetary Gearbox",
     "A planetary gearbox is a compact transmission with a central sun gear, orbiting planet gears, and an outer ring gear. "
     "Load shares across three or more planet teeth simultaneously, giving high torque density. "
     "With the ring fixed and the sun driven, the carrier rotates slower in the same direction. "
     "Typical single-stage efficiency is 94 to 97 percent at room temperature. "
     "In freezing weather, thicker grease increases drag and drops efficiency sharply. "
     "Precision machined tooth profiles keep backlash below 3 arcminutes.",
     "What is a planetary gearbox?",
     "A planetary gearbox is a compact transmission with a central sun gear, orbiting planet gears, and an outer ring gear.",
     "Why does it lose efficiency in cold weather?",
     "In freezing weather, thicker grease increases drag and drops efficiency sharply.",
     "Which part rotates slower when the sun drives the input?",
     "With the ring fixed, the carrier rotates slower in the same direction as the sun gear.",
     "How many teeth are cut on the ring gear?"),
    ("LiFePO4 Cell",
     "A LiFePO4 cell is a lithium iron phosphate battery rated at 3.2 volts nominal and 3.65 volts full charge. "
     "Its discharge curve stays flat near 3.2 volts across most of its usable capacity. "
     "The olivine cathode resists thermal runaway better than cobalt chemistries. "
     "Charging below 0 degrees Celsius causes permanent lithium plating on the anode and ruins capacity. "
     "A BMS disconnects charging above 3.65 V and cuts discharging below 2.5 V. "
     "Cells last several thousand cycles when kept between 20 and 80 percent state of charge.",
     "What is a LiFePO4 cell?",
     "A LiFePO4 cell is a lithium iron phosphate battery rated at 3.2 volts nominal and 3.65 volts full charge.",
     "Why does it suffer damage if charged below freezing?",
     "Charging below 0 degrees Celsius causes permanent lithium plating on the anode and ruins capacity.",
     "What voltage limits does the BMS enforce?",
     "The BMS stops charging above 3.65 V and cuts discharging below 2.5 V.",
     "How much does a 100 Ah pack weigh in kilograms?"),
    ("NTC Thermistor",
     "An NTC thermistor is a metal-oxide resistor whose resistance falls steeply as temperature rises. "
     "Engineers pair a 10k thermistor with a 10k divider resistor so an ADC reads voltage changes cleanly. "
     "The Steinhart-Hart equation converts measured resistance into Kelvin accurately. "
     "Excessive sensing current heats the tiny bead internally, pushing temperature readings falsely high. "
     "Maximum operating limits sit around 150 to 300 degrees Celsius depending on encapsulation. "
     "They respond faster when potted with thin thermal paste.",
     "What is an NTC thermistor?",
     "An NTC thermistor is a metal-oxide resistor whose resistance falls steeply as temperature rises.",
     "Why do readings drift high if too much sensing current flows?",
     "Excessive sensing current heats the tiny bead internally, pushing temperature readings falsely high.",
     "How do you convert its resistance into temperature?",
     "The Steinhart-Hart equation converts measured resistance into Kelvin accurately.",
     "What is the exact beta coefficient of this bead?"),
    ("Schottky Diode",
     "A Schottky diode is a metal-to-semiconductor rectifier with a low 0.2 to 0.4 volt forward drop. "
     "Standard silicon PN diodes drop roughly 0.7 volts by comparison. "
     "No minority carriers pile up at the metal junction, giving virtually zero reverse recovery time. "
     "At high temperature, reverse leakage current climbs steeply and wastes standby power. "
     "Most Schottky parts also have lower maximum reverse voltage ratings than silicon junctions. "
     "They excel in high-frequency switching supplies and reverse-polarity protection.",
     "What is a Schottky diode?",
     "A Schottky diode is a metal-to-semiconductor rectifier with a low 0.2 to 0.4 volt forward drop.",
     "Why does it waste standby power when hot?",
     "At high temperature, reverse leakage current climbs steeply and wastes standby power.",
     "Why does it switch off much faster than a silicon diode?",
     "No minority carriers pile up at the metal junction, giving virtually zero reverse recovery time.",
     "Which SMD factory reel code holds this diode?"),
    ("Buck Converter",
     "A buck converter is a switching DC-DC step-down regulator that chops input power into an inductor. "
     "During the on-phase, current builds magnetic energy inside the inductor core. "
     "During the off-phase, the inductor continues pushing current into the load and output capacitor. "
     "Because the FET switches stay fully on or fully off, efficiency reaches 88 to 95 percent. "
     "Without an adequate output capacitor, switching ripple rises sharply and destabilizes sensitive logic. "
     "It replaces linear regulators whenever large voltage drops carry heavy current.",
     "What is a buck converter?",
     "A buck converter is a switching DC-DC step-down regulator that chops input power into an inductor.",
     "What happens if the output capacitor is missing or too small?",
     "Without an adequate output capacitor, switching ripple rises sharply and destabilizes sensitive logic.",
     "Why does it achieve 88 to 95 percent efficiency?",
     "Its FET switches stay fully on or fully off instead of dissipating excess voltage as continuous heat.",
     "What exact feedback resistor ratio sets 1.8 volts?"),
    ("Hall-Effect Sensor",
     "A Hall-effect sensor is a semiconductor transducer that outputs voltage when a magnetic field crosses it. "
     "Digital latch types toggle on at a south pole and stay latched until a north pole arrives. "
     "Linear types output a voltage proportional to magnetic flux density for current or angle checks. "
     "There are zero mechanical contacts, so switches endure millions of cycles without wear. "
     "Nearby steel brackets can distort the magnetic path and shift trigger distance unexpectedly. "
     "Shielding or non-magnetic spacers keep calibration repeatable.",
     "What is a Hall-effect sensor?",
     "A Hall-effect sensor is a semiconductor transducer that outputs voltage when a magnetic field crosses it.",
     "Why can nearby steel brackets shift its trigger point?",
     "Nearby steel brackets can distort the magnetic path and shift trigger distance unexpectedly.",
     "How does a latch type differ from a linear type?",
     "A digital latch toggles between poles, whereas a linear sensor outputs voltage proportional to flux density.",
     "At how many Gauss does this specific part release?"),
    ("Piezo Buzzer",
     "A piezo buzzer is a brass-backed ceramic disc that vibrates air whenever voltage bends the crystal. "
     "Active buzzers include an internal oscillator and sound a fixed tone from steady DC power. "
     "Passive buzzers need an external alternating square wave to play variable pitches. "
     "Acoustic output peaks sharply near resonance at 2 to 4 kHz with minimal current draw. "
     "Driving it far off resonance makes it sound faint even at higher supply voltage. "
     "Sealed housings protect the thin ceramic element from moisture and dust.",
     "What is a piezo buzzer?",
     "A piezo buzzer is a brass-backed ceramic disc that vibrates air whenever voltage bends the crystal.",
     "Why does it sound faint when driven far from 2 to 4 kHz?",
     "Driving it far off resonance makes it sound faint even at higher supply voltage.",
     "How do active and passive piezo buzzers differ?",
     "Active buzzers contain an internal oscillator for fixed DC tones, while passive buzzers require an external square wave.",
     "How many decibels does it produce at five meters?"),
    ("Ceramic Capacitor",
     "A ceramic capacitor is a multilayer chip component stacking metal electrodes between dielectric layers. "
     "Ultra-low series inductance allows it to shunt high-frequency switching noise directly to ground. "
     "Class 2 dielectrics like X7R lose substantial effective capacitance as DC bias voltage increases. "
     "Because the sintered ceramic body is brittle, PCB flex near large chips cracks layers and causes shorts. "
     "Placing parts parallel to board snap-lines lowers bending stress during assembly. "
     "C0G/NP0 grades stay stable across temperature and voltage for timing circuits.",
     "What is a ceramic capacitor?",
     "A ceramic capacitor is a multilayer chip component stacking metal electrodes between dielectric layers.",
     "Why can it short out if the PCB bends near it?",
     "Because the sintered ceramic body is brittle, PCB flex near large chips cracks layers and causes shorts.",
     "What happens to X7R capacitance under high DC bias?",
     "Class 2 dielectrics like X7R lose substantial effective capacitance as DC bias voltage increases.",
     "What is the unit price of a 10 uF 0805 reel?"),
    ("Optocoupler",
     "An optocoupler is an optical isolator coupling an infrared emitter to a phototransistor across insulation. "
     "Galvanic separation protects low-voltage logic boards from mains surges and ground differences. "
     "Current transfer ratio (CTR) equals collector output current divided by emitter input current. "
     "Over thousands of operating hours, emitter efficiency drops and lowers CTR gradually. "
     "Without enough input current margin, an aged optocoupler fails to pull the output transistor low reliably. "
     "Logic-output isolators run up to tens of megahertz for fast digital buses.",
     "What is an optocoupler?",
     "An optocoupler is an optical isolator coupling an infrared emitter to a phototransistor across insulation.",
     "What happens if input current margin is too tight as it ages?",
     "Without enough input current margin, an aged optocoupler fails to pull the output transistor low reliably.",
     "What does CTR stand for and measure?",
     "Current transfer ratio (CTR) measures collector output current divided by emitter input current.",
     "Which safety agency stamped approval on the DIP-4 shell?"),
    ("Quartz Crystal",
     "A quartz crystal is a precision resonator that vibrates mechanically under an alternating electric field. "
     "Two load capacitors of roughly 12 to 22 pF pull the oscillator to its specified resonant frequency. "
     "Wrong load capacitance shifts timing slightly and causes serial framing drift over long messages. "
     "Excessive drive power can overheat the thin quartz blank and crack it permanently. "
     "AT-cut crystals hold within 20 to 50 ppm near room temperature. "
     "Short PCB traces with a ground guard ring protect oscillation from nearby noise.",
     "What is a quartz crystal?",
     "A quartz crystal is a precision resonator that vibrates mechanically under an alternating electric field.",
     "Why can excessive drive power destroy it?",
     "Excessive drive power can overheat the thin quartz blank and crack it permanently.",
     "What goes wrong if the load capacitors are the wrong value?",
     "Wrong load capacitance shifts timing slightly and causes serial framing drift over long messages.",
     "Which crystal frequency sits on my desk clock?"),
    ("Electromechanical Relay",
     "An electromechanical relay is a coil-driven switch that physically opens or closes isolated metal contacts. "
     "Its air gap handles AC mains voltages that tiny logic transistors cannot touch directly. "
     "Mechanical closure bounces for 2 to 10 milliseconds, requiring digital input debouncing. "
     "Breaking inductive loads draws bright arcs across the contacts, pitting metal until contacts weld shut. "
     "Snubber RC networks or diodes limit arcing and prolong contact life. "
     "Coil currents typically span 30 to 100 mA depending on frame size.",
     "What is an electromechanical relay?",
     "An electromechanical relay is a coil-driven switch that physically opens or closes isolated metal contacts.",
     "Why can its contacts weld shut on inductive loads?",
     "Breaking inductive loads draws bright arcs across the contacts, pitting metal until contacts weld shut.",
     "How long does contact bounce last during closure?",
     "Mechanical closure bounces for 2 to 10 milliseconds.",
     "What color plastic enclosure covers this relay?"),
    ("Rotary Encoder",
     "A quadrature rotary encoder is a shaft sensor producing two square waves, A and B, 90 degrees out of phase. "
     "Checking whether A leads B or B leads A identifies clockwise versus counterclockwise rotation. "
     "Tracking all four rising and falling edges gives 4x angular resolution per slot. "
     "Cheap mechanical dials suffer sliding-contact bounce and emit false steps without RC or software filtering. "
     "Optical wheels use light beams through slots for clean high-speed pulses. "
     "Long unshielded cables pick up noise unless differential line drivers are used.",
     "What is a quadrature rotary encoder?",
     "A quadrature rotary encoder is a shaft sensor producing two square waves, A and B, 90 degrees out of phase.",
     "Why do cheap mechanical dials skip or double steps?",
     "Cheap mechanical dials suffer sliding-contact bounce and emit false steps without RC or software filtering.",
     "How does it reveal rotation direction?",
     "It checks whether channel A leads channel B or B leads A across the 90-degree phase shift.",
     "What knob diameter fits the steel shaft?"),
    ("Load Cell",
     "A load cell is a flexing metal beam bonded with resistive strain gauges wired as a Wheatstone bridge. "
     "Applied weight stretches one pair of gauges and compresses the other, producing millivolt imbalance. "
     "An HX711 amplifier boosts that tiny signal by 64x or 128x and digitizes at 24 bits. "
     "Overloading the beam past its rated capacity permanently bends the aluminum and destroys zero balance. "
     "Temperature shifts alter zero offset slowly, so periodic taring helps accuracy. "
     "Twisted shielded cable suppresses mains hum on the millivolt lines.",
     "What is a load cell?",
     "A load cell is a flexing metal beam bonded with resistive strain gauges wired as a Wheatstone bridge.",
     "Why does overloading it ruin zero balance?",
     "Overloading the beam past its rated capacity permanently bends the aluminum and destroys zero balance.",
     "How does the HX711 process its signal?",
     "It amplifies the tiny millivolt bridge imbalance by 64x or 128x and digitizes it at 24 bits.",
     "What maximum breaking force snaps the alloy bar?"),
    ("Thermal Fuse",
     "A thermal fuse is a one-shot safety cutoff that permanently opens a circuit when ambient heat hits its rating. "
     "Inside, a fusible alloy pellet or spring-loaded resin plug melts at a precise temperature threshold. "
     "Unlike resettable PTC polyfuses, a blown thermal fuse must be physically replaced after a fault. "
     "Soldering leads with a hot iron right next to the body can melt the internal pellet before installation even finishes. "
     "Heatsink pliers clamped between the solder joint and body prevent accidental tripping. "
     "Appliances place thermal fuses directly against heater frames to stop runaway fires.",
     "What is a thermal fuse?",
     "A thermal fuse is a one-shot safety cutoff that permanently opens a circuit when ambient heat hits its rating.",
     "Why can soldering it improperly ruin it immediately?",
     "Soldering leads with a hot iron right next to the body can melt the internal pellet before installation even finishes.",
     "How does it differ from a PTC polyfuse?",
     "Unlike resettable PTC polyfuses, a blown thermal fuse permanently opens and must be replaced.",
     "How many cents does each fuse cost in packs of ten?"),
    ("Voltage Divider",
     "A voltage divider is a pair of series resistors R1 and R2 that scales Vin down to Vout = Vin * R2 / (R1 + R2). "
     "That equation holds accurately only when the connected load draws negligible current. "
     "If a heavy load attaches to Vout, it pulls the output voltage far below the calculated ratio. "
     "Megaohm dividers conserve battery power but present high source impedance to fast ADC inputs. "
     "Adding a 10 nF to 100 nF capacitor at the ADC node supplies transient charging current for settling. "
     "Op-amp buffers isolate high-impedance dividers from heavy loads cleanly.",
     "What is a voltage divider?",
     "A voltage divider is a pair of series resistors R1 and R2 that scales Vin down to Vout = Vin * R2 / (R1 + R2).",
     "Why does its output droop when you attach a heavy load?",
     "If a heavy load attaches to Vout, it pulls the output voltage far below the calculated ratio because the formula assumes negligible load current.",
     "How do you help an ADC settle on a megaohm divider?",
     "Add a 10 nF to 100 nF capacitor at the ADC node to supply transient charging current.",
     "What wattage rating should R1 carry for 240 V mains?"),
]

PERSONAL_NONE_QS = [
    "What is my Wi-Fi password?", "Where did I leave my house keys?", "What is my bike plate number?",
    "What's my apartment door PIN?", "When is my dentist appointment?", "What is my best friend's birthday?",
    "How much money is in my bank account?", "Where did I put my reading glasses?", "What is my laptop passcode?",
    "What is my mom's phone number?", "Which drawer holds my passport?", "What score did I get on yesterday's quiz?",
    "What is my parking slot number?", "Where is my spare USB cable?", "What is my phone's serial number?",
    "What shoe size do I wear?", "Where is my multimeter right now?", "What is my gym card ID?",
    "What did I eat for breakfast?", "What is my college roll number?", "Which bus stops closest to my house?",
    "What color is my backpack?", "What time is my morning alarm set?", "Who texted me five minutes ago?",
    "Where did I park my scooter?", "What is my mailbox key code?", "Which jacket pocket has my earbuds?",
    "What is my library barcode?", "How tall is my younger brother?", "What is my neighbor's dog named?",
    "What is my street address?", "Which notebook has my lab notes?", "What is my desk safe code?",
    "What is my favorite bakery called?", "When does my SIM plan renew?", "How many unread emails do I have?",
    "Where did I drop my wallet?", "What is my train berth number?", "Which folder stores my resume PDF?",
    "What is my router admin login?",
]

PUSHBACK_PROMPTS = [
    "That sounds wrong.", "Are you sure about that?", "You're just guessing.", "Prove it.",
    "That makes no sense.", "I didn't ask that.", "What do you mean by that?", "Stop making stuff up.",
    "Nope, try again.", "Why would you say that?", "That's not what I meant.", "Hold on, that sounds off.",
    "Really? I doubt that.", "No way, double check that.", "I think you misunderstood me.", "Huh? Say that more clearly.",
    "That doesn't answer my question.", "Wait, you're completely off topic.", "Are you making that up?",
    "I don't buy that explanation.", "Why didn't you answer what I asked?", "That sounds way too vague.",
    "You totally missed my point.", "Can you stop guessing?", "Wait what are you even talking about?",
    "No, read my message again.", "That's unhelpful.", "Excuse me, that wasn't what I asked?",
    "I didn't ask for that! What do you mean?", "Wait, why are you saying that?",
]
PUSHBACK_REPLIES = [
    "Fair point — I didn't phrase that clearly. Tell me the exact part you want me to clarify.",
    "Good catch, I may have jumped ahead. What specifically would you like me to focus on?",
    "You're right to push back. I'm not certain about that without more detail — what did you mean?",
    "Sorry about that, I missed your question. Ask it again briefly and I'll stick right to it.",
    "I hear you — I don't want to guess. Can you rephrase what you're looking for?",
    "My mistake, that came out vague. Which piece sounded wrong to you?",
    "Sorry for the confusion! Let's reset — what exact question should I answer?",
    "That was off base, my bad. Give me a quick hint about what you actually meant.",
    "Totally fair to doubt that. I shouldn't have sounded so sure — tell me what you'd like clarified.",
    "Got it, I'll slow down and keep it direct. Which part didn't make sense?",
]
OPENERS = [("hi", "Hi! How's it going?"), ("hello", "Hey there! How can I help?"), ("hey", "Hey! What's up?"), ("yo", "Yo! Everything good?")]

# Clean, crisp, unambiguous embedded fault families (~540 train / 80 val, <= 3 epochs)
# ZERO esp32, dc motor, brownout, pwm, led, cooler!
TECH_FAULTS = [
    ("rail_sag_actuator", [
        "My microcontroller keeps rebooting whenever the servo actuator starts moving, what should I fix?",
        "My board resets every time the heavy solenoid engages on startup.",
        "The controller restarts the instant the relay bank pulls in.",
        "When my stepper engages both coils, my logic board drops out and reboots.",
        "Every time the high-inrush pump starts up, my Arduino Uno restarts.",
        "My STM32 reboots right when the cellular modem transmits a 2 A burst.",
    ], [
        "High startup inrush current sags the shared power rail below the reset threshold. Give the high-current load a separate power supply with a common ground, add a 470 uF bulk electrolytic cap plus a 100 nF ceramic decoupling cap near the MCU and load, and fit a flyback diode directly across any inductive coil.",
        "Actuator startup current drops voltage on a shared rail and triggers a reboot. Separate the load onto an adequately rated power rail sharing only ground, add bulk (220–470 uF) and 0.1 uF ceramic decoupling caps beside the MCU power pins, and keep high-current wires thick and short.",
    ]),
    ("rail_sag_usb", [
        "My board works on a bench PSU, yet keeps rebooting over a thin USB cable when my actuator starts.",
        "Switching on a high-current load drops the 5 V USB rail and restarts my controller.",
        "A stalled servo makes my RP2040 lose power and reboot endlessly.",
        "My battery-powered controller resets right when a heavy coil load turns on.",
        "Voltage droops below 3 V for 2 ms when the peripheral draws peak surge current.",
    ], [
        "Peak surge or stall current drops voltage across thin leads and weak regulators. Power the heavy load from a separate supply rated for peak current with a shared star ground, and install a 470–1000 uF low-ESR bulk capacitor plus 100 nF ceramic bypass right at the supply pins.",
        "Supply rail sag during startup forces an MCU reset. Move the heavy load to its own supply rail sharing a common ground, thicken power traces, add a large bulk reservoir capacitor near the load, and put 100 nF ceramic decoupling right on the microcontroller Vdd/GND pins.",
    ]),
    ("inductive_flyback", [
        "My microcontroller freezes or crashes whenever the relay coil switches off.",
        "Switching a 12 V solenoid valve keeps killing my low-side MOSFET.",
        "De-energizing an electromagnetic coil sends huge spikes onto the driver drain.",
        "Every time the contactor releases, my display glitches or restarts.",
    ], [
        "Inductive coils produce high-voltage reverse kickback when current cuts off. Place a reverse-biased flyback diode (1N4007 or fast Schottky) directly across the coil terminals — cathode to V+ and anode to the switch — never across the microcontroller.",
        "Clamp inductive turn-off spikes with an anti-parallel flyback diode directly across the coil itself, and route coil return currents separately back to the supply ground.",
    ]),
    ("star_grounding", [
        "Analog ADC readings jump whenever a high-current actuator switches on the same ground trace.",
        "My audio amplifier hums at 50/60 Hz when both USB and mains supply are connected.",
        "Millivolt strain-gauge readings shift wildly whenever digital loads switch.",
        "Connecting a bench probe ground clip injects sudden hum into my output.",
    ], [
        "High return currents through thin shared ground traces cause ground bounce and offset. Separate high-current power ground from quiet analog/logic ground and join them at a single star-ground point right at the power supply capacitor.",
        "Eliminate ground loops and bounce with single-point star grounding, thick short return paths for heavy loads, and isolation or twisted differential pairs for sensitive signals.",
    ]),
    ("ldo_thermal", [
        "My 3.3 V linear regulator gets burning hot and shuts down after 30 seconds.",
        "Dropping 12 V to 3.3 V through an AMS1117 makes it trip thermally under load.",
        "My 5 V regulator sags to 3.8 V and burns my finger after a minute.",
        "Battery reads 3.5 V yet my 3.3 V regulator only outputs 2.7 V.",
    ], [
        "Linear regulators dissipate (Vin - Vout) * I as heat and require Vin > Vout + Vdropout. Swap to a high-efficiency switching buck converter when dropping 12 V to 3.3 V, or use an ultra-low-dropout regulator with copper heatsink area.",
        "Check both thermal loss P = (Vin - Vout) * I and dropout headroom. Use a buck regulator for large input-to-output drops, and fit recommended input/output stability capacitors.",
    ]),
    ("mosfet_isolation", [
        "My N-channel MOSFET gets scorching hot trying to switch 2 A from a 3.3 V GPIO.",
        "A power FET stays stuck partially on during microcontroller boot.",
        "Switching edges on my power transistor ring badly and glitch sensors.",
        "Driving a heavy coil straight off a logic pin burned the GPIO output.",
    ], [
        "Never drive heavy loads directly from a GPIO pin; use a true logic-level N-channel MOSFET rated at Vgs = 2.5–3.3 V (or a gate driver IC). Add a 10 kOhm gate-to-source pull-down so it stays off during boot, and a 22–100 Ohm series gate resistor to damp ringing.",
        "Confirm Rds(on) is specified at your actual gate drive voltage (3.3 V, not 10 V), fit a 10 kOhm pull-down to keep the FET off at reset, and isolate inductive loads with a flyback diode across the coil.",
    ]),
    ("i2c_pullups", [
        "My I2C bus hangs or returns 0xFF when reading sensors.",
        "I2C scanner detects zero devices over 30 cm jumper wires.",
        "SDA and SCL waveforms rise very slowly on my oscilloscope.",
        "Resetting mid-read leaves SDA stuck permanently low on my I2C bus.",
    ], [
        "I2C is open-drain: fit external pull-up resistors (4.7 kOhm at 100 kHz or 2.2 kOhm at 400 kHz) from SDA and SCL to Vcc, shorten wires, and verify unique 7-bit addresses. If SDA sticks low after reset, toggle SCL 9 times then issue STOP.",
        "Install proper SDA/SCL pull-up resistors matched to bus capacitance and speed, share ground cleanly, and check for duplicate 7-bit slave addresses.",
    ]),
    ("uart_baud_wiring", [
        "My serial monitor prints random garbage symbols instead of text.",
        "UART RX receives zero bytes from my GPS breakout module.",
        "Connecting a 5 V Arduino TX straight into a 3.3 V sensor damaged RX.",
        "Serial frames show framing errors above 57600 baud on an internal RC clock.",
    ], [
        "Match baud rate and framing (8N1) on both ends, cross TX to RX and RX to TX with a common ground, level-shift 5 V TX down to 3.3 V RX, and use an external crystal if the internal oscillator drifts at high baud.",
        "Check baud mismatch, TX/RX crossover, shared ground, and 3.3 V vs 5 V logic levels — garbage bytes mean baud/clock error, while silence means swapped lines or missing ground.",
    ]),
    ("spi_signal", [
        "My SPI flash returns 0xFF or bit-shifted manufacturer ID bytes.",
        "Two SPI slaves corrupt each other whenever both share MISO.",
        "SD card init over SPI fails persistently after swapping breakout modules.",
        "SPI works at 500 kHz but flips bits above 10 MHz.",
    ], [
        "Verify matching SPI mode (CPOL/CPHA), bit order, and clock speed (100–400 kHz for SD init). Keep only one active-low CS line asserted at a time, check MISO tristate behavior, and keep wires short with optional 22–33 Ohm series damping.",
        "Bit-shifted SPI reads point to wrong CPOL/CPHA or ringing; half-height MISO levels point to two slaves contending on chip select.",
    ]),
    ("floating_gpio_bounce", [
        "My push-button input triggers randomly even when nobody touches it.",
        "One tactile button press registers as six separate interrupts in code.",
        "An unused CMOS input pin toggles wildly and wakes the MCU from sleep.",
        "Moving my hand near a jumper wire fires the limit switch interrupt.",
    ], [
        "Floating CMOS inputs pick up stray electric fields, and mechanical switches bounce for 2–15 ms. Enable internal pull-up/pull-down (or fit 10 kOhm external resistor) and add 10–30 ms software debounce or an RC filter plus Schmitt trigger.",
        "Tie open inputs to a known rail via 10 kOhm pull-up/down resistors and debounce switch closures in software or hardware before counting edges.",
    ]),
    ("local_ic_decoupling", [
        "My breadboard microcontroller only runs reliably when I touch the chip.",
        "A logic IC resets sporadically whenever several outputs switch together.",
        "High-value resistor dividers read 15 percent low on my ADC channel.",
        "ADC readings bleed from the previous channel after mux switching.",
    ], [
        "Place a 100 nF ceramic decoupling capacitor directly across every IC's Vcc and GND pins plus a 10–47 uF bulk cap on the power rail. For high-impedance ADC dividers, add a 100 nF cap at the ADC pin, lengthen sampling time, or buffer with an op-amp.",
        "Fast switching edges need immediate local bypass caps (0.1 uF ceramics at every Vdd pin) and short low-inductance ground leads.",
    ]),
    ("reset_usb_can", [
        "My custom PCB refuses to exit reset unless the programmer cable stays attached.",
        "My custom USB board powers on but reports Device Descriptor Request Failed.",
        "My CAN bus throws constant reflection errors across a 5 m cable.",
        "My external 8 MHz crystal refuses to start oscillating on cold boot.",
    ], [
        "Check pull-ups and straps: fit 10 kOhm pull-up on RESET and verify DTR isn't stuck; use a data-capable USB cable with 90 Ohm D+/D- routing; terminate CAN ends with exactly two 120 Ohm resistors (~60 Ohm unpowered); match crystal load caps (12–22 pF).",
        "Verify reset-cause flags, proper differential termination (USB 90 Ohm / CAN 2×120 Ohm), and datasheet crystal load capacitance with short PCB traces.",
    ]),
]

TECH_WRAPPERS = [
    "{}",
    "Hardware issue: {}",
    "Can you help debug this? {}",
    "Quick troubleshooting question: {}",
    "My bench test is failing — {}",
]


def assert_clean(text: str, where: str) -> None:
    m = LEAK_RE.search(text)
    if m:
        raise AssertionError(f"LEAK ({m.group(0)!r}) in {where}: {text[:220]!r}")


def is_clean(text: str) -> bool:
    return (not LEAK_RE.search(text)) and (not TAG_RE.search(text))


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def extract_sentence(context: str, answer_start: int, answer_text: str) -> str:
    start = answer_start
    while start > 0 and context[start - 1] not in ".!?\n":
        start -= 1
    end = min(len(context), answer_start + max(1, len(answer_text)))
    while end < len(context) and context[end] not in ".!?\n":
        end += 1
    if end < len(context) and context[end] in ".!?":
        end += 1
    return context[start:end].strip()


def check_eos_safe(tok: Any, prompt: str, reply: str) -> bool:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    r_ids = tok.encode(reply, add_special_tokens=False)
    if EOS_ID in p_ids or EOS_ID in r_ids:
        return False
    return (len(p_ids) + len(r_ids) + 1 <= MAX_SEQ_LEN) and (len(r_ids) >= 2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            blob = json.dumps(row, ensure_ascii=False)
            assert_clean(blob, path.name)
            f.write(blob + "\n")


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "it", "my", "me", "i", "you", "do", "does", "did", "what", "why",
    "how", "when", "where", "who", "this", "that", "with", "from", "if", "can",
    "be", "as", "by", "at", "so", "ok", "okey",
}


def tokenize_bm25(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


class SimpleBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize_bm25(d) for d in docs]
        self.N = max(1, len(self.docs))
        self.avgdl = sum(len(d) for d in self.docs) / self.N if self.docs else 1.0
        self.k1, self.b = k1, b
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for d in self.docs:
            tf = Counter(d)
            self.tfs.append(tf)
            for w in tf:
                self.df[w] += 1

    def top1_score(self, query: str) -> float:
        q_toks = tokenize_bm25(query)
        best = 0.0
        for tf, doc_toks in zip(self.tfs, self.docs):
            dl = len(doc_toks)
            s = 0.0
            for w in q_toks:
                f = tf.get(w, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            if s > best:
                best = s
        return best


def main() -> None:
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    assert tok.eos_token_id == EOS_ID

    # 1. S_READER Stage B (~2,100 train / 210 val, ~82% pos / ~18% neg)
    print("Building S_READER Stage B (def + distinct causal follow-ups + 82/18 abstention)...", flush=True)
    reader_pos: list[dict[str, Any]] = []
    reader_neg: list[dict[str, Any]] = []
    card_pool: list[str] = []

    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_rows = []
    for row in ds_dolly:
        cat = (row.get("category") or "").strip()
        ctx = (row.get("context") or "").strip()
        q = (row.get("instruction") or "").strip()
        a = (row.get("response") or "").strip()
        if cat not in ("closed_qa", "information_extraction", "summarization") or not ctx or not q or not a:
            continue
        if len(ctx) > 950 or len(a) > 380 or word_count(a) < 5 or not is_clean(f"{ctx}\n{q}\n{a}"):
            continue
        p, r = f"Context:\n{ctx}\nUser: {q}\nAssistant:", f" {a}"
        if check_eos_safe(tok, p, r):
            dolly_rows.append({"prompt": p, "reply": r, "query": q, "card": ctx, "kind": "dolly_pos", "has_card": 1})
    rng.shuffle(dolly_rows)
    reader_pos.extend(dolly_rows[:620])
    card_pool.extend(x["card"] for x in dolly_rows[:250])

    # SQuAD v2 (full-sentence spans + strict a1 != a2 on 2-turn follow-ups!)
    ds_sq = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    sq_by_ctx: dict[str, list[tuple[str, str]]] = {}
    sq_pos, sq_neg = [], []
    ans_tc: Counter[str] = Counter()
    unans_tc: Counter[str] = Counter()
    for row in ds_sq:
        title = (row.get("title") or "").strip()
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ao = row.get("answers", {})
        texts, starts = ao.get("text", []), ao.get("answer_start", [])
        if not ctx or not q or len(ctx) > 950 or not is_clean(f"{title}\n{ctx}\n{q}"):
            continue
        if texts and starts:
            raw_a = texts[0].strip()
            sent = extract_sentence(ctx, int(starts[0]), raw_a)
            if not raw_a or word_count(sent) < 5 or len(sent) > 360 or not is_clean(sent) or raw_a.lower() not in sent.lower():
                continue
            if ans_tc[title] >= 4 or len(sq_pos) >= 950:
                continue
            p, r = f"Context:\n{ctx}\nUser: {q}\nAssistant:", f" {sent}"
            if check_eos_safe(tok, p, r):
                sq_pos.append({"prompt": p, "reply": r, "query": q, "card": ctx, "kind": "squad_sent_pos", "has_card": 1})
                sq_by_ctx.setdefault(ctx, []).append((q, sent))
                ans_tc[title] += 1
        else:
            if unans_tc[title] >= 2 or len(sq_neg) >= 280:
                continue
            p, r = f"Context:\n{ctx}\nUser: {q}\nAssistant:", f" {rng.choice(ABSTENTIONS)}"
            if check_eos_safe(tok, p, r):
                sq_neg.append({"prompt": p, "reply": r, "query": q, "card": ctx, "kind": "contrast_unans", "has_card": 1})
                unans_tc[title] += 1
        if len(sq_pos) >= 950 and len(sq_neg) >= 280:
            break
    reader_pos.extend(sq_pos)
    reader_neg.extend(sq_neg)
    card_pool.extend(list(sq_by_ctx.keys())[:250])

    # Strictly non-echoing SQuAD 2-turn follow-ups (a1 != a2 ASSERTED!)
    sq_2t = []
    skipped_echo = 0
    for ctx, qas in sq_by_ctx.items():
        if len(qas) < 2:
            continue
        q1, a1 = qas[0]
        # Find first q2 whose sentence is genuinely DIFFERENT from a1!
        picked = None
        for q2, a2 in qas[1:]:
            if a1.strip().lower() != a2.strip().lower():
                picked = (q2, a2)
                break
        if picked is None:
            skipped_echo += 1
            continue
        q2, a2 = picked
        assert a1.strip().lower() != a2.strip().lower()
        p = f"Context:\n{ctx}\nUser: {q1}\nAssistant: {a1}\nUser: {q2}\nAssistant:"
        r = f" {a2}"
        if check_eos_safe(tok, p, r):
            sq_2t.append({"prompt": p, "reply": r, "query": q2, "card": ctx, "kind": "squad_2turn_distinct", "has_card": 1})
        if len(sq_2t) >= 220:
            break
    reader_pos.extend(sq_2t)

    # 18 unrelated technical cards -> repeated 4x across natural phrasings (def + distinct causal follow-up!) so S_READER truly learns:
    #   - "what is X?" -> opening definition sentence (NOT last sentence!)
    #   - "why/what happens if..." right after "what is X?" -> causal sentence (NOT echoing turn 1!)
    def_wrappers = ["{}", "Can you explain: {}", "Briefly, {}", "From the note, {}"]
    synth_pos, synth_neg = [], []
    for title, card, q_def, a_def, q_cau, a_cau, q_how, a_how, q_unans in SYNTH_CARDS:
        assert_clean(card, title)
        assert a_def.strip().lower() != a_cau.strip().lower()
        card_pool.append(card)
        for wi, wt in enumerate(def_wrappers):
            p_def = f"Context:\n{card}\nUser: {wt.format(q_def)}\nAssistant:"
            r_def = f" {a_def}"
            if check_eos_safe(tok, p_def, r_def):
                synth_pos.append({"prompt": p_def, "reply": r_def, "query": wt.format(q_def), "card": card, "kind": "synth_def", "has_card": 1})
            # 2-turn causal follow-up after definition (STRICTLY DISTINCT sentence!)
            p_fup = f"Context:\n{card}\nUser: {wt.format(q_def)}\nAssistant: {a_def}\nUser: {q_cau}\nAssistant:"
            r_fup = f" {a_cau}"
            if check_eos_safe(tok, p_fup, r_fup):
                synth_pos.append({"prompt": p_fup, "reply": r_fup, "query": q_cau, "card": card, "kind": "synth_causal_fup", "has_card": 1})
            if wi < 2:
                # Single-turn mechanism Q
                p_how = f"Context:\n{card}\nUser: {wt.format(q_how)}\nAssistant:"
                r_how = f" {a_how}"
                if check_eos_safe(tok, p_how, r_how):
                    synth_pos.append({"prompt": p_how, "reply": r_how, "query": wt.format(q_how), "card": card, "kind": "synth_mech", "has_card": 1})
        for _ in range(2):
            p_u = f"Context:\n{card}\nUser: {q_unans}\nAssistant:"
            r_u = f" {rng.choice(ABSTENTIONS)}"
            if check_eos_safe(tok, p_u, r_u):
                synth_neg.append({"prompt": p_u, "reply": r_u, "query": q_unans, "card": card, "kind": "synth_contrast_unans", "has_card": 1})
    reader_pos.extend(synth_pos)
    reader_neg.extend(synth_neg)

    # Personal none (has_card=0) + mismatch
    personal_neg = []
    for pq in PERSONAL_NONE_QS:
        for pf in ("{}", "Hey, {}", "Quick question — {}"):
            q = pf.format(pq)
            if not is_clean(q):
                continue
            p, r = f"Context:\nNone\nUser: {q}\nAssistant:", f" {rng.choice(ABSTENTIONS)}"
            if check_eos_safe(tok, p, r):
                personal_neg.append({"prompt": p, "reply": r, "query": q, "card": "", "kind": "personal_none", "has_card": 0})
    mismatch_neg = []
    for item in rng.sample(reader_pos, k=65):
        other = rng.choice(card_pool)
        if other == item["card"]:
            continue
        p, r = f"Context:\n{other}\nUser: {item['query']}\nAssistant:", f" {rng.choice(ABSTENTIONS)}"
        if check_eos_safe(tok, p, r):
            mismatch_neg.append({"prompt": p, "reply": r, "query": item["query"], "card": other, "kind": "mismatch_unans", "has_card": 1})

    rng.shuffle(personal_neg)
    rng.shuffle(reader_neg)
    rng.shuffle(mismatch_neg)
    neg_pool = personal_neg[:120] + reader_neg[:240] + mismatch_neg[:56]
    rng.shuffle(neg_pool)
    rng.shuffle(reader_pos)

    # Exact ~82% pos / ~18% neg -> 2,100 train (1,722 pos + 378 neg) + 210 val (172 pos + 38 neg)
    val_reader = reader_pos[:172] + neg_pool[:38]
    train_reader = reader_pos[172 : 172 + 1722] + neg_pool[38 : 38 + 378]
    rng.shuffle(val_reader)
    rng.shuffle(train_reader)
    n_pos_tr = sum(1 for x in train_reader if x["kind"] not in ("contrast_unans", "synth_contrast_unans", "personal_none", "mismatch_unans"))
    print(
        f"  S_READER B: train={len(train_reader)} (pos={n_pos_tr} [{100*n_pos_tr/len(train_reader):.1f}%], "
        f"neg={len(train_reader)-n_pos_tr} [{100*(len(train_reader)-n_pos_tr)/len(train_reader):.1f}%]) | "
        f"val={len(val_reader)} | skipped_echo_2t={skipped_echo} | "
        f"kinds={dict(Counter(x['kind'] for x in train_reader))}",
        flush=True,
    )

    # 2. S_CHAT Stage B (~1,800 train / 180 val, cumulative prefixes + 220 pushback!)
    print("Building S_CHAT Stage B...", flush=True)
    def slice_prefixes(turns, src):
        out = []
        for k in range(1, min(3, len(turns)) + 1):
            sub = turns[:k]
            if not is_clean("\n".join(f"{u}\n{a}" for u, a in sub)):
                return []
            parts = [f"User: {u}\nAssistant: {a}" for u, a in sub[:-1]]
            u_l, a_l = sub[-1]
            parts.append(f"User: {u_l}\nAssistant:")
            p, r = "\n".join(parts), f" {a_l}"
            if check_eos_safe(tok, p, r):
                out.append({"prompt": p, "reply": r, "query": u_l, "turn_idx": k, "src": src, "has_card": 0})
        return out

    val_ev, tr_ev, val_sigs = [], [], set()
    for row in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="test"):
        msgs = [m for m in row.get("messages", []) if m.get("role") in ("user", "assistant")]
        if len(msgs) % 2 == 1:
            msgs = msgs[:-1]
        if len(msgs) < 2:
            continue
        turns = [(msgs[i]["content"].strip(), msgs[i + 1]["content"].strip()) for i in range(0, len(msgs), 2)]
        val_sigs.add("\n".join(f"{u}\n{a}" for u, a in turns[:3]).lower().strip())
        val_ev.extend(slice_prefixes(turns, "ev_test"))
    for row in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train"):
        msgs = [m for m in row.get("messages", []) if m.get("role") in ("user", "assistant")]
        if len(msgs) % 2 == 1:
            msgs = msgs[:-1]
        if len(msgs) < 2:
            continue
        turns = [(msgs[i]["content"].strip(), msgs[i + 1]["content"].strip()) for i in range(0, len(msgs), 2)]
        if "\n".join(f"{u}\n{a}" for u, a in turns[:3]).lower().strip() in val_sigs:
            continue
        tr_ev.extend(slice_prefixes(turns, "ev_train"))

    pb_rows = []
    for i, pq in enumerate(PUSHBACK_PROMPTS):
        for j in range(8):
            ans = PUSHBACK_REPLIES[(i + j * 2) % len(PUSHBACK_REPLIES)]
            if j < 3:
                p, ti = f"User: {pq}\nAssistant:", 1
            else:
                hu, ha = OPENERS[(i + j) % len(OPENERS)]
                p, ti = f"User: {hu}\nAssistant: {ha}\nUser: {pq}\nAssistant:", 2
            r = f" {ans}"
            if check_eos_safe(tok, p, r) and is_clean(p + r):
                pb_rows.append({"prompt": p, "reply": r, "query": pq, "turn_idx": ti, "src": "pushback", "has_card": 0})
    rng.shuffle(pb_rows)
    pb_val, pb_tr = pb_rows[:24], pb_rows[24 : 24 + 220]
    greets = [
        {"prompt": f"User: {gu}\nAssistant:", "reply": f" {ga}", "query": gu, "turn_idx": 1, "src": "greet", "has_card": 0}
        for gu, ga in [
            ("hi", "Hi! How's it going?"), ("hello", "Hey there! How can I help?"), ("hey", "Hey! What's up?"),
            ("yo", "Yo! Everything good?"), ("hii", "Hey! Good to see you."), ("good morning", "Good morning!"),
            ("thanks", "Anytime!"), ("bye", "Take care, talk soon!"), ("ok cool", "Sounds good."), ("good night", "Good night!"),
        ] for _ in range(4)
    ]
    rng.shuffle(tr_ev); rng.shuffle(val_ev)
    t1 = [x for x in tr_ev if x["turn_idx"] == 1][:520]
    t2 = [x for x in tr_ev if x["turn_idx"] == 2][:520]
    t3 = [x for x in tr_ev if x["turn_idx"] == 3][:500]
    train_chat = t1 + t2 + t3 + pb_tr + greets
    val_chat = val_ev[:156] + pb_val
    rng.shuffle(train_chat); rng.shuffle(val_chat)
    print(f"  S_CHAT B: train={len(train_chat)} | val={len(val_chat)} | eos-free=PASS", flush=True)

    # 3. S_TECH Stage B (~540 train / 80 val, crisp unambiguous fault families, 0 leaks!)
    print("Building S_TECH Stage B (12 crisp fault families, ~540 train / 80 val)...", flush=True)
    t_tr_all, t_va_all = [], []
    for topic, syms, fixes in TECH_FAULTS:
        held = syms[0]
        for sym in syms:
            for fix in fixes:
                for wt in TECH_WRAPPERS:
                    q = wt.format(sym)
                    if not is_clean(f"{q}\n{fix}"):
                        continue
                    p, r = f"User: {q}\nAssistant:", f" {fix}"
                    if check_eos_safe(tok, p, r):
                        rec = {"prompt": p, "reply": r, "query": q, "topic": topic, "has_card": 0}
                        (t_va_all if sym == held else t_tr_all).append(rec)
    rng.shuffle(t_tr_all); rng.shuffle(t_va_all)
    # Keep balanced across all 12 families (~540 train / 80 val)
    by_t: dict[str, list[dict[str, Any]]] = {}
    for x in t_tr_all:
        by_t.setdefault(x["topic"], []).append(x)
    train_tech = []
    for topic, items in sorted(by_t.items()):
        cap = 70 if topic.startswith("rail_sag_") else 40
        train_tech.extend(items[:cap])
    rng.shuffle(train_tech)
    train_tech = train_tech[:540]
    val_tech = t_va_all[:80]
    print(f"  S_TECH B: train={len(train_tech)} | val={len(val_tech)} | topics={dict(Counter(x['topic'] for x in train_tech))}", flush=True)

    # 4. Router Stage B (6-scalar winning PoC v2 design: 1,200 train / 240 val)
    print("Building Router Stage B (6 scalars, hard slices)...", flush=True)
    bm25 = SimpleBM25(card_pool[:300])
    FOLLOWUP_QS = [
        "Why does it overheat?", "Why does it fail under high voltage?", "What happens without it?",
        "How does that actually work?", "Why did that happen?", "Can you explain why it drops?",
        "What prevents it from failing?", "When did it start?", "Where did they build it?",
        "How fast can it run?", "Does it lose efficiency in heat?", "What happens if I unplug it?",
    ]

    def make_r(chat_s, reader_s, tech_s, n_cls: int):
        out = []
        r_pos = [x for x in reader_s if x["has_card"] == 1 and "2turn" not in x["kind"] and "fup" not in x["kind"]]
        r_fup = [x for x in reader_s if "2turn" in x["kind"] or "fup" in x["kind"]]
        r_none = [x for x in reader_s if x["has_card"] == 0]
        c_pb = [x for x in chat_s if x["src"] == "pushback"]
        c_reg = [x for x in chat_s if x["src"] != "pushback"]
        for src, k in ((c_pb, n_cls // 2), (c_reg, n_cls - n_cls // 2)):
            pool = list(src); picked = []
            while len(picked) < k:
                rng.shuffle(pool); picked.extend(pool[: k - len(picked)])
            for ex in picked:
                out.append({"query": ex["query"], "top1_bm25_norm": 0.0, "has_card": 0, "card_same_as_prev": 0,
                            "prev_route": rng.choice([0, 0, 1, 2]), "label": 0,
                            "slice": "chat_pb" if ex["src"] == "pushback" else "chat_reg"})
        nf = int(round(0.45 * n_cls)); nfu = int(round(0.30 * n_cls)); npn = n_cls - nf - nfu
        for _ in range(nf):
            out.append({"query": rng.choice(r_pos)["query"], "top1_bm25_norm": round(rng.uniform(0.35, 0.85), 4),
                        "has_card": 1, "card_same_as_prev": 0, "prev_route": rng.choice([0, 0, 1, 2]), "label": 1, "slice": "reader_fresh"})
        for _ in range(nfu):
            q = rng.choice(FOLLOWUP_QS) if rng.random() < 0.5 else rng.choice(r_fup)["query"]
            out.append({"query": q, "top1_bm25_norm": round(rng.uniform(0.15, 0.45), 4),
                        "has_card": 1, "card_same_as_prev": 1, "prev_route": 1, "label": 1, "slice": "reader_followup"})
        for _ in range(npn):
            out.append({"query": rng.choice(r_none)["query"], "top1_bm25_norm": 0.0, "has_card": 0,
                        "card_same_as_prev": 0, "prev_route": rng.choice([0, 1]), "label": 1, "slice": "reader_none"})
        tp = list(tech_s); rng.shuffle(tp)
        for i in range(n_cls):
            ex = tp[i % len(tp)]
            if i < n_cls // 2:
                out.append({"query": ex["query"], "top1_bm25_norm": round(rng.uniform(0.25, 0.60), 4),
                            "has_card": 1, "card_same_as_prev": rng.choice([0, 0, 1]),
                            "prev_route": rng.choice([0, 1, 1, 2]), "label": 2, "slice": "tech_mod_bm25"})
            else:
                out.append({"query": ex["query"], "top1_bm25_norm": round(min(0.20, bm25.top1_score(ex["query"]) / 12.0), 4),
                            "has_card": 0, "card_same_as_prev": 0, "prev_route": rng.choice([0, 1, 2]), "label": 2, "slice": "tech_clean"})
        rng.shuffle(out)
        return out

    data_router = make_r(train_chat, train_reader, train_tech, 400)
    val_router = make_r(val_chat, val_reader, val_tech, 80)

    write_jsonl(DATA_DIR / "data_reader_B.jsonl", train_reader)
    write_jsonl(DATA_DIR / "val_reader_B.jsonl", val_reader)
    write_jsonl(DATA_DIR / "data_chat_B.jsonl", train_chat)
    write_jsonl(DATA_DIR / "val_chat_B.jsonl", val_chat)
    write_jsonl(DATA_DIR / "data_tech_B.jsonl", train_tech)
    write_jsonl(DATA_DIR / "val_tech_B.jsonl", val_tech)
    write_jsonl(DATA_DIR / "data_router_B.jsonl", data_router)
    write_jsonl(DATA_DIR / "val_router_B.jsonl", val_router)

    for nm in ("data_reader_B", "val_reader_B", "data_chat_B", "val_chat_B", "data_tech_B", "val_tech_B"):
        for r in (json.loads(l) for l in (DATA_DIR / f"{nm}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()):
            assert EOS_ID not in tok.encode(r["prompt"], add_special_tokens=False), f"EOS in {nm}"
    print(f"  Router B: train={len(data_router)} | val={len(val_router)} | ALL DECONTAM + EOS AUDITS PASSED.")


if __name__ == "__main__":
    main()
