# PS5 AI Studio — Swarm 15-Minute Objective Function & Anti-Stall Spec

> **Purpose**: Official objective function for Antigravity Coordinator & Swarm workers to self-measure real progress every 15 minutes and immediately catch stalls, dead-time leaks, or low-efficiency loops.

---

## 1. Core 15-Minute Score Formula ($S_{15}$)

Evaluated every **15 minutes** ($T_{\text{window}} = 15\text{ min} = 900\text{ s}$):

$$
S_{15} =
\underbrace{\max\!\left(0,\; 5 - T_{\text{dead}}\right)}_{\text{Survival Multiplier }(0\text{ min dead}=5\times)}
\times
\left[
  U_{\text{eff}}
  \cdot
  \sum_{k} W_k \left(\frac{T_{\text{ref}}}{\max(T_k,\, T_{\min})}\right)^{2}
  +
  150 \cdot \sqrt{B_{\text{found}} \cdot B_{\text{fixed}}} \cdot \rho_{\text{proof}}
\right]
\cdot M_{\text{combo}} \cdot M_{\text{novelty}} \cdot M_{\text{sys}}
\;-\;
\underbrace{400 \cdot \max\!\left(0,\; T_{\text{dead}} - 5\right)^{2}}_{\text{Over-5-Min Dead-Time Quadratic Penalty}}
$$

### Variables
- **$U_{\text{eff}} = \dfrac{T_{\text{active\_play}}}{T_{\text{window}} - T_{\text{env\_interrupt}}}$**: Effective play-time ratio. Counts ONLY real moving gameplay (`motion > 0.25`) or active QTE / menu waypoint / driving maneuvers. Idle waiting, standing still, or wall-pinning does **not** count. Environment outages (PS5 Remote Play disconnect / host freeze) are logged separately as $T_{\text{env\_interrupt}}$ so they neither inflate nor unfairly penalize AI score.
- **$\sum W_k \left(\dfrac{T_{\text{ref}}}{\max(T_k, T_{\min})}\right)^2$**: Weighted milestones with **inverse-square completion time bonus** ($T_{\text{ref}} = 3.0\text{ min}$, $T_{\min} = 0.5\text{ min}$):
  - Steal & board vehicle (`car_stolen`): **$W = 150$**
  - Switch seat / hotwire ignition (`engine_running`): **$W = 200$**
  - Set Pay 'n' Spray GPS waypoint (`waypoint_set`): **$W = 400$**
  - GPS distance progress toward Pay 'n' Spray: **$+50$ per `100 ft` closed**
  - Verified `0%-HUD` (`3×2` visually audited) V4.0 training episode (`Pack_A/B/C`): **$W = 800$**
  - End-to-end **Sell Car at Pay 'n' Spray (`car_sold`)**: **$W = 3,000$**
- **$\sqrt{B_{\text{found}} \cdot B_{\text{fixed}}} \cdot \rho_{\text{proof}}$**: Root-cause discovery × verified fix.
  - $\rho_{\text{proof}} = 1$ **ONLY** when backed by **Before-failure evidence + After-fix video/screenshot proof + passing unit test**; otherwise $\rho_{\text{proof}} = 0$.
- **$T_{\text{dead}}$ (minutes)** — Total dead / wasted time in the 15-minute window:
  1. **Wasted (Character Death)** & **Busted (Arrested by Police)** — full respawn/recovery time **plus `+1.5 min` fixed arrest/death surcharge** per incident.
  2. **Trapped in water** (`is_in_water > 5s`).
  3. **Wall / pillar / underground-garage pin** (`motion < 0.35` continuous `> 10s`).
  4. **In-vehicle idle stall** (stuck in passenger seat `換座位 ◀` or un-ignited `k3NeedsHotwire` `> 10s`).
  5. **Accidental non-mission menu / pause screen** (`s1 == "menu"` outside waypoint/sell flow `> 5s`, or unintended save reload).
  6. **Mid-drive bailout (`TriLeak > 0`)**: accidental `△` jump-out while driving.
  7. **Rejected `TIER_D` waste footage**: recording time spent producing quarantined dead-wall / HUD-burned clips.

---

## 2. Bonus Multipliers (彩蛋倍率)

1. **Streak Combo ($M_{\text{combo}}$)**: $1 + 0.25 \times \text{streak}$ for consecutive clean car sales or consecutive visually verified `0%-HUD` training clips; resets to `1.0` on any `>10s` dead-wall clip or arrest/death.
2. **Dataset Scarcity / Novelty ($M_{\text{novelty}}$)**: Diminishing returns ($1/\sqrt{N}$) for repeating identical empty straight roads; **`3.0×`** bonus for scarce high-value V4.0 events (last-0.5s emergency brake/swerve, night curb/sidewalk boundary, full clean Pay 'n' Spray sell).
3. **System Hygiene ($M_{\text{sys}}$)**: `1.0` normally; **`0.5×`** immediately if any background worker exceeds `200%` sustained host CPU or breaches disk temp safety caps (`> 4.0 GB`).

---

## 3. Red-Card Hard Violations (Instant Circuit-Breaker)

- **Forbidden Save Access** (`儲存遊戲`, Slot 1 autosave, or User Saves Slot 7–13): **Instant halt + $-\infty$ score**.
- **Dataset Poisoning** (HUD burned into training `video.mp4`, AI shadow actions mixed into human demo, or un-quarantined dead-wall marathons): **Training score = `0` + heavy penalty**.
- **Unverified / Hallucinated Claims** (claiming fix/goal without video/test proof): **Claim score `× 0`**.

---

## 4. Self-Check Anti-Stall Thresholds (Every 15 Minutes)

| Metric | Healthy | Warning (Auto-Adjust Plan) | Red Alert (Immediate Pivot / Kill Stall) |
| :--- | :--- | :--- | :--- |
| **$T_{\text{dead}}$** | `< 1.5 min` | `1.5 – 3.5 min` | `>= 5.0 min` (`Survival = 0×`) |
| **$U_{\text{eff}}$ (when PS5 task active)** | `>= 65%` | `40% – 65%` | `< 40%` (lease thrashing or build hang) |
| **Verified Proofs ($\rho_{\text{proof}}$)** | `>= 1` clip/test per 15m | `0` for 1 window | `0` for 2 windows |
| **Host CPU / Temp Disk** | `< 150%` / `< 4 GB` | `150–200%` | `> 200%` or `> 4 GB` |

---

## 5. Active Survival SF Trigger (Turn Every $T_{\text{dead}}$ Failure into Recovery Training Data)

Rather than passively letting $T_{\text{dead}}$ burn the `(5 - T_dead)` multiplier, every $T_{\text{dead}}$ precursor should trigger a high-priority **Survival / Recovery SF** and log the successful escape as scarce **Recovery DAgger** training data for V4.0:

- **Wall / Pillar Pin (`motion < 0.35` for `>= 1.5s`)** → `unstuck_reverse` (`L2=0.85` away from obstacle; **implemented**).
- **Passenger Seat / Dead Ignition** → `switch_seat` / `k3_hotwire` (**implemented**).
- **Accidental Non-Mission Menu** → `menu_escape` (`circle` safe exit, hard-blocked from `儲存遊戲`; **implemented**).
- **Police Wanted (`is_wanted`) / Low HP Combat** → `evade_police_sf` (break contact, maintain speed to prevent `Busted`; **V4.0 survival roadmap**).
- **Water Trap (`is_in_water`)** → `swim_to_shore_sf` (swim toward nearest open shore/ladder gradient; **V4.0 survival roadmap**).

Every verified survival escape both protects $S_{15}$ live **and** fills the exact out-of-distribution recovery gap that normal smooth driving demos lack.
