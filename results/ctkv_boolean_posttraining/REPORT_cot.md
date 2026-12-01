## CoT-style evaluation (added after the guideline run)

Same frozen caches and the same 200 questions; the query asks for the reduction chain and the answer is the last field of the generated line (greedy, ≤256 tokens). `direct` repeats the one-token endpoint above. Mean of three seeds, per seed in brackets.

### Query suffix: trace

> Show the work on one line: reduce exactly one operation at a time and write the whole remaining expression after each reduction, separated by =>, ending with True or False. For example, not ( False and True ) is: not False => True

| arm | direct | CoT answer | lenient (last literal anywhere) | fully legal chain | bare literal only | no answer | mean tokens |
|---|---|---|---|---|---|---|---|
| ICL | 85.17 | **69.83** (75.5 / 68.5 / 65.5) | 70.8 | 5.0 | 33.8 | 2.0 | 8 |
| CTKV | 71.33 | **67.50** (77.0 / 69.5 / 56.0) | 69.3 | 3.8 | 29.7 | 3.5 | 16 |
| A | 84.17 | **77.83** (80.5 / 77.5 / 75.5) | 78.3 | 2.0 | 48.8 | 1.2 | 9 |
| B | 86.00 | **55.33** (65.0 / 65.0 / 36.0) | 65.8 | 14.2 | 0.2 | 18.5 | 77 |
| C | 85.33 | **53.83** (63.0 / 62.5 / 36.0) | 65.3 | 15.0 | 0.5 | 20.3 | 83 |

### Query suffix: train

> Give the result. You may show single reductions separated by =>.

| arm | direct | CoT answer | lenient (last literal anywhere) | fully legal chain | bare literal only | no answer | mean tokens |
|---|---|---|---|---|---|---|---|
| ICL | 85.17 | **78.33** (79.5 / 78.5 / 77.0) | 79.3 | 0.0 | 73.5 | 1.5 | 17 |
| CTKV | 71.33 | **67.83** (76.0 / 64.5 / 63.0) | 71.3 | 0.0 | 60.8 | 4.5 | 31 |
| A | 84.17 | **83.33** (82.5 / 84.5 / 83.0) | 83.3 | 0.0 | 99.3 | 0.0 | 2 |
| B | 86.00 | **58.50** (54.0 / 76.0 / 45.5) | 77.7 | 21.2 | 0.5 | 28.8 | 82 |
| C | 85.33 | **59.00** (52.0 / 76.5 / 48.5) | 77.7 | 20.8 | 0.8 | 30.5 | 85 |

### Paired contrasts (CoT answer; 95% paired bootstrap over seeds and question IDs; per seed in brackets)

| contrast | trace suffix | train suffix |
|---|---|---|
| C − B, both CoT | **-1.50** [-5.83, +3.00] (-2.0 / -2.5 / +0.0) | **+0.50** [-4.83, +5.50] (-2.0 / +0.5 / +3.0) |
| B − A, both CoT | **-22.50** [-38.50, -9.17] (-15.5 / -12.5 / -39.5) | **-24.83** [-39.17, -9.33] (-28.5 / -8.5 / -37.5) |
| B − ICL, both CoT | **-14.50** [-29.00, -1.67] (-10.5 / -3.5 / -29.5) | **-19.83** [-34.33, -3.00] (-25.5 / -2.5 / -31.5) |
| C − ICL, both CoT | **-16.00** [-29.50, -4.00] (-12.5 / -6.0 / -29.5) | **-19.33** [-33.17, -3.00] (-27.5 / -2.0 / -28.5) |
| A − ICL, both CoT | **+8.00** [+1.67, +14.00] (+5.0 / +9.0 / +10.0) | **+5.00** [-0.33, +10.00] (+3.0 / +6.0 / +6.0) |
| CTKV − ICL, both CoT | **-2.33** [-10.50, +5.33] (+1.5 / +1.0 / -9.5) | **-10.50** [-18.00, -2.67] (-3.5 / -14.0 / -14.0) |
| ICL: CoT − direct | **-15.33** [-22.50, -8.50] (-11.0 / -16.5 / -18.5) | **-6.83** [-11.33, -2.50] (-7.0 / -6.5 / -7.0) |
| CTKV: CoT − direct | **-3.83** [-10.00, +3.67] (-5.5 / +1.5 / -7.5) | **-3.50** [-8.50, +1.00] (-6.5 / -3.5 / -0.5) |
| A: CoT − direct | **-6.33** [-13.00, +0.00] (-0.5 / -9.0 / -9.5) | **-0.83** [-3.83, +2.67] (+1.5 / -2.0 / -2.0) |
| B: CoT − direct | **-30.67** [-46.50, -17.50] (-22.5 / -22.0 / -47.5) | **-27.50** [-41.33, -12.00] (-33.5 / -11.0 / -38.0) |
| C: CoT − direct | **-31.50** [-48.00, -17.50] (-21.5 / -24.0 / -49.0) | **-26.33** [-39.50, -11.00] (-32.5 / -10.0 / -36.5) |
| best SFT CoT (B) − ICL direct | **-29.83** [-47.00, -16.17] (-21.5 / -20.0 / -48.0) | **-26.67** [-41.17, -10.00] (-32.5 / -9.0 / -38.5) |
