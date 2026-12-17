# Hypothesis: the leave-one-out loss of CT-KV does not prevent memorisation through other positions

- Recorded: 2026-11-30
- Status: **not confirmed as the cause of the accuracy drops**. The mechanism was inferred; section 2 lists evidence that is only compatible with it, and section 6 the pilot that tested it.
- Origin: raised while discussing the seed-0 results of the 27 BBH configurations (`results/ctkv_bbh27_head_selection/`).

## 1. Hypothesis

When CT-KV predicts demonstration i during training, it masks the KV entries of i itself (leave-one-out) so that i cannot copy its own answer. But the gradient of the loss on i updates the KV entries of the other demonstrations and of the instruction. After one step the answer of i can be stored at those other positions, and the leave-one-out loss is no longer a held-out loss.

Two kinds of information flow to the other positions, and the raw loss cannot tell them apart:

| | content | effect on new questions |
|---|---|---|
| task level | "how to solve this kind of question", the part shared by the gradients of the 10 demonstrations | generalises; this is where the gain of CT-KV comes from |
| instance level | a lookup record "if the question looks like x_i, output y_i" | useless; a test question that looks like x_i on the surface retrieves a wrong label |

**That information about i flows to other positions is unavoidable in itself:** when i is predicted its own positions receive no gradient, so the other positions are the only place where anything can be learned. The hypothesis is about the instance-level part.

Consequences:

1. The training loss can be pushed close to 0, and it is unrelated to the change in test accuracy.
2. Shrinking the update uniformly (halving it, fewer steps, a random head mask, freezing V) removes both kinds of information together, so it can only move the result between ICL and CT-KV.
3. Instance-level memorisation hurts most on tasks whose test questions look alike on the surface (for example Boolean Expressions, Navigate). This one is the weakest; it is a guess.

## 2. Evidence available when the hypothesis was written

Compatible with it:

- BBH 27 configurations, seed 0, 108 task × arm units: the median training loss goes from 0.95 to 0.11, and 34% of the units end below 0.05.
- Over the same units, the rank correlation between the final training loss and the change in accuracy from tuning is 0.06.
- An earlier BBH mechanism experiment: from step 8 to step 16 the validation accuracy does not change and the validation NLL rises from 1.799 to 1.984, while the training NLL is already 0.00053 at step 8.
- Every uniform brake tried before gained on one side and lost on the other: half-delta (Boolean +1.55, NLP-LR −1 to −2), and updating only 10% of the heads (Boolean +13.3, Date −6.0, with a random 10% doing the same).
- Choosing one global retention ratio with 10 extra labelled questions takes Boolean from 71.5 to 82.5 and keeps 100% on Date. A held-out signal is useful; the training loss itself is not.

Incompatible with it, or limiting it:

- CT-KV helps on average: on seed 0 the original demonstrations go from 49.35 to 54.93; of the 108 units, 48 gain 3 points or more and 22 lose 3 points or more. Temporal Sequences gains about 70 points, which cannot be a lookup table. Memorisation is at most part of the story.
- The rank correlation between the drop and "the prediction distribution moves away from the gold distribution" is only −0.30. In the three large drops (Navigate, Date, Logical Deduction with five objects) the predictions collapse towards one label. That looks more like a drift of the label prior than like a lookup table; the two may be different problems.
- On NLP-LR, replacing the loss with a candidate ranking loss (with a margin) gives no gain (+0.20 [−0.97, +1.36]).

## 3. Falsifiable predictions and tests

| test | procedure | result that supports the hypothesis | result that refutes it |
|---|---|---|---|
| random labels | replace the demonstration answers in the loss with random labels and train 16 steps as usual | the training loss still falls close to 0 | the loss clearly fails to fall |
| held-out demonstration curve | put 10 demonstrations in the prefix, train on the loss of 9 only, and follow the leave-one-out loss of the tenth | the trained ones fall to 0 and the held-out one does not fall or rises; the gap is larger on tasks that CT-KV hurts | the held-out one falls together with the trained ones |
| gradient agreement | compute the gradient of every microbatch separately at each step and look at the pairwise cosines | cosines near 0 (each learns its own thing), and higher on the tasks that are helped | high agreement on all tasks |
| where it is stored | after training, mask the KV of demonstration j one at a time and see how much of the loss of i comes back | the loss of i depends on a few other positions | it depends evenly on all positions |

The first three each take on the order of ten minutes and can be run on seed 0, on the 3–4 tasks where CT-KV gains most and the 3–4 where it loses most.

## 4. Can a change of objective repair it?

First the limit: as long as the loss is computed on these 10 labelled demonstrations and there are far more than 10 tunable parameters, no objective can remove the capacity to memorise. What an objective can do is **stop rewarding instance-level updates**. Candidates, in the order of the value we expected:

1. **Keep only the updates that the demonstrations agree on (gradient agreement).** A task-level direction is shared by the gradients of different demonstrations; a lookup record appears only in the group of gradients that contains i. Keep the 5 microbatch gradients of each step separate and update only the coordinates on which all groups have the same sign (or add a regulariser that rewards the inner products between the groups). This filters updates directly by whether they transfer to other demonstrations, which a uniform brake does not. Risk: the agreeing coordinates may be few, so the gain on the helped tasks is filtered out too; the gradient-agreement test of section 3 has to be looked at first.
2. **A floor on the loss of each demonstration.** Once demonstration i is answered correctly with enough confidence it produces no more gradient (hinge or flooding). This removes the incentive to keep pushing the loss down after the answer is right, the part most likely to be memorisation. Risk: a similar margin loss gave no gain on NLP-LR, and it is still a brake, only one that adapts per demonstration.
3. **(Shelved) Constrain the prediction distribution not to drift.** Add a term on unlabelled questions that keeps the mean prediction distribution close to the one before training. It targets the drift of the label prior, not the lookup table; it is needed if the three collapses towards one label in section 2 are a separate problem. It applies only to tasks with fixed options.
   - Example: Navigate (seed 0, arm H) answers Yes 37 times on the 200 questions before training and 112 times after; the gold count is 85. The procedure: take a batch of unlabelled questions, compute the mean predicted probability of each option before training (say Yes 0.2 / No 0.8), and penalise changes of that mean during training. A single question may move from Yes to No as long as the overall proportion stays.
   - Rationale: the label counts of 10 demonstrations are a very noisy estimate of the class frequencies, and "answer one option more often" is a shortcut to a lower loss.
   - Limitation: if the proportion before training is already biased, this term preserves the bias.
4. **(Shelved) A consistency constraint on unlabelled questions (stay close to the per-question ICL prediction).** It penalises a lookup record that fires wrongly on a new question, but it also penalises real task learning (tasks like Temporal Sequences need to change the ICL predictions a lot). Not recommended on its own.

**Decision after the discussion on 2026-11-30: test items 1 and 2, shelve items 3 and 4.** Items 3 and 4 both take the predictions before training (the overall proportions or the per-question answers) as the reference, while the proportions of the support pool or of ICL need not match the true distribution, and changing those predictions is the purpose of training.

Two related options that are not objectives:

- **Cross-fitted early stopping:** split the 10 demonstrations into folds and choose the number of steps, or a global retention ratio, with a loss that is really held out. It does not change what is learned, only how much of it is used.
- **Restricting the shape of the update:** one update per head shared by all positions, or low rank across positions. A lookup table needs each position to store its own record, so this structure removes the memorisation capacity directly.

## 5. Next step (as planned)

Run the random-label, held-out-curve and gradient-agreement tests of section 3 first. The result decides the direction:

- Memorisation confirmed and gradient agreement clearly higher on the helped tasks → try item 1 of section 4.
- Memorisation confirmed but the gradients disagree everywhere → little hope for the objective route; turn to restricting the update shape or to cross-fitted early stopping.
- The held-out loss falls together with the training loss → the hypothesis fails and the drops have another cause (check the drift of the label prior first).

## 6. Pilot results (2026-11-30, seed 0, 10 tasks; this folder)

The tasks were chosen by the change from tuning in arm A, seed 0: the 5 largest drops and the 5 largest gains (Word Sorting excluded); the panel is in `tasks.json`. A single training run varies by 3–5 points between repetitions, so only differences of about ten points below are reliable. Raw outputs: `runs/` (diagnostics and objective changes), `runs_opt/` (optimisers).

**Diagnostics (historical demonstrations)**

- Random labels: the training loss falls sharply on all 10 tasks. The memorisation capacity is confirmed.
- Held-out demonstrations: on the helped tasks the held-out loss falls with the rest (Temporal Sequences 0.54 → 0.01); on Formal Fallacies and Boolean Expressions it rises (1.61 → 2.50, 0.18 → 0.74). But on Salient Translation and Object Counting it falls while the test accuracy drops, and on Snarks it rises while the test accuracy gains. Switching between ICL and CT-KV by "does the held-out loss fall" is right on 7 of the 10 tasks and averages 67.86, below always using CT-KV (68.15).
- Gradient agreement: the pairwise cosines between microbatch gradients are close to 0 on both groups of tasks (0.003–0.14). They do not separate the groups.
- On the hurt tasks the drop is already complete at step 4.

**Objective changes (historical demonstrations, step 16, relative to the reference training)**

| | 5 hurt tasks | 5 helped tasks |
|---|---|---|
| idea 2, threshold 0.5 / 0.7 / 0.9 | −3.0 / −1.9 / −0.4 | −13.3 / −7.0 / −1.4 |
| idea 1, all microbatches agree | +0.6 | −7.7 |
| idea 1, at most one disagrees | −0.1 | −1.2 |
| random-coordinate control | +1.0 | −18.0 |

Neither idea recovers the hurt tasks. Choosing coordinates by agreement keeps more of the gain than choosing them at random, but it does not filter out the harmful part.

**Optimiser (the selected demonstrations of arm H, step 16)**

| | ICL | Adam | Adam FP32 | SGD 0.1 | SGD 0.3 | SGD 1.0 | SGD 3.0 |
|---|---|---|---|---|---|---|---|
| 5 hurt tasks | 61.5 | 63.1 | 62.5 | 63.6 | 63.4 | 26.3 | 24.6 |
| 5 helped tasks | 49.0 | 82.6 | 82.5 | 72.8 | 75.0 | 30.0 | 0.1 |

The SGD update is only 1/20 to 1/60 of the Adam update, and the leave-one-out loss of the demonstrations still falls below 0.05. SGD matches Adam on the hurt tasks, loses 8–10 points on the helped tasks, and diverges from learning rate 1.0 up. The hypothesis "Adam's normalisation amplifies noise" does not hold. An FP32 master copy makes no difference for Adam (−0.4).

**Conclusion:** the memorisation capacity exists and needs only a tiny update. But making the update smaller, sparser or more consistent, or capping the loss, all act only as brakes. The specific mechanism of the harm has not been located.
