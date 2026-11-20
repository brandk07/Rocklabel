# Rocks, craters and trenches from the fused map: results

Each line is the average over the seeds. *Found* = objects with at least
30% of their footprint claimed. *Covered* = share of the footprint claimed.
*False cells* = 3 cm squares of clear ground wrongly claimed (median).
*Covered at 200 false* = coverage when every model is allowed the same 200
false squares, so two models can be compared at equal cost. *Blank* = runs
whose confidence on objects is under 0.2 above clear ground: the model
ranks things correctly but nothing would light up on screen.

| stage | graded on | kind | network | found | covered | false cells | covered at 200 false | blank |
|---|---|---|---|---|---|---|---|---|
| same-site | scan1 | rock | one network: rock + crater | 4.7 of 5 | 86% | 0 | 92% | 0 of 3 |
| same-site | scan1 | rock | one network: rock + crater + trench | 5.0 of 5 | 89% | 2 | 92% | 0 of 3 |
| same-site | scan1 | rock | own network: rock only | 5.0 of 5 | 88% | 1 | 96% | 0 of 3 |
| same-site | scan1 | crater | one network: rock + crater | 1.0 of 1 | 100% | 17 | 100% | 0 of 3 |
| same-site | scan1 | crater | one network: rock + crater + trench | 1.0 of 1 | 100% | 23 | 100% | 0 of 3 |
| same-site | scan1 | crater | own network: crater only | 1.0 of 1 | 100% | 11 | 100% | 0 of 3 |
| same-site | scan2 | rock | one network: rock + crater | 2.0 of 2 | 98% | 1 | 100% | 0 of 3 |
| same-site | scan2 | rock | one network: rock + crater + trench | 2.0 of 2 | 99% | 2 | 100% | 0 of 3 |
| same-site | scan2 | rock | own network: rock only | 2.0 of 2 | 96% | 0 | 99% | 0 of 3 |
| same-site | scan2 | crater | one network: rock + crater | 1.0 of 1 | 98% | 5 | 99% | 0 of 3 |
| same-site | scan2 | crater | one network: rock + crater + trench | 1.0 of 1 | 99% | 2 | 100% | 0 of 3 |
| same-site | scan2 | crater | own network: crater only | 1.0 of 1 | 99% | 0 | 100% | 0 of 3 |
| same-site | scan3 | rock | one network: rock + crater | 3.0 of 3 | 97% | 2 | 99% | 0 of 3 |
| same-site | scan3 | rock | one network: rock + crater + trench | 3.0 of 3 | 98% | 7 | 100% | 0 of 3 |
| same-site | scan3 | rock | own network: rock only | 3.0 of 3 | 96% | 0 | 98% | 0 of 3 |
| same-site | scan3 | crater | one network: rock + crater | 2.0 of 2 | 98% | 4 | 100% | 0 of 3 |
| same-site | scan3 | crater | one network: rock + crater + trench | 2.0 of 2 | 98% | 3 | 100% | 0 of 3 |
| same-site | scan3 | crater | own network: crater only | 2.0 of 2 | 99% | 4 | 100% | 0 of 3 |
| same-site | scan3 | trench | one network: rock + crater + trench | 0.7 of 1 | 31% | 0 | 69% | 2 of 3 |
| same-site | scan4 | rock | one network: rock + crater | 3.0 of 3 | 100% | 12 | 100% | 0 of 3 |
| same-site | scan4 | rock | one network: rock + crater + trench | 3.0 of 3 | 99% | 21 | 100% | 0 of 3 |
| same-site | scan4 | rock | own network: rock only | 3.0 of 3 | 100% | 10 | 100% | 0 of 3 |
| same-site | scan4 | crater | one network: rock + crater | 2.0 of 2 | 84% | 0 | 93% | 0 of 3 |
| same-site | scan4 | crater | one network: rock + crater + trench | 2.0 of 2 | 89% | 0 | 98% | 0 of 3 |
| same-site | scan4 | crater | own network: crater only | 2.0 of 2 | 85% | 0 | 90% | 0 of 3 |
| same-site | scan4 | trench | one network: rock + crater + trench | 1.0 of 2 | 34% | 0 | 68% | 2 of 3 |
| competition | ksc | rock | one network: rock + crater | 0.7 of 12 | 5% | 986 | 2% | 3 of 3 |
| competition | ksc | rock | one network: rock + crater + trench | 0.7 of 12 | 6% | 1390 | 3% | 3 of 3 |
| competition | ksc | rock | own network: rock only | 1.0 of 12 | 5% | 1728 | 2% | 3 of 3 |
| competition | ksc | crater | one network: rock + crater | 0.0 of 1 | 1% | 1383 | 0% | 3 of 3 |
| competition | ksc | crater | one network: rock + crater + trench | 0.0 of 1 | 2% | 1757 | 0% | 3 of 3 |
| competition | ksc | crater | own network: crater only | 0.0 of 1 | 4% | 504 | 3% | 3 of 3 |
