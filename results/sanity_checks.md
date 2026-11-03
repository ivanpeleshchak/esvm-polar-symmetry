| Check | Result | Detail |
|---|---|---|
| table1: reproduced values equal the manuscript | PASS | [] |
| table2: reproduced values equal the manuscript | PASS | [] |
| table3: reproduced values equal the manuscript | PASS | [] |
| table4: reproduced values equal the manuscript | PASS | [] |
| table5: reproduced values equal the manuscript | PASS | [] |
| table6: reproduced values equal the manuscript | PASS | [] |
| E4a: last separable / first nonseparable grid values (hybrid 0.42/0.44, radial 0.04/0.06) | PASS |  |
| E4a: theoretical thresholds lie between the bracketing grid values | PASS |  |
| E4b: sufficient bound (18) is lambda >= 0.396 | PASS | 0.39592191584723596 |
| E4b: exact recovery observed from lambda = 0.248, failure below 0.204 | PASS | (0.24762125558040546, 0.2043876207173883) |
| E3b: |numerical - Theorem 4 formula| < 1e-6 for lambda >= lambda_c | PASS | 3.581846004796496e-07 |
| E3b: |numerical - sqrt((g-rho)^2+lambda^2)| < 5.6e-7 below lambda_c | PASS | 5.573522606078241e-07 |
| E3a: Proposition 3 bounds hold in all runs | PASS | 400/400 |
| Formula (6): dim M3 = (L+1)(1+2 kmax) = 980 | PASS |  |
| Formula (6): dim V_(1,1)(D4) = (L+1)(1+floor(kmax/4)) = 140 | PASS |  |
| Formula (6): dim V_(1,-1)(D3) = (L+1) floor(kmax/3) = 160 | PASS |  |
| Theorem 1/Table 2: M4 in E2 is mirror-antisymmetric up to rounding (E_eq < 1e-12) | PASS |  |
| Theorem 2/Table 2: projected RKHS component of M2 is antisymmetric to machine precision | PASS |  |
| Table 3: |SV(aug)| = |G| |SV(proj)| and identical signs on the test set | PASS |  |
| E1-E2: no convergence warnings from LIBSVM | PASS |  |
| E2 M4 (LIBLINEAR): iteration-limit warnings reported (informational) | PASS | 158 of 1260 fits incl. CV; 2 of 60 final fits |
| E1-E2: test denominators mean|f(x)| > 0 in every E2 run | PASS | E_eq is finite in all runs |
| Proposition 1: additive scores cannot separate the polar XOR, the tensor feature can | PASS |  |
| E3b: halving the angular step (1440 -> 2880) changes margins by < 1e-6 | PASS | 9.11e-08 |
| E3c: doubling the angular grid (2000 -> 4000) changes margins by < 1e-4 | PASS | 0.00e+00 |
| (25): D4 profile has eta(C4) = eta(D4) = 1 | PASS | 1.000000, 1.000000 |
| (25): chiral profile has eta(C3) = 1 but eta(D3, even) < 1 (reflection parity detected) | PASS | 1.000000, 0.7947 |
