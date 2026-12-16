# Member 2 — Deterministic Merit Engine & Programme Ranker

## Ground reality and formulas

Own `src/tools.py` and its focused unit tests. Put formula weights in a small lookup registry and calculate only in Python. Obtain the most current formula from each official admissions prospectus; the following task formulas are the required implementation contract, not claims about future university policy.

| University / test basis | Merit calculation |
|---|---|
| NUST (NET) | `10% Matric + 15% FSc + 75% NET`; if `fsc_part1_only=True`, use FSc Part-1 percentage |
| FAST-NUCES (NU Test) | `10% Matric + 40% FSc + 50% NU Test`; also support the SAT basis option |
| COMSATS (NTS NAT) | `10% Matric + 40% FSc + 50% NTS NAT` |
| Air University (AU CBT / NAT) | Engineering/CS standard: `15% Matric + 35% FSc + 50% AU CBT`; support an FSc Part-1-awaited toggle by using available Part-1 marks and document that policy must be checked against the current official prospectus |
| UET Lahore (ECAT) | Optional reference formula: `17% Matric + 50% FSc + 33% ECAT` |

Validate denominators, missing marks, test-type compatibility, and impossible values. Return a clear validation error rather than quietly inventing missing scores. Never ask a language model to do arithmetic.

## Workflow

```text
StudentProfile -> calculate_merit(university, profile)
               -> program records / cited historical cutoffs
               -> rank_programmes(profile, candidate_programs)
               -> sorted list[ProgramRecommendation]
```

Historical cutoffs are evidence for comparison, never guarantees. `ProgramRecommendation.citation` must identify the source and page for any sourced cutoff or fee.

## Required exports

Create LangChain `@tool` exports named `calculate_merit_tool` and `recommend_programmes_tool`. Keep deterministic pure calculation helpers easy to unit test. The tool boundary must use the shared models from `src.schemas`.

## Boundaries and implementation prompt

Touch `src/tools.py` and tests owned for the merit engine. Do not change `src/schemas.py`, retrieval, agent orchestration, UI, or shared README.

**Copy-paste prompt:** “Build `src/tools.py` as an original deterministic merit module. Implement a typed formula registry for NUST NET 10/15/75; FAST NU 10/40/50 with SAT basis option; COMSATS NAT 10/40/50; AU CBT/NAT Engineering/CS 15/35/50 with the FSc Part-1-awaited behavior; and optional UET ECAT 17/50/33. Extract marks from `StudentProfile`, validate missing/invalid scores and totals, never use an LLM for math, and provide LangChain `@tool` exports named `calculate_merit_tool` and `recommend_programmes_tool` using the schemas. Add unit tests for formulas, Part-1 handling, missing values, invalid denominators, and rank ordering.”
