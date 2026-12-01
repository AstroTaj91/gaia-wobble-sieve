# Mission 5: Gaia DR4 Wobble Sieve (white dwarfs within 50 pc)

Status on 1 December 2026 (the day before Gaia DR4): **the filter is built and tested on real Gaia DR4-format data. It has not been run on DR4 itself, because DR4 is not out yet.** Trust level T1.

## The question
Which white dwarfs within 50 pc show a periodic wobble in Gaia DR4 epoch astrometry that is best explained by an unseen giant planet or brown dwarf, and survives every false-alarm test?

- **Counts as a discovery:** an orbit with Δχ² ≥ 50 over the single-star fit, a companion mass under about 80 Jupiter masses, and a pass on every killer below. It must also be absent from DPAC's own DR4 Exoplanet Candidate Catalogue, or be clearly better characterised there.
- **Kills it:**
  - the period sits on a Gaia scanning alias (62.97 d, 182.6 d, 365.25 d, or the ~54 d feature reported in arXiv:2611.08282);
  - scan angle alone explains the signal;
  - the orbit size disagrees between the two halves of the data;
  - the wide-binary partner star shows the same signal;
  - DPAC already published it.

## Why white dwarfs (the niche)
- Only a handful of planets around white dwarfs are known. Sanderson et al. (2022, MNRAS 517, 5835) predict about 8 ± 2 Gaia astrometric detections in total, so even one is a big result.
- White dwarfs are light (about 0.6 solar masses), so a planet tugs them harder than it would a Sun-like star.
- DPAC's exoplanet pipeline and the big community teams will chase the bright Sun-like stars first. White dwarfs are a small target list: roughly a few thousand within 50 pc. That makes a release-week sweep realistic.

## What's creative about the filter
1. **The twin test, a common-mode rejection idea borrowed from lab electronics and ground-based differential astrometry.** At any instant, every star Gaia observes shares the same spacecraft attitude error (about 76 µas, per the GaiaPMEX paper, arXiv:2409.16992). A white dwarf in a wide binary is scanned in the same field-of-view crossing as its partner star. A real planet moves only the white dwarf; a spacecraft or calibration glitch moves both. The sieve matches the two stars' transits in time and measures how much of the white dwarf's orbit appears in the partner's residuals. We found no prior use of this on Gaia epoch astrometry (search notes below), so it needs a proper novelty check before we claim it.
2. **A built-in killer cascade.** Scanning-law aliases, the new ~54-day pre-release feature, a scan-angle-only model, and a split-half consistency test all run automatically.
3. **Next step (method transfer from Kepler/TESS photometry):** "astrometric cotrending basis vectors". These would apply SysRem or Kepler's PDC idea to the epoch residuals of many neighbouring stars observed in the same scans, and subtract the shared systematics. Planned, not built.

## Method proof so far (real data)
- **Single-star fit vs ESA:** on 10 real stars in ESA's `gaiasupdate` test data (DR4 format), our 5-parameter fit matches ESA's own solutions to within 0.0003 mas in parallax for the well-behaved stars. The other 4 stars have strong excess noise, and there ESA down-weights outliers.
- **Real test stars:** the sieve flags the obvious binary (UWE 75), sends one source to "scanning-law alias + scan-angle" (correct), flags one for an inconsistent split-half orbit, and leaves all 6 clean stars as "no signal". Lacaille 9352 (G = 6.5, a known planet host whose planets are far too small for Gaia) is correctly "no signal".
- **Injection-recovery:** we used the real cadence of a G = 14.3 star (56 transits, noise inflated 1.5×), set at 40 pc around a 0.6-solar-mass white dwarf. The false-alarm level in 40 pure-noise trials was Δχ² ≤ 30, and the detection threshold was set at 34. Recovered (period within 10%):

  | Companion | 0.7 au | 1.5 au | 3 au |
  |---|---|---|---|
  | 2 Jupiter masses | 0% | 75% | 100% |
  | 5 Jupiter masses | 100% | 100% | 100% |
  | 13 Jupiter masses | 100% | 100% | 100% |

  Planets under 2 Jupiter masses are not recoverable at this brightness. Orbits longer than the 5.5-year baseline are only partly recovered.
- **Still to do:** reproduce the published orbits of Gaia-4b, HD 114762 b and Gaia BH3 from ESA's 12-source DR4 pre-release sample. That sample is on ESA's FTP server, which this workspace cannot reach.

## Closest prior work (credit)
- Sanderson, Bonsor & Mustill 2022, "Can Gaia find planets around white dwarfs?" (prediction, no search).
- El-Badry et al. 2024, gaiamock (epoch simulator and selection function).
- ExoPlanetLab (arXiv:2611.13770): Bayesian orbit fitting of DR4 epoch astrometry; recovers Gaia BH3.
- arXiv:2611.08282: scanning-induced systematics, including the ~54 d feature in the pre-release data.
- DPAC: "Gaia DR4: The Exoplanet Candidate Catalogue" (released with DR4). **This is the main kill risk.**

## Release-day plan (2–6 December)
1. **Taj approves where the code lives.** Pushing it to a new branch of `oddrocks` was blocked, so the options are a new repo such as `AstroTaj91/gaia-wobble-sieve`, or Taj runs it himself. GitHub Actions has the open internet that this workspace lacks. The workflow (`fetch.yml`) does the rest:
   - pulls the pre-release sample;
   - pulls the 50 pc white-dwarf list (Gentile Fusillo et al. 2021, VizieR J/MNRAS/508/3877);
   - pulls the wide-binary partners (El-Badry et al. 2021, J/MNRAS/506/2269) and the DR3 quality columns;
   - pulls DR4 epoch astrometry in batches every 2 hours from release;
   - runs the sieve and commits `results/candidates.csv`.
2. **Prove the method on the pre-release sample:** Gaia-4b (P ≈ 571 d), HD 114762 b and BH3 must be flagged, and the 3 quasars must not.
3. **Cross-check against DPAC's catalogue.** Keep only what is new.
4. **Vet the survivors by hand.** Do an independent check (for example, DR2/DR3 proper-motion differences, and whether the colour shows a bright companion). Then a Zenodo note and RNAAS.

Impact score: 7–8 if one white-dwarf planet or brown dwarf survives all checks. That assumes DPAC hasn't already listed it, and that the companion is planetary-mass, not a low-mass star. It is 3 if all we publish is the tool.

Code: `wobble-sieve.zip` (`sieve/core.py`, `sieve/twin.py`, `sieve/inject.py`, `tools/fetch.py`, `tools/run_sieve.py`, `.github/workflows/fetch.yml`).
